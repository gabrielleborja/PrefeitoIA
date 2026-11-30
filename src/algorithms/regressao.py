# regressão online dos parâmetros ocultos da doença (beta0, acoplamento_fome e contagio_vizinhos)
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

_EPS = 1e-12


@dataclass(frozen=True)
class ResultadoRegressao:
    """Resumo de uma atualização da regressão online de contágio."""

    beta0: float
    acoplamento_fome: float
    contagio_vizinhos: float
    erro_mae: float
    erro_rmse: float
    erro_relativo_global: float
    amostras_validas: int
    mudanca_regime: bool


def _para_vetor_1d(valores: np.ndarray, nome: str, tamanho: int) -> np.ndarray:
    arr = np.asarray(valores, dtype=float)
    if arr.shape != (tamanho,):
        raise ValueError(f"{nome} deve ter shape ({tamanho},), recebeu {arr.shape}")
    return arr


class RegressorContagio:
    """Estimador online dos parâmetros ocultos da epidemia sob observabilidade parcial.

    Modela a fração esperada de novos casos por bairro como:
        lambda_i = beta0 * (1 + c * f_i) * (I_i / N_i + alpha * (A @ I)_i / N_i)

    Mantém estatísticas suficientes exponencialmente ponderadas em O(1) por turno
    e usa esquecimento adaptativo quando detecta mudança brusca de regime (ex.: troca de beta0).
    """

    def __init__(
        self,
        matriz_adjacencia: np.ndarray,
        *,
        fator_esquecimento: float = 0.85,
        fator_esquecimento_adaptativo: float = 0.0,
        limiar_mudanca_regime: float = 2.5,
        regularizacao: float = 1e-7,
        beta0_inicial: float = 0.2,
        acoplamento_fome_inicial: float = 0.5,
        contagio_vizinhos_inicial: float = 0.1,
        saturacao_exponencial: bool = False,
        limites_parametros: tuple[float, float, float] = (5.0, 10.0, 5.0),
    ) -> None:
        A = np.asarray(matriz_adjacencia, dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
            raise ValueError(
                f"matriz_adjacencia deve ser quadrada e não vazia, recebeu {A.shape}"
            )
        if np.any(A < 0.0):
            raise ValueError("matriz_adjacencia não pode conter pesos negativos")
        if not (0.0 < fator_esquecimento <= 1.0):
            raise ValueError(
                f"fator_esquecimento deve estar em (0, 1], recebeu {fator_esquecimento}"
            )
        if not (0.0 <= fator_esquecimento_adaptativo <= fator_esquecimento):
            raise ValueError(
                "fator_esquecimento_adaptativo deve estar em [0, fator_esquecimento]"
            )
        if regularizacao < 0.0:
            raise ValueError(f"regularizacao não pode ser negativa: {regularizacao}")

        self.A: np.ndarray = A.copy()
        np.fill_diagonal(self.A, 0.0)
        self.n_bairros: int = A.shape[0]

        self.fator_esquecimento: float = float(fator_esquecimento)
        self.fator_esquecimento_adaptativo: float = float(fator_esquecimento_adaptativo)
        self.limiar_mudanca_regime: float = float(limiar_mudanca_regime)
        self.regularizacao: float = float(regularizacao)
        self.saturacao_exponencial: bool = bool(saturacao_exponencial)
        self.limites_parametros: tuple[float, float, float] = tuple(
            float(x) for x in limites_parametros
        )

        self._iniciais: tuple[float, float, float] = (
            float(np.clip(beta0_inicial, 0.0, self.limites_parametros[0])),
            float(np.clip(acoplamento_fome_inicial, 0.0, self.limites_parametros[1])),
            float(np.clip(contagio_vizinhos_inicial, 0.0, self.limites_parametros[2])),
        )

        self._G: np.ndarray = np.zeros((4, 4), dtype=float)
        self._b: np.ndarray = np.zeros(4, dtype=float)
        self._s: float = 0.0
        self._peso_acumulado: float = 0.0
        self._turnos_validos: int = 0
        self._turnos_no_regime: int = 0
        self._baseline_desvio_relativo: float = 0.0
        self._ancora_c_alpha: tuple[float, float] | None = None
        self._peso_ancora: float = 0.0
        self._historico: list[ResultadoRegressao] = []

        self._beta0: float = self._iniciais[0]
        self._c: float = self._iniciais[1]
        self._alpha: float = self._iniciais[2]

    @property
    def parametros_estimados(self) -> tuple[float, float, float]:
        """Retorna (beta0, acoplamento_fome, contagio_vizinhos) atuais."""
        return (self._beta0, self._c, self._alpha)

    @property
    def historico(self) -> tuple[ResultadoRegressao, ...]:
        """Retorna o histórico imutável de atualizações por turno."""
        return tuple(self._historico)

    def resetar(self) -> None:
        """Reinicia estatísticas e estimativas entre episódios/seeds."""
        self._G.fill(0.0)
        self._b.fill(0.0)
        self._s = 0.0
        self._peso_acumulado = 0.0
        self._turnos_validos = 0
        self._turnos_no_regime = 0
        self._baseline_desvio_relativo = 0.0
        self._ancora_c_alpha = None
        self._peso_ancora = 0.0
        self._historico.clear()
        self._beta0, self._c, self._alpha = self._iniciais

    def clonar(self) -> RegressorContagio:
        """Cria cópia independente para uso seguro em rollouts/planejadores."""
        copia = RegressorContagio(
            self.A,
            fator_esquecimento=self.fator_esquecimento,
            fator_esquecimento_adaptativo=self.fator_esquecimento_adaptativo,
            limiar_mudanca_regime=self.limiar_mudanca_regime,
            regularizacao=self.regularizacao,
            beta0_inicial=self._iniciais[0],
            acoplamento_fome_inicial=self._iniciais[1],
            contagio_vizinhos_inicial=self._iniciais[2],
            saturacao_exponencial=self.saturacao_exponencial,
            limites_parametros=self.limites_parametros,
        )
        copia._G = self._G.copy()
        copia._b = self._b.copy()
        copia._s = self._s
        copia._peso_acumulado = self._peso_acumulado
        copia._turnos_validos = self._turnos_validos
        copia._turnos_no_regime = self._turnos_no_regime
        copia._baseline_desvio_relativo = self._baseline_desvio_relativo
        copia._ancora_c_alpha = self._ancora_c_alpha
        copia._peso_ancora = self._peso_ancora
        copia._historico = list(self._historico)
        copia._beta0 = self._beta0
        copia._c = self._c
        copia._alpha = self._alpha
        return copia

    def _montar_pressoes(
        self, I: np.ndarray, pop: np.ndarray, fome: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pop_segura = np.where(pop > _EPS, pop, 1.0)
        I_clip = np.where(pop > _EPS, np.clip(I, 0.0, pop), 0.0)
        p = np.where(pop > _EPS, I_clip / pop_segura, 0.0)
        v = np.where(pop > _EPS, (self.A @ I_clip) / pop_segura, 0.0)
        f = np.clip(fome, 0.0, 1.0)
        return p, v, f

    def _taxa_para_fracao(self, lambdas: np.ndarray) -> np.ndarray:
        lambdas_pos = np.maximum(0.0, lambdas)
        if self.saturacao_exponencial:
            return 1.0 - np.exp(-lambdas_pos)
        return np.clip(lambdas_pos, 0.0, 1.0)

    def _fracao_para_taxa(self, fracao: np.ndarray) -> np.ndarray:
        fracao_clip = np.clip(fracao, 0.0, 1.0)
        if self.saturacao_exponencial:
            return -np.log(1.0 - np.minimum(fracao_clip, 1.0 - 1e-9))
        return fracao_clip

    def prever_taxa(
        self,
        I: np.ndarray,
        pop: np.ndarray,
        fome: np.ndarray,
        parametros: tuple[float, float, float] | None = None,
    ) -> np.ndarray:
        """Retorna a taxa lambda_i prevista por bairro para os parâmetros dados."""
        I_v = _para_vetor_1d(I, "I", self.n_bairros)
        pop_v = _para_vetor_1d(pop, "pop", self.n_bairros)
        f_v = _para_vetor_1d(fome, "fome", self.n_bairros)
        p, v, f = self._montar_pressoes(I_v, pop_v, f_v)
        beta0, c, alpha = self.parametros_estimados if parametros is None else parametros
        return beta0 * (1.0 + c * f) * (p + alpha * v)

    def prever_novos(
        self,
        S: np.ndarray,
        I: np.ndarray,
        pop: np.ndarray,
        fome: np.ndarray,
        parametros: tuple[float, float, float] | None = None,
    ) -> np.ndarray:
        """Retorna a previsão de novos casos por bairro dados (S, I, pop, fome)."""
        S_v = _para_vetor_1d(S, "S", self.n_bairros)
        lambdas = self.prever_taxa(I, pop, fome, parametros=parametros)
        return np.maximum(0.0, S_v) * self._taxa_para_fracao(lambdas)

    @staticmethod
    def _theta_e_jacobiano(
        beta0: float, c: float, alpha: float
    ) -> tuple[np.ndarray, np.ndarray]:
        theta = np.array([beta0, beta0 * c, beta0 * alpha, beta0 * c * alpha], dtype=float)
        J = np.array(
            [
                [1.0, 0.0, 0.0],
                [c, beta0, 0.0],
                [alpha, 0.0, beta0],
                [c * alpha, beta0 * alpha, beta0 * c],
            ],
            dtype=float,
        )
        return theta, J

    def _termo_ancora(self) -> tuple[float, float, float]:
        if self._ancora_c_alpha is None or self._peso_ancora <= _EPS:
            return 0.0, 0.0, 0.0
        return self._peso_ancora, self._ancora_c_alpha[0], self._ancora_c_alpha[1]

    def _objetivo_penalizado(
        self, params: np.ndarray, G: np.ndarray, b: np.ndarray
    ) -> float:
        beta0, c, alpha = float(params[0]), float(params[1]), float(params[2])
        theta, _ = self._theta_e_jacobiano(beta0, c, alpha)
        perda = float(theta @ (G @ theta) - 2.0 * (b @ theta) + self._s)
        reg = self.regularizacao * float(beta0 * beta0 + c * c + alpha * alpha)
        w_anc, c_anc, a_anc = self._termo_ancora()
        if w_anc > 0.0:
            reg += w_anc * ((c - c_anc) ** 2 + (alpha - a_anc) ** 2)
        return perda + reg

    @staticmethod
    def _passo_afim_1d(
        base: np.ndarray,
        direcao: np.ndarray,
        G: np.ndarray,
        b: np.ndarray,
        reg: float,
        peso_anc: float,
        alvo_anc: float,
        limite: float,
    ) -> float:
        denom = float(direcao @ (G @ direcao)) + reg + peso_anc
        numer = float(direcao @ (b - G @ base)) + peso_anc * alvo_anc
        return float(np.clip(numer / max(denom, _EPS), 0.0, limite))

    def _passo_gauss_newton(
        self,
        x: np.ndarray,
        melhor_val: float,
        amortecimento: float,
        reg_diag: np.ndarray,
        alvo_anc: np.ndarray,
        G: np.ndarray,
        b: np.ndarray,
        lim: np.ndarray,
    ) -> tuple[np.ndarray, float, float, bool]:
        theta, J = self._theta_e_jacobiano(float(x[0]), float(x[1]), float(x[2]))
        grad = 2.0 * (J.T @ (G @ theta - b)) + 2.0 * (reg_diag * x - alvo_anc)
        H = 2.0 * (J.T @ G @ J) + 2.0 * np.diag(reg_diag)

        for _ in range(8):
            try:
                passo = np.linalg.solve(H + amortecimento * np.eye(3), -grad)
            except np.linalg.LinAlgError:
                amortecimento *= 10.0
                continue

            for escala in (1.0, 0.5, 0.25, 0.1):
                cand = np.clip(x + escala * passo, 0.0, lim)
                val_cand = self._objetivo_penalizado(cand, G, b)
                if val_cand <= melhor_val + 1e-15:
                    convergiu = (melhor_val - val_cand) < 1e-13 and float(
                        np.linalg.norm(escala * passo)
                    ) < 1e-8
                    return cand, val_cand, max(1e-9, amortecimento * 0.5), convergiu

            amortecimento *= 10.0

        return x, melhor_val, amortecimento, True

    def _refinar_candidato(
        self, inicio: np.ndarray, G: np.ndarray, b: np.ndarray
    ) -> tuple[np.ndarray, float]:
        lim = np.array(self.limites_parametros, dtype=float)
        x = np.clip(np.asarray(inicio, dtype=float), 0.0, lim)
        reg = self.regularizacao
        w_anc, c_anc, a_anc = self._termo_ancora()
        zeros = np.zeros(4, dtype=float)

        # Aquecimento por coordenadas (cada passo 1D tem forma fechada exata)
        for _ in range(6):
            b0, c, alpha = float(x[0]), float(x[1]), float(x[2])
            b0 = self._passo_afim_1d(
                zeros, np.array([1.0, c, alpha, c * alpha]), G, b, reg, 0.0, 0.0, lim[0]
            )
            c = self._passo_afim_1d(
                np.array([b0, 0.0, b0 * alpha, 0.0]),
                np.array([0.0, b0, 0.0, b0 * alpha]),
                G,
                b,
                reg,
                w_anc,
                c_anc,
                lim[1],
            )
            alpha = self._passo_afim_1d(
                np.array([b0, b0 * c, 0.0, 0.0]),
                np.array([0.0, 0.0, b0, b0 * c]),
                G,
                b,
                reg,
                w_anc,
                a_anc,
                lim[2],
            )
            x = np.array([b0, c, alpha], dtype=float)

        # Refinamento com Gauss-Newton amortecido (Levenberg-Marquardt projetado)
        melhor_val = self._objetivo_penalizado(x, G, b)
        amortecimento = 1e-6
        reg_diag = np.array([reg, reg + w_anc, reg + w_anc], dtype=float)
        alvo_anc = np.array([0.0, w_anc * c_anc, w_anc * a_anc], dtype=float)
        for _ in range(20):
            x, melhor_val, amortecimento, parar = self._passo_gauss_newton(
                x, melhor_val, amortecimento, reg_diag, alvo_anc, G, b, lim
            )
            if parar:
                break

        return x, melhor_val

    def _resolver_parametros(self) -> tuple[float, float, float]:
        if self._peso_acumulado <= _EPS:
            return self._iniciais

        lim = np.array(self.limites_parametros, dtype=float)
        candidatos: list[np.ndarray] = [
            np.array([self._beta0, self._c, self._alpha], dtype=float),
            np.array(self._iniciais, dtype=float),
        ]

        # Chute global pela solução linear irrestrita dos 4 termos expandidos
        G_reg = self._G + max(self.regularizacao, 1e-9) * np.eye(4)
        try:
            theta_lin = np.linalg.solve(G_reg, self._b)
            b0_lin = float(np.clip(theta_lin[0], 0.0, lim[0]))
            if b0_lin > 1e-4:
                c_lin = float(np.clip(theta_lin[1] / b0_lin, 0.0, lim[1]))
                a_lin = float(np.clip(theta_lin[2] / b0_lin, 0.0, lim[2]))
                candidatos.append(np.array([b0_lin, c_lin, a_lin], dtype=float))
        except np.linalg.LinAlgError:
            pass

        melhor_x = candidatos[0]
        melhor_obj = float("inf")
        for cand in candidatos:
            x_ref, val_ref = self._refinar_candidato(cand, self._G, self._b)
            if val_ref < melhor_obj:
                melhor_obj = val_ref
                melhor_x = x_ref

        return float(melhor_x[0]), float(melhor_x[1]), float(melhor_x[2])

    def _detectar_mudanca_regime(
        self,
        lambdas_prev: np.ndarray,
        lambdas_obs: np.ndarray,
        pesos: np.ndarray,
    ) -> tuple[bool, float]:
        soma_prev = float(np.dot(pesos, lambdas_prev))
        soma_obs = float(np.dot(pesos, lambdas_obs))
        escala = max(soma_prev, soma_obs, 1e-6)

        diff = lambdas_obs - lambdas_prev
        desvio_global = abs(float(np.dot(pesos, diff))) / escala
        soma_abs = float(np.dot(pesos, np.abs(diff)))
        coerencia = abs(float(np.dot(pesos, diff))) / max(soma_abs, _EPS)

        mudou = (
            self._turnos_validos >= 4
            and self._turnos_no_regime >= 3
            and coerencia >= 0.65
            and desvio_global >= 0.25
            and desvio_global >= self.limiar_mudanca_regime * max(self._baseline_desvio_relativo, 0.05)
        )
        return mudou, desvio_global

    def atualizar(
        self,
        S: np.ndarray,
        I: np.ndarray,
        pop: np.ndarray,
        fome: np.ndarray,
        novos: np.ndarray,
        p_notif: np.ndarray | None = None,
    ) -> ResultadoRegressao:
        """Incorpora a transição observada (S, I, f -> novos) e atualiza os parâmetros.

        Importante: S, I e fome referem-se ao estado antes da geração de `novos`.
        """
        S_v = _para_vetor_1d(S, "S", self.n_bairros)
        I_v = _para_vetor_1d(I, "I", self.n_bairros)
        pop_v = _para_vetor_1d(pop, "pop", self.n_bairros)
        f_v = _para_vetor_1d(fome, "fome", self.n_bairros)
        novos_v = np.maximum(0.0, _para_vetor_1d(novos, "novos", self.n_bairros))
        if p_notif is not None:
            p_notif_v = np.clip(
                _para_vetor_1d(p_notif, "p_notif", self.n_bairros), 0.05, 1.0
            )
        else:
            p_notif_v = np.ones(self.n_bairros, dtype=float)

        # Avalia o erro de previsão antes de atualizar os parâmetros com o turno atual
        novos_prev = self.prever_novos(S_v, I_v, pop_v, f_v)
        erros = novos_prev - novos_v
        erro_mae = float(np.mean(np.abs(erros)))
        erro_rmse = float(np.sqrt(np.mean(erros * erros)))
        erro_relativo_global = float(
            np.sum(np.abs(erros)) / max(float(np.sum(novos_v)), 1.0)
        )

        p, v, f = self._montar_pressoes(I_v, pop_v, f_v)
        exposicao = p + v
        validos = (S_v > _EPS) & (pop_v > _EPS) & (exposicao > _EPS)
        n_validos = int(np.count_nonzero(validos))

        mudou_regime = False
        if n_validos > 0:
            pop_media = float(np.mean(pop_v[pop_v > _EPS]))
            pesos = (S_v[validos] / max(pop_media, 1.0)) * p_notif_v[validos]

            fracao_obs = np.clip(novos_v[validos] / S_v[validos], 0.0, 1.0)
            y_obs = self._fracao_para_taxa(fracao_obs)

            p_m = p[validos]
            v_m = v[validos]
            f_m = f[validos]
            lambdas_prev = self._beta0 * (1.0 + self._c * f_m) * (
                p_m + self._alpha * v_m
            )

            mudou_regime, desvio_global = self._detectar_mudanca_regime(
                lambdas_prev, y_obs, pesos
            )

            Phi = np.column_stack((p_m, f_m * p_m, v_m, f_m * v_m))
            W_Phi = Phi * pesos[:, None]
            G_turno = W_Phi.T @ Phi

            if mudou_regime:
                # Ancora temporariamente (c, alpha) proporcionalmente à curvatura do turno
                self._ancora_c_alpha = (self._c, self._alpha)
                self._peso_ancora = max(
                    1e-6,
                    0.15 * float(np.trace(G_turno)) * max(self._beta0 ** 2, 1e-4),
                )
                self._turnos_no_regime = 0
                gamma = self.fator_esquecimento_adaptativo
            else:
                self._peso_ancora *= 0.35
                if self._peso_ancora < 1e-9:
                    self._ancora_c_alpha = None
                    self._peso_ancora = 0.0
                gamma = self.fator_esquecimento

            self._G = gamma * self._G + G_turno
            self._b = gamma * self._b + (W_Phi.T @ y_obs)
            self._s = gamma * self._s + float(np.dot(pesos, y_obs * y_obs))
            self._peso_acumulado = gamma * self._peso_acumulado + float(np.sum(pesos))
            self._turnos_validos += 1
            self._turnos_no_regime += 1

            if not mudou_regime:
                if self._turnos_validos == 1:
                    self._baseline_desvio_relativo = desvio_global
                else:
                    self._baseline_desvio_relativo = (
                        0.75 * self._baseline_desvio_relativo + 0.25 * desvio_global
                    )

            self._beta0, self._c, self._alpha = self._resolver_parametros()

        resultado = ResultadoRegressao(
            beta0=self._beta0,
            acoplamento_fome=self._c,
            contagio_vizinhos=self._alpha,
            erro_mae=erro_mae,
            erro_rmse=erro_rmse,
            erro_relativo_global=erro_relativo_global,
            amostras_validas=n_validos,
            mudanca_regime=mudou_regime,
        )
        self._historico.append(resultado)
        return resultado
