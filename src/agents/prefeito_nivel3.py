from dataclasses import dataclass, fields
from typing import Any, Literal, Self

import numpy as np

from src.algorithms.regressao import RegressorContagio, ResultadoRegressao
from src.environment.cidade import Cidade
from src.environment.notificacao import observacao_saude
from src.environment.params import Params
from src.environment.state import CityState

from .planejador import (
    PesosPlanejamento,
    PlanejadorObras,
    PoliticaHorizonte,
    PrefeitoPlanejadorBase,
)
from .prefeito_base import (
    PARAMETROS_OCULTOS_DOENCA,
    ContextoTurnoPrefeito,
    DecisaoPrefeito,
    alocar_reativo,
    criar_contexto_turno,
)
from .saude import SecretarioSaude
from .secretario_base import SecretarioBase

FaseNivel3 = Literal["aquecimento", "planejamento"]

_TOL = 1e-9


@dataclass(frozen=True)
class RegistroErroNivel3:
    turno: int
    fase: FaseNivel3
    amostra_atualizada: bool
    amostras_validas: int
    beta0_est: float
    acoplamento_fome_est: float
    contagio_vizinhos_est: float
    erro_previsao_mae: float | None
    erro_previsao_rmse: float | None
    erro_relativo_global: float | None
    mudanca_regime: bool


@dataclass(frozen=True)
class _SnapshotEstimativaAnterior:
    suscetiveis_est: np.ndarray
    infectados_est: np.ndarray
    fome: np.ndarray


def calcular_erros_parametros(
    historico: tuple[RegistroErroNivel3, ...] | list[RegistroErroNivel3],
    params_reais_por_turno: Any,
) -> list[dict[str, float | int]]:
    """Compara estimativas registradas contra os parâmetros reais (uso exclusivo nos experimentos)."""
    relatorio: list[dict[str, float | int]] = []
    for reg in historico:
        alvo = (
            params_reais_por_turno(reg.turno)
            if callable(params_reais_por_turno)
            else params_reais_por_turno
        )
        b_real = float(alvo.beta0 if hasattr(alvo, "beta0") else alvo[0])
        c_real = float(alvo.acoplamento_fome if hasattr(alvo, "acoplamento_fome") else alvo[1])
        a_real = float(alvo.contagio_vizinhos if hasattr(alvo, "contagio_vizinhos") else alvo[2])

        erro_b = abs(reg.beta0_est - b_real)
        relatorio.append(
            {
                "turno": reg.turno,
                "erro_abs_beta0": erro_b,
                "erro_abs_acoplamento_fome": abs(reg.acoplamento_fome_est - c_real),
                "erro_abs_contagio_vizinhos": abs(reg.contagio_vizinhos_est - a_real),
                "erro_rel_beta0": erro_b / max(abs(b_real), 1e-9),
            }
        )
    return relatorio


class PrefeitoNivel3(PrefeitoPlanejadorBase):
    """Prefeito adaptativo sob observabilidade parcial: regressão online + planejador."""

    nome = "nivel3"

    def __init__(
        self,
        cidade: Cidade,
        params: Any,
        *,
        turnos_aquecimento: int = 3,
        horizonte: int = 6,
        politica_horizonte: PoliticaHorizonte = "rapida",
        pesos: PesosPlanejamento | None = None,
        planejador_obras: PlanejadorObras | None = None,
        regressor: RegressorContagio | None = None,
        fator_esquecimento: float = 0.85,
        fator_esquecimento_adaptativo: float = 0.0,
        limiar_mudanca_regime: float = 2.5,
        beta0_inicial: float = 0.2,
        acoplamento_fome_inicial: float = 0.5,
        contagio_vizinhos_inicial: float = 0.1,
        sec_alimentacao: SecretarioBase | None = None,
        sec_saude: SecretarioBase | None = None,
    ) -> None:
        if params is None:
            raise ValueError("PrefeitoNivel3 requer `params` públicos.")
        if turnos_aquecimento < 0:
            raise ValueError(f"turnos_aquecimento negativo: {turnos_aquecimento}")
        super().__init__(
            cidade,
            params,
            horizonte=horizonte,
            politica_horizonte=politica_horizonte,
            pesos=pesos,
            planejador_obras=planejador_obras,
            sec_alimentacao=sec_alimentacao,
            sec_saude=sec_saude,
        )
        self.turnos_aquecimento = int(turnos_aquecimento)
        self.regressor = (
            RegressorContagio(
                cidade.A,
                fator_esquecimento=fator_esquecimento,
                fator_esquecimento_adaptativo=fator_esquecimento_adaptativo,
                limiar_mudanca_regime=limiar_mudanca_regime,
                beta0_inicial=beta0_inicial,
                acoplamento_fome_inicial=acoplamento_fome_inicial,
                contagio_vizinhos_inicial=contagio_vizinhos_inicial,
            )
            if regressor is None
            else regressor
        )

        self._t_imune = max(0, int(self._param_publico("duracao_imunidade", 0)))
        self._imunes_fila_est = np.zeros((cidade.n, self._t_imune), dtype=float)
        self._ultimo_turno_fila_imunes: int | None = None
        self._turnos_executados = 0
        self._snapshot_anterior: _SnapshotEstimativaAnterior | None = None
        self._historico_erros: list[RegistroErroNivel3] = []

    @property
    def historico_erros(self) -> tuple[RegistroErroNivel3, ...]:
        return tuple(self._historico_erros)

    def _extrair_estimativas_saude(
        self, contexto: ContextoTurnoPrefeito
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = self.cidade.n
        prop_s = contexto.proposta_saude

        if prop_s.infectados_est.size == n:
            i_est = np.clip(prop_s.infectados_est.astype(float), 0.0, self.cidade.pop)
        else:
            i_est = np.zeros(n, dtype=float)
            for idx_reg in range(len(self.cidade.regioes)):
                bairros_r = np.flatnonzero(self.cidade.regiao == idx_reg)
                pop_r = float(self.cidade.pop[bairros_r].sum())
                inf_r = float(prop_s.infectados_est_reg[idx_reg]) if idx_reg < prop_s.infectados_est_reg.size else 0.0
                if pop_r > _TOL and inf_r > _TOL:
                    i_est[bairros_r] = inf_r * (self.cidade.pop[bairros_r] / pop_r)

        novos_est = (
            np.maximum(0.0, prop_s.novos_est.astype(float))
            if prop_s.novos_est.size == n
            else np.zeros(n, dtype=float)
        )
        p_notif = (
            np.clip(prop_s.p_notif.astype(float), 0.05, 1.0)
            if prop_s.p_notif.size == n
            else np.full(n, self._param_publico("p_notif_min", 0.3), dtype=float)
        )
        imunes_tot = (
            np.maximum(0.0, prop_s.imunes_est.astype(float))
            if prop_s.imunes_est.size == n
            else np.zeros(n, dtype=float)
        )
        s_est = (
            np.clip(prop_s.suscetiveis_est.astype(float), 0.0, self.cidade.pop)
            if prop_s.suscetiveis_est.size == n
            else np.maximum(0.0, self.cidade.pop - i_est - imunes_tot)
        )
        return s_est, i_est, novos_est, p_notif, imunes_tot

    def _atualizar_fila_imunes_estimada(
        self, contexto: ContextoTurnoPrefeito, imunes_tot_prop: np.ndarray
    ) -> np.ndarray:
        n = self.cidade.n
        if self._t_imune == 0:
            return np.zeros((n, 0), dtype=float)

        if isinstance(self._sec_saude, SecretarioSaude):
            imunes_sec = self._sec_saude.imunes_est
            if imunes_sec.shape == (n, self._t_imune):
                self._imunes_fila_est = imunes_sec
                return self._imunes_fila_est.copy()

        if self._ultimo_turno_fila_imunes != int(contexto.turno):
            doses_ant = (
                np.zeros(n, dtype=float)
                if contexto.doses_aplicadas_anterior is None
                else np.maximum(0.0, np.asarray(contexto.doses_aplicadas_anterior, dtype=float))
            )
            self._imunes_fila_est = np.roll(self._imunes_fila_est, -1, axis=1)
            self._imunes_fila_est[:, -1] = doses_ant
            self._ultimo_turno_fila_imunes = int(contexto.turno)

            if not np.allclose(self._imunes_fila_est.sum(axis=1), imunes_tot_prop, atol=1e-4):
                self._imunes_fila_est = np.repeat(
                    (imunes_tot_prop / self._t_imune)[:, None], self._t_imune, axis=1
                )
        return self._imunes_fila_est.copy()

    def _construir_params_estimados(self) -> Params:
        beta0_est, c_est, alpha_est = self.regressor.parametros_estimados
        dados = {
            campo.name: getattr(self.params_publicos, campo.name)
            for campo in fields(Params)
            if campo.name not in PARAMETROS_OCULTOS_DOENCA
        }
        dados["beta0"] = float(beta0_est)
        dados["acoplamento_fome"] = float(c_est)
        dados["contagio_vizinhos"] = float(alpha_est)
        return Params(**dados)

    def _construir_estado_proxy(
        self,
        contexto: ContextoTurnoPrefeito,
        params_est: Params,
        s_est: np.ndarray,
        i_est: np.ndarray,
        imunes_tot_prop: np.ndarray,
    ) -> CityState:
        n = self.cidade.n
        n_regioes = len(self.cidade.regioes)
        imunes_2d = self._atualizar_fila_imunes_estimada(contexto, imunes_tot_prop)
        imunes_sum = imunes_2d.sum(axis=1) if imunes_2d.shape[1] > 0 else np.zeros(n, dtype=float)
        i_proxy = np.clip(i_est, 0.0, self.cidade.pop)
        s_proxy = np.clip(
            np.minimum(s_est, np.maximum(0.0, self.cidade.pop - i_proxy - imunes_sum)),
            0.0,
            self.cidade.pop,
        )

        return CityState(
            S=s_proxy,
            I=i_proxy,
            imunes=imunes_2d,
            fome=contexto.fome.copy() if contexto.fome.size == n else np.zeros(n, dtype=float),
            seguranca=contexto.seguranca.copy() if contexto.seguranca.size == n else np.zeros(n, dtype=int),
            notificados=contexto.notificados.copy() if contexto.notificados.size == n else np.zeros(n, dtype=float),
            deposito=contexto.deposito.copy() if contexto.deposito.size == n_regioes else np.zeros(n_regioes, dtype=bool),
            posto=contexto.posto.copy() if contexto.posto.size == n_regioes else np.zeros(n_regioes, dtype=bool),
            saldo=float(contexto.saldo),
            turno=int(contexto.turno),
            params=params_est,
        )

    def _preparar_secretario_saude(
        self,
        proxy_estado: CityState,
        contexto: ContextoTurnoPrefeito,
        s_est: np.ndarray,
        i_est: np.ndarray,
        novos_est: np.ndarray,
        p_notif: np.ndarray,
    ) -> SecretarioBase:
        if self._sec_saude is not None:
            return self._sec_saude

        sec = self._obter_secretario_saude_padrao(proxy_estado.params)
        obs = observacao_saude(
            proxy_estado, self.cidade, doses_anteriores=contexto.doses_aplicadas_anterior
        )
        sec.carregar_estimativas(
            obs,
            proposta=contexto.proposta_saude,
            infectados_est=i_est,
            novos_est=novos_est,
            imunes_est=proxy_estado.imunes,
            suscetiveis_est=s_est,
            p_notif=p_notif,
        )
        return sec

    def _diagnostico_regressao(
        self, fase: FaseNivel3, reg_res: ResultadoRegressao | None
    ) -> dict[str, Any]:
        beta0_est, c_est, alpha_est = self.regressor.parametros_estimados
        return {
            "fase": fase,
            "parametros_estimados": {
                "beta0": beta0_est,
                "acoplamento_fome": c_est,
                "contagio_vizinhos": alpha_est,
            },
            "erro_previsao_mae": None if reg_res is None else reg_res.erro_mae,
            "erro_previsao_rmse": None if reg_res is None else reg_res.erro_rmse,
            "erro_relativo_global": None if reg_res is None else reg_res.erro_relativo_global,
            "mudanca_regime": False if reg_res is None else reg_res.mudanca_regime,
        }

    def _decidir(self, contexto: ContextoTurnoPrefeito) -> DecisaoPrefeito:
        s_est, i_est, novos_est, p_notif, imunes_tot_prop = self._extrair_estimativas_saude(contexto)

        reg_res: ResultadoRegressao | None = None
        if self._snapshot_anterior is not None:
            reg_res = self.regressor.atualizar(
                S=self._snapshot_anterior.suscetiveis_est,
                I=self._snapshot_anterior.infectados_est,
                pop=self.cidade.pop,
                fome=self._snapshot_anterior.fome,
                novos=novos_est,
                p_notif=p_notif,
            )

        em_aquecimento = self._turnos_executados < self.turnos_aquecimento
        fase: FaseNivel3 = "aquecimento" if em_aquecimento else "planejamento"
        beta0_est, c_est, alpha_est = self.regressor.parametros_estimados
        self._historico_erros.append(
            RegistroErroNivel3(
                turno=int(contexto.turno),
                fase=fase,
                amostra_atualizada=(reg_res is not None),
                amostras_validas=0 if reg_res is None else reg_res.amostras_validas,
                beta0_est=beta0_est,
                acoplamento_fome_est=c_est,
                contagio_vizinhos_est=alpha_est,
                erro_previsao_mae=None if reg_res is None else reg_res.erro_mae,
                erro_previsao_rmse=None if reg_res is None else reg_res.erro_rmse,
                erro_relativo_global=None if reg_res is None else reg_res.erro_relativo_global,
                mudanca_regime=False if reg_res is None else reg_res.mudanca_regime,
            )
        )

        diag_reg = self._diagnostico_regressao(fase, reg_res)
        if em_aquecimento:
            self._atualizar_fila_imunes_estimada(contexto, imunes_tot_prop)
            self.ultimo_planejamento = None
            aloc_alim, aloc_saude, caixa = alocar_reativo(self.cidade, contexto)
            decisao = DecisaoPrefeito(
                obra=None,
                alocacao_alimentacao=aloc_alim,
                alocacao_saude=aloc_saude,
                diagnostico={
                    "estrategia": self.nome,
                    "turno": contexto.turno,
                    "verba_alimentacao": aloc_alim.verba_total,
                    "verba_saude": aloc_saude.verba_total,
                    "custo_obra": 0.0,
                    "caixa_preservado": caixa,
                    **diag_reg,
                },
            )
        else:
            params_est = self._construir_params_estimados()
            proxy_estado = self._construir_estado_proxy(
                contexto, params_est, s_est, i_est, imunes_tot_prop
            )
            sec_alim = self._preparar_secretario_alimentacao(proxy_estado, contexto)
            sec_saude = self._preparar_secretario_saude(
                proxy_estado, contexto, s_est, i_est, novos_est, p_notif
            )
            # Garante que o planejador nunca enxerga estado_real/params_reais
            ctx_publico = criar_contexto_turno(
                proxy_estado,
                self.cidade,
                contexto.proposta_alimentacao,
                contexto.proposta_saude,
                doses_aplicadas_anterior=contexto.doses_aplicadas_anterior,
                incluir_estado_real=False,
            )
            res_obras = self.planejador_obras.planejar(
                proxy_estado, ctx_publico, sec_alimentacao=sec_alim, sec_saude=sec_saude
            )
            self.ultimo_planejamento = res_obras
            decisao = self._montar_decisao_planejada(contexto, res_obras, diag_reg)

        fome_turno = (
            contexto.fome.copy()
            if contexto.fome.size == self.cidade.n
            else np.zeros(self.cidade.n, dtype=float)
        )
        self._snapshot_anterior = _SnapshotEstimativaAnterior(
            suscetiveis_est=s_est.copy(),
            infectados_est=i_est.copy(),
            fome=fome_turno,
        )
        self._turnos_executados += 1
        return decisao

    def _resetar_estado_interno(self) -> None:
        super()._resetar_estado_interno()
        self.regressor.resetar()
        self._imunes_fila_est.fill(0.0)
        self._ultimo_turno_fila_imunes = None
        self._turnos_executados = 0
        self._snapshot_anterior = None
        self._historico_erros.clear()

    def _clonar_estado_interno(self, origem: Self) -> None:
        super()._clonar_estado_interno(origem)
        self.regressor = origem.regressor.clonar()
        self._imunes_fila_est = origem._imunes_fila_est.copy()
        self._ultimo_turno_fila_imunes = origem._ultimo_turno_fila_imunes
        self._turnos_executados = origem._turnos_executados
        self._snapshot_anterior = (
            None
            if origem._snapshot_anterior is None
            else _SnapshotEstimativaAnterior(
                suscetiveis_est=origem._snapshot_anterior.suscetiveis_est.copy(),
                infectados_est=origem._snapshot_anterior.infectados_est.copy(),
                fome=origem._snapshot_anterior.fome.copy(),
            )
        )
        self._historico_erros = list(origem._historico_erros)
