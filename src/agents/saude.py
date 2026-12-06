from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.algorithms.rotas import (
    ResultadoRota,
    calcular_t_min,
    rota_limitada_por_orcamento,
    rota_vizinho_mais_proximo,
)
from src.environment.cidade import Cidade
from src.environment.params import Params

from .propostas import (
    CRITERIOS_PRIORIDADE_SAUDE_VALIDOS,
    AlgoritmoBusca,
    AlocacaoSaude,
    CriterioPrioridadeSaude,
    EstimativaSaude,
    ExecucaoSaudeRegiao,
    ObservacaoSaude,
    PropostaSaude,
    PropostaSaudeRegiao,
    ResultadoExecucaoSaude,
)
from .secretario_base import SecretarioBase

CalculadorRota = Callable[[Cidade, str, list[str], AlgoritmoBusca], Any]

_TOL = 1e-9


def _extrair_distancia_rota(rota: Any) -> float:
    """Extrai a distância total independentemente do formato retornado pela busca."""
    if rota is None:
        return 0.0
    if isinstance(rota, (int, float, np.floating)):
        return float(rota)
    if isinstance(rota, dict):
        for chave in ("distancia_total", "distancia", "custo"):
            if chave in rota:
                return float(rota[chave])
    for attr in ("distancia_total", "distancia", "custo"):
        if hasattr(rota, attr):
            return float(getattr(rota, attr))
    if isinstance(rota, tuple) and len(rota) >= 2:
        return float(rota[1])
    raise TypeError(
        f"Não foi possível extrair a distância do objeto de rota: {type(rota)!r}"
    )


@dataclass
class _SnapshotPreTurno:
    """Backup interno para garantir idempotência ao re-observar o mesmo turno."""

    infectados_est: np.ndarray
    imunes_est: np.ndarray
    doses_consumidas: np.ndarray


class SecretarioSaude(
    SecretarioBase[
        ObservacaoSaude,
        PropostaSaude,
        AlocacaoSaude,
        ResultadoExecucaoSaude,
    ]
):
    """
    Secretário da Saúde:
      - usa p_notif recebido na observação para estimar novos_est, infectados_est (Î) e suscetiveis_est (Ŝ);
      - propõe M_r, T_r e P_r = M_r + T_r por região;
      - executa a alocação V_r com divisão proporcional, piso T_min e prioridade
        ('mais_proximos' ou 'mais_infectados'), devolvendo sobras ao saldo.
    """

    def __init__(
        self,
        cidade: Cidade,
        params: Params,
        algoritmo_busca: AlgoritmoBusca = "astar",
        criterio_prioridade: CriterioPrioridadeSaude = "mais_proximos",
        calculador_rota: CalculadorRota | None = None,
        infectados_est_inicial: np.ndarray | None = None,
    ) -> None:
        super().__init__(cidade, params, algoritmo_busca)
        self._criterio_prioridade: CriterioPrioridadeSaude = "mais_proximos"
        self.definir_criterio_prioridade(criterio_prioridade)
        self._calculador_rota: CalculadorRota | None = calculador_rota

        n = self.cidade.n
        self._t_imune: int = max(0, int(self.params.duracao_imunidade))

        if infectados_est_inicial is not None:
            inicial = np.asarray(infectados_est_inicial, dtype=float)
            if inicial.shape != (n,):
                raise ValueError(
                    f"infectados_est_inicial deve ter shape ({n},), recebeu {inicial.shape}"
                )
            self._infectados_est: np.ndarray = np.clip(inicial, 0.0, self.cidade.pop)
        else:
            self._infectados_est = np.zeros(n, dtype=float)

        self._imunes_est: np.ndarray = np.zeros((n, self._t_imune), dtype=float)
        self._novos_est: np.ndarray = np.zeros(n, dtype=float)
        self._p_notif: np.ndarray = np.ones(n, dtype=float)
        self._suscetiveis_est: np.ndarray = np.maximum(
            0.0, self.cidade.pop - self._infectados_est
        )
        self._doses_pendentes: np.ndarray = np.zeros(n, dtype=float)

        self._ultimo_turno_estimado: int | None = None
        self._snapshot_pre_turno: _SnapshotPreTurno | None = None
        self._ultima_estimativa: EstimativaSaude | None = None

        self._cache_dist_rota: dict[
            tuple[AlgoritmoBusca, str, frozenset[str]], float
        ] = {}

    # ------------------------------------------------------------------
    # Configuração de interface e propriedades de estimativas
    # ------------------------------------------------------------------

    @property
    def criterio_prioridade(self) -> CriterioPrioridadeSaude:
        return self._criterio_prioridade

    def definir_criterio_prioridade(
        self, criterio: CriterioPrioridadeSaude
    ) -> None:
        """Define o critério do passo 5 ('mais_proximos' ou 'mais_infectados')."""
        if criterio not in CRITERIOS_PRIORIDADE_SAUDE_VALIDOS:
            raise ValueError(
                f"Critério de prioridade inválido: {criterio!r}. "
                f"Use um de: {sorted(CRITERIOS_PRIORIDADE_SAUDE_VALIDOS)}."
            )
        self._criterio_prioridade = criterio

    @property
    def estimativa_atual(self) -> EstimativaSaude | None:
        return self._ultima_estimativa

    @property
    def novos_est(self) -> np.ndarray:
        return self._novos_est.copy()

    @property
    def infectados_est(self) -> np.ndarray:
        return self._infectados_est.copy()

    @property
    def suscetiveis_est(self) -> np.ndarray:
        return self._suscetiveis_est.copy()

    @property
    def imunes_est(self) -> np.ndarray:
        return self._imunes_est.copy()

    @property
    def imunes_est_total(self) -> np.ndarray:
        if self._t_imune == 0:
            return np.zeros(self.cidade.n, dtype=float)
        return self._imunes_est.sum(axis=1)

    @property
    def p_notif_atual(self) -> np.ndarray:
        return self._p_notif.copy()

    def registrar_doses_aplicadas(self, doses: np.ndarray) -> None:
        """
        Registra as doses aplicadas no Passo 5 para serem abatidas de Î_i
        e inseridas na fila `imunes[i]` na observação do turno seguinte.
        """
        arr = np.asarray(doses, dtype=float)
        if arr.shape != (self.cidade.n,):
            raise ValueError(
                f"doses deve ter shape ({self.cidade.n},), recebeu {arr.shape}"
            )
        self._doses_pendentes = np.maximum(0.0, arr)

    # ------------------------------------------------------------------
    # Roteamento e distâncias
    # ------------------------------------------------------------------

    def _calcular_rota_nn(
        self, origem: str, destinos: list[str], algoritmo: AlgoritmoBusca
    ) -> Any:
        if self._calculador_rota is not None:
            return self._calculador_rota(self.cidade, origem, destinos, algoritmo)
        return rota_vizinho_mais_proximo(
            self.cidade.grafo,
            origem,
            destinos,
            custo_km=self.params.custo_km,
            algoritmo=algoritmo,
        )

    def _distancia_rota_cached(self, origem: str, destinos: set[str]) -> float:
        if not destinos:
            return 0.0
        destinos_efetivos = destinos - {origem}
        if not destinos_efetivos:
            return 0.0

        chave = (self.algoritmo_busca, origem, frozenset(destinos_efetivos))
        if chave not in self._cache_dist_rota:
            rota = self._calcular_rota_nn(
                origem,
                sorted(destinos_efetivos),
                self.algoritmo_busca,
            )
            self._cache_dist_rota[chave] = _extrair_distancia_rota(rota)
        return self._cache_dist_rota[chave]

    def _calcular_t_min_regiao(self, origem: str, ativos: list[str]) -> float:
        if not ativos:
            return 0.0
        custo_km = self.params.custo_km
        if self._calculador_rota is None:
            res = calcular_t_min(
                self.cidade.grafo,
                origem,
                ativos,
                custo_km=custo_km,
                algoritmo=self.algoritmo_busca,
            )
            return res.custo
        dist_min = min(self._distancia_rota_cached(origem, {b}) for b in ativos)
        return custo_km * dist_min

    def _executar_rota_orcamento(
        self,
        origem: str,
        alvos_ordenados: list[str],
        orcamento_transporte: float,
    ) -> ResultadoRota:
        custo_km = self.params.custo_km
        # A ordem de prioridade só vale quando falta verba, senão a rota fica mais longa que a prevista e os bairros mais distantes ficam sem doses
        alvos = set(alvos_ordenados) - {origem}
        if alvos and custo_km * self._distancia_rota_cached(origem, alvos) <= orcamento_transporte + _TOL:
            rota_prevista = self._calcular_rota_nn(origem, sorted(alvos), self.algoritmo_busca)
            alvos_ordenados = [b for b in dict.fromkeys(rota_prevista.caminho) if b in alvos]
        if self._calculador_rota is None:
            return rota_limitada_por_orcamento(
                self.cidade.grafo,
                origem=origem,
                alvos_ordenados=alvos_ordenados,
                orcamento_transporte=orcamento_transporte,
                custo_km=custo_km,
                algoritmo=self.algoritmo_busca,
            )

        # Fallback compatível com calculador_rota injetado
        atual = origem
        caminho = [origem]
        visitados: list[str] = []
        nao_visitados: list[str] = []
        distancia_total = 0.0

        for alvo in dict.fromkeys(alvos_ordenados):
            if alvo == atual:
                visitados.append(alvo)
                continue
            rota_trecho = self._calcular_rota_nn(
                atual, [alvo], self.algoritmo_busca
            )
            dist_trecho = _extrair_distancia_rota(rota_trecho)
            nova_dist = distancia_total + dist_trecho
            if custo_km * nova_dist <= orcamento_transporte + _TOL:
                visitados.append(alvo)
                caminho.append(alvo)
                distancia_total = nova_dist
                atual = alvo
            else:
                nao_visitados.append(alvo)

        return ResultadoRota(
            algoritmo=self.algoritmo_busca,
            origem=origem,
            alvos_visitados=visitados,
            alvos_nao_visitados=nao_visitados,
            caminho=caminho,
            trechos=[],
            distancia_total=distancia_total,
            custo_transporte=custo_km * distancia_total,
            nos_expandidos=0,
            tempo_s=0.0,
        )

    # ------------------------------------------------------------------
    # Atualização de estimativas (Passos 1 e 2)
    # ------------------------------------------------------------------

    def _validar_vetor_1d(
        self, valor: Any, nome: str, tamanho: int, *, dtype: Any = float
    ) -> np.ndarray:
        arr = np.asarray(valor, dtype=dtype)
        if arr.shape != (tamanho,):
            raise ValueError(f"{nome} deve ter shape ({tamanho},), recebeu {arr.shape}")
        return arr

    def _validar_p_notif(self, valor: Any) -> np.ndarray:
        p_notif = self._validar_vetor_1d(valor, "p_notif", self.cidade.n)
        if np.any(p_notif <= _TOL):
            raise ValueError(
                "Todos os valores de p_notif devem ser > 0 para estimar novos casos"
            )
        return p_notif

    def _normalizar_imunes_est(self, imunes_est: np.ndarray | None) -> np.ndarray:
        n = self.cidade.n
        if self._t_imune == 0:
            if imunes_est is not None:
                arr_im = np.asarray(imunes_est, dtype=float)
                if arr_im.shape not in ((n, 0), (n,)):
                    raise ValueError(
                        f"imunes_est deve ter shape ({n}, 0) ou ({n},), recebeu {arr_im.shape}"
                    )
            return np.zeros((n, 0), dtype=float)
        if imunes_est is None:
            return np.zeros((n, self._t_imune), dtype=float)
        arr_im = np.asarray(imunes_est, dtype=float)
        if arr_im.shape == (n, self._t_imune):
            return np.maximum(0.0, arr_im)
        if arr_im.shape == (n,):
            tot = np.maximum(0.0, arr_im)
            return np.repeat((tot / self._t_imune)[:, None], self._t_imune, axis=1)
        raise ValueError(
            f"imunes_est deve ter shape ({n}, {self._t_imune}) ou ({n},), "
            f"recebeu {arr_im.shape}"
        )

    def _validar_observacao(
        self, observacao: ObservacaoSaude
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        n = self.cidade.n
        n_regioes = len(self.cidade.regioes)

        p_notif = self._validar_p_notif(observacao.p_notif)
        notificados = np.maximum(0.0, self._validar_vetor_1d(observacao.notificados, "notificados", n))
        self._validar_vetor_1d(observacao.posto, "posto", n_regioes, dtype=bool)
        doses_obs = (
            None
            if observacao.doses_aplicadas_anterior is None
            else self._validar_vetor_1d(
                observacao.doses_aplicadas_anterior, "doses_aplicadas_anterior", n
            )
        )
        return p_notif, notificados, doses_obs

    def _registrar_estimativa(
        self,
        turno: int,
        *,
        p_notif: np.ndarray,
        novos_est: np.ndarray,
        infectados_est: np.ndarray,
        imunes_est: np.ndarray,
        suscetiveis_est: np.ndarray,
    ) -> EstimativaSaude:
        n_regioes = len(self.cidade.regioes)
        imunes_total = (
            imunes_est.sum(axis=1)
            if self._t_imune > 0 and imunes_est.ndim == 2 and imunes_est.shape[1] > 0
            else np.zeros(self.cidade.n, dtype=float)
        )

        self._p_notif = p_notif.copy()
        self._novos_est = novos_est.copy()
        self._infectados_est = infectados_est.copy()
        self._imunes_est = imunes_est.copy()
        self._suscetiveis_est = suscetiveis_est.copy()

        infectados_est_reg = np.bincount(
            self.cidade.regiao,
            weights=self._infectados_est,
            minlength=n_regioes,
        )

        self._ultima_estimativa = EstimativaSaude(
            turno=int(turno),
            p_notif=self._p_notif.copy(),
            novos_est=self._novos_est.copy(),
            infectados_est=self._infectados_est.copy(),
            suscetiveis_est=self._suscetiveis_est.copy(),
            imunes_est=imunes_total.copy(),
            infectados_est_reg=infectados_est_reg,
        )
        return self._ultima_estimativa

    def carregar_estimativas(
        self,
        observacao: ObservacaoSaude,
        *,
        proposta: PropostaSaude | None = None,
        infectados_est: np.ndarray | None = None,
        novos_est: np.ndarray | None = None,
        imunes_est: np.ndarray | None = None,
        suscetiveis_est: np.ndarray | None = None,
        p_notif: np.ndarray | None = None,
    ) -> EstimativaSaude:
        """Carrega observação e estimativas pré-computadas sem expor atributos privados."""
        n = self.cidade.n
        p_notif_obs, _, _ = self._validar_observacao(observacao)
        p_notif_arr = p_notif_obs if p_notif is None else self._validar_p_notif(p_notif)

        inf_arr = (
            np.zeros(n, dtype=float)
            if infectados_est is None
            else np.clip(self._validar_vetor_1d(infectados_est, "infectados_est", n), 0.0, self.cidade.pop)
        )
        novos_arr = (
            np.zeros(n, dtype=float)
            if novos_est is None
            else np.maximum(0.0, self._validar_vetor_1d(novos_est, "novos_est", n))
        )
        imunes_arr = self._normalizar_imunes_est(imunes_est)
        imunes_total = imunes_arr.sum(axis=1) if self._t_imune > 0 else np.zeros(n, dtype=float)
        susc_arr = (
            np.maximum(0.0, self.cidade.pop - inf_arr - imunes_total)
            if suscetiveis_est is None
            else np.clip(self._validar_vetor_1d(suscetiveis_est, "suscetiveis_est", n), 0.0, self.cidade.pop)
        )

        if proposta is not None and proposta.turno != observacao.turno:
            raise ValueError(
                f"Turno da proposta ({proposta.turno}) difere da observação ({observacao.turno})."
            )

        self.ultima_observacao = observacao
        self.ultima_proposta = proposta
        self._doses_pendentes = np.zeros(n, dtype=float)
        self._snapshot_pre_turno = None
        self._ultimo_turno_estimado = int(observacao.turno)

        return self._registrar_estimativa(
            observacao.turno,
            p_notif=p_notif_arr,
            novos_est=novos_arr,
            infectados_est=inf_arr,
            imunes_est=imunes_arr,
            suscetiveis_est=susc_arr,
        )

    def _atualizar_estado(self, observacao: ObservacaoSaude) -> None:
        self._atualizar_estimativas(observacao)

    def _atualizar_estimativas(
        self, observacao: ObservacaoSaude
    ) -> EstimativaSaude:
        n = self.cidade.n
        p_notif, notificados, doses_obs = self._validar_observacao(observacao)

        if (
            self._ultimo_turno_estimado == observacao.turno
            and self._snapshot_pre_turno is None
            and self._ultima_estimativa is not None
        ):
            return self._ultima_estimativa

        if (
            self._ultimo_turno_estimado == observacao.turno
            and self._snapshot_pre_turno is not None
        ):
            self._infectados_est = self._snapshot_pre_turno.infectados_est.copy()
            self._imunes_est = self._snapshot_pre_turno.imunes_est.copy()
            doses_prev = (
                doses_obs
                if doses_obs is not None
                else self._snapshot_pre_turno.doses_consumidas
            )
        else:
            doses_prev = (
                doses_obs if doses_obs is not None else self._doses_pendentes
            )
            self._snapshot_pre_turno = _SnapshotPreTurno(
                infectados_est=self._infectados_est.copy(),
                imunes_est=self._imunes_est.copy(),
                doses_consumidas=doses_prev.copy(),
            )
            self._doses_pendentes = np.zeros(n, dtype=float)
            self._ultimo_turno_estimado = observacao.turno

        doses_i = np.maximum(0.0, doses_prev)
        novos_est = notificados / p_notif
        infectados_est = np.clip(
            self._infectados_est + novos_est - doses_i,
            0.0,
            self.cidade.pop,
        )

        if self._t_imune > 0:
            imunes_est = np.roll(self._imunes_est, -1, axis=1)
            imunes_est[:, -1] = doses_i
            imunes_total = imunes_est.sum(axis=1)
        else:
            imunes_est = self._imunes_est
            imunes_total = np.zeros(n, dtype=float)

        suscetiveis_est = np.maximum(
            0.0, self.cidade.pop - infectados_est - imunes_total
        )

        return self._registrar_estimativa(
            observacao.turno,
            p_notif=p_notif,
            novos_est=novos_est,
            infectados_est=infectados_est,
            imunes_est=imunes_est,
            suscetiveis_est=suscetiveis_est,
        )

    # ------------------------------------------------------------------
    # Passo 3: Proposta regional (M_r, T_r, P_r = M_r + T_r)
    # ------------------------------------------------------------------

    def _propor(self, observacao: ObservacaoSaude) -> PropostaSaude:
        if self._ultima_estimativa is None or (
            self._ultima_estimativa.turno != observacao.turno
        ):
            self._atualizar_estimativas(observacao)

        preco_med = self.params.preco_med
        custo_km = self.params.custo_km
        posto = np.asarray(observacao.posto, dtype=bool)

        por_regiao: list[PropostaSaudeRegiao] = []

        for r, regiao in enumerate(self.cidade.regioes):
            indices_r = np.flatnonzero(self.cidade.regiao == r)
            ativos_idx = indices_r[self._infectados_est[indices_r] > _TOL]

            if len(ativos_idx) == 0:
                por_regiao.append(
                    PropostaSaudeRegiao(
                        regiao=regiao,
                        infectados_est_reg=0.0,
                        med_previsto=0.0,
                        transp_previsto=0.0,
                        dist_rota=0.0,
                        dist_rota_posto=0.0,
                        transp_min=0.0,
                        bairros_alvo=(),
                    )
                )
                continue

            ativos = [self.cidade.ids[int(i)] for i in ativos_idx]
            i_est_r = float(self._infectados_est[ativos_idx].sum())

            tem_posto = bool(posto[r])
            origem_atual = self.origem_para_regiao(r, tem_posto)
            origem_posto = self.origem_para_regiao(r, tem_instalacao=True)

            ativos_set = set(ativos)
            d_atual = self._distancia_rota_cached(origem_atual, ativos_set)
            d_posto = (
                d_atual
                if origem_posto == origem_atual
                else self._distancia_rota_cached(origem_posto, ativos_set)
            )
            t_min = self._calcular_t_min_regiao(origem_atual, ativos)

            por_regiao.append(
                PropostaSaudeRegiao(
                    regiao=regiao,
                    infectados_est_reg=i_est_r,
                    med_previsto=i_est_r * preco_med,
                    transp_previsto=custo_km * d_atual,
                    dist_rota=d_atual,
                    dist_rota_posto=d_posto,
                    transp_min=t_min,
                    bairros_alvo=tuple(ativos),
                )
            )

        return PropostaSaude(
            turno=observacao.turno,
            por_regiao=tuple(por_regiao),
            infectados_est=self._infectados_est.copy(),
            novos_est=self._novos_est.copy(),
            suscetiveis_est=self._suscetiveis_est.copy(),
            imunes_est=self.imunes_est_total,
            p_notif=self._p_notif.copy(),
        )

    # ------------------------------------------------------------------
    # Passo 5: Execução proporcional com piso T_min e critério de prioridade
    # ------------------------------------------------------------------

    def _ordenar_alvos_prioridade(
        self, origem: str, ativos: list[str]
    ) -> list[str]:
        """Ordena os bairros ativos da região pelo critério escolhido na interface."""
        if self._criterio_prioridade == "mais_proximos":
            return sorted(
                ativos,
                key=lambda b: (
                    self._distancia_rota_cached(origem, {b}),
                    -float(self._infectados_est[self.cidade.ids.index(b)]),
                    b,
                ),
            )
        return sorted(
            ativos,
            key=lambda b: (
                -float(self._infectados_est[self.cidade.ids.index(b)]),
                self._distancia_rota_cached(origem, {b}),
                b,
            ),
        )

    def _distribuir_doses_rota(
        self, bairros_rota: list[str], med_exec: float
    ) -> tuple[np.ndarray, float]:
        """
        Passo 6: doses = M' / preco_med, distribuídas entre os bairros da rota,
        proporcional a Î_i e no máximo Î_i em cada bairro.
        """
        doses = np.zeros(self.cidade.n, dtype=float)
        if not bairros_rota or med_exec <= _TOL:
            return doses, 0.0

        indices = np.array(
            [self.cidade.ids.index(b) for b in bairros_rota], dtype=int
        )
        i_rota = self._infectados_est[indices]
        soma_i_rota = float(i_rota.sum())
        if soma_i_rota <= _TOL:
            return doses, 0.0

        preco_med = self.params.preco_med
        if preco_med <= _TOL:
            doses[indices] = np.where(i_rota > _TOL, i_rota, 0.0)
            return doses, 0.0

        doses_disponiveis = med_exec / preco_med
        alocadas = np.minimum(i_rota, doses_disponiveis * (i_rota / soma_i_rota))
        doses[indices] = np.where(alocadas > _TOL, alocadas, 0.0)
        gasto_med = min(med_exec, float(doses[indices].sum() * preco_med))
        return doses, gasto_med

    def _executar_regiao(
        self,
        idx_regiao: int,
        regiao: str,
        verba_regiao: float,
        prop_reg: PropostaSaudeRegiao,
        tem_posto: bool,
    ) -> ExecucaoSaudeRegiao:
        pedido_r = prop_reg.pedido
        ativos = list(prop_reg.bairros_alvo)
        doses_zero = np.zeros(self.cidade.n, dtype=float)

        if verba_regiao <= _TOL or pedido_r <= _TOL or not ativos:
            return ExecucaoSaudeRegiao(
                regiao=regiao,
                verba_recebida=verba_regiao,
                razao=0.0,
                med_exec=0.0,
                transp_exec=0.0,
                transp_min=prop_reg.transp_min,
                gasto_med=0.0,
                gasto_transporte=0.0,
                rota=None,
                doses=doses_zero,
            )

        # 1. rho = V_r / P_r
        razao = verba_regiao / pedido_r

        # 2. M' = rho * M_r, T' = rho * T_r
        med_exec = razao * prop_reg.med_previsto
        transp_exec = razao * prop_reg.transp_previsto

        # 3. T_min = custo da rota até o bairro mais próximo da região
        origem = self.origem_para_regiao(idx_regiao, tem_posto)
        t_min = prop_reg.transp_min

        # 4. Piso de transporte T_min
        if transp_exec < t_min - _TOL:
            if verba_regiao < t_min - _TOL:
                return ExecucaoSaudeRegiao(
                    regiao=regiao,
                    verba_recebida=verba_regiao,
                    razao=razao,
                    med_exec=0.0,
                    transp_exec=0.0,
                    transp_min=t_min,
                    gasto_med=0.0,
                    gasto_transporte=0.0,
                    rota=None,
                    doses=doses_zero,
                )
            transp_exec = min(verba_regiao, t_min)
            med_exec = max(0.0, verba_regiao - transp_exec)

        # 5. Rota: incluir bairros em ordem de prioridade enquanto custo <= T'
        alvos_ordenados = self._ordenar_alvos_prioridade(origem, ativos)
        rota = self._executar_rota_orcamento(
            origem=origem,
            alvos_ordenados=alvos_ordenados,
            orcamento_transporte=transp_exec,
        )

        if not rota.alvos_visitados:
            return ExecucaoSaudeRegiao(
                regiao=regiao,
                verba_recebida=verba_regiao,
                razao=razao,
                med_exec=med_exec,
                transp_exec=transp_exec,
                transp_min=t_min,
                gasto_med=0.0,
                gasto_transporte=0.0,
                rota=rota,
                doses=doses_zero,
            )

        # 6. Doses = M' / preco_med, proporcional a Î_i e <= Î_i nos bairros da rota
        doses_reg, gasto_med = self._distribuir_doses_rota(
            rota.alvos_visitados, med_exec
        )

        return ExecucaoSaudeRegiao(
            regiao=regiao,
            verba_recebida=verba_regiao,
            razao=razao,
            med_exec=med_exec,
            transp_exec=transp_exec,
            transp_min=t_min,
            gasto_med=gasto_med,
            gasto_transporte=rota.custo_transporte,
            rota=rota,
            doses=doses_reg,
        )

    def _executar(
        self,
        alocacao: AlocacaoSaude,
        observacao: ObservacaoSaude,
    ) -> ResultadoExecucaoSaude:
        n_regioes = len(self.cidade.regioes)
        if alocacao.verba_saude.shape != (n_regioes,):
            raise ValueError(
                f"verba_saude deve ter shape ({n_regioes},), recebeu {alocacao.verba_saude.shape}"
            )

        if self.ultima_proposta is None or (
            self.ultima_proposta.turno != observacao.turno
        ):
            proposta = self._propor(observacao)
            self.ultima_proposta = proposta
        else:
            proposta = self.ultima_proposta

        posto = np.asarray(observacao.posto, dtype=bool)
        por_regiao: list[ExecucaoSaudeRegiao] = []
        rotas: list[Any] = []
        doses_totais = np.zeros(self.cidade.n, dtype=float)
        gasto_med_total = 0.0
        gasto_transp_total = 0.0

        for r, regiao in enumerate(self.cidade.regioes):
            v_r = float(alocacao.verba_saude[r])
            exec_reg = self._executar_regiao(
                idx_regiao=r,
                regiao=regiao,
                verba_regiao=v_r,
                prop_reg=proposta.por_regiao[r],
                tem_posto=bool(posto[r]),
            )
            por_regiao.append(exec_reg)
            gasto_med_total += exec_reg.gasto_med
            gasto_transp_total += exec_reg.gasto_transporte

            if exec_reg.rota is not None and exec_reg.rota.alvos_visitados:
                rotas.append(exec_reg.rota)

            doses_totais += exec_reg.doses

        # Registra as doses aplicadas para atualização de Î_i no próximo turno
        self.registrar_doses_aplicadas(doses_totais)

        return ResultadoExecucaoSaude(
            turno=observacao.turno,
            verba_recebida=alocacao.verba_total,
            gasto_insumo=gasto_med_total,
            gasto_transporte=gasto_transp_total,
            rotas=rotas,
            doses=doses_totais,
            por_regiao=tuple(por_regiao),
        )

    # ------------------------------------------------------------------
    # Ciclo de vida e clonagem para o Planejador
    # ------------------------------------------------------------------

    def _resetar_estado_interno(self) -> None:
        n = self.cidade.n
        self._infectados_est = np.zeros(n, dtype=float)
        self._imunes_est = np.zeros((n, self._t_imune), dtype=float)
        self._novos_est = np.zeros(n, dtype=float)
        self._p_notif = np.ones(n, dtype=float)
        self._suscetiveis_est = self.cidade.pop.copy()
        self._doses_pendentes = np.zeros(n, dtype=float)
        self._ultimo_turno_estimado = None
        self._snapshot_pre_turno = None
        self._ultima_estimativa = None

    def _clonar_estado_interno(self, origem: SecretarioSaude) -> None:
        self._cache_dist_rota = (
            origem._cache_dist_rota if self.cidade is origem.cidade else {}
        )
        self._criterio_prioridade = origem._criterio_prioridade
        self._t_imune = origem._t_imune
        self._infectados_est = origem._infectados_est.copy()
        self._imunes_est = origem._imunes_est.copy()
        self._novos_est = origem._novos_est.copy()
        self._p_notif = origem._p_notif.copy()
        self._suscetiveis_est = origem._suscetiveis_est.copy()
        self._doses_pendentes = origem._doses_pendentes.copy()
        self._ultimo_turno_estimado = origem._ultimo_turno_estimado
        self._ultima_estimativa = origem._ultima_estimativa
        if origem._snapshot_pre_turno is not None:
            self._snapshot_pre_turno = _SnapshotPreTurno(
                infectados_est=origem._snapshot_pre_turno.infectados_est.copy(),
                imunes_est=origem._snapshot_pre_turno.imunes_est.copy(),
                doses_consumidas=origem._snapshot_pre_turno.doses_consumidas.copy(),
            )
        else:
            self._snapshot_pre_turno = None
