from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from src.algorithms.rotas import (
    ResultadoRota,
    calcular_t_min,
    rota_limitada_por_orcamento,
    rota_vizinho_mais_proximo,
)
from src.environment.cidade import Cidade, ID_PREFEITURA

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

    infectados_est: dict[str, float]
    imunes_est: dict[str, deque[float]]
    doses_consumidas: dict[str, float]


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
      - calcula p_notif[i] com base nos postos ativos (prefeitura + postos regionais);
      - estima novos_est[i], infectados_est[i] (Î_i) e suscetiveis_est[i] (Ŝ_i);
      - propõe M_r, T_r e P_r = M_r + T_r por região;
      - executa a alocação v_r com divisão proporcional, piso T_min e prioridade
        ('mais_proximos' ou 'mais_infectados'), devolvendo sobras ao saldo.
    """

    def __init__(
        self,
        cidade: Cidade,
        params: Any,
        algoritmo_busca: AlgoritmoBusca = "astar",
        criterio_prioridade: CriterioPrioridadeSaude = "mais_proximos",
        calculador_rota: CalculadorRota | None = None,
        infectados_est_inicial: dict[str, float] | None = None,
    ) -> None:
        super().__init__(cidade, params, algoritmo_busca)
        self._criterio_prioridade: CriterioPrioridadeSaude = "mais_proximos"
        self.definir_criterio_prioridade(criterio_prioridade)
        self._calculador_rota: CalculadorRota | None = calculador_rota

        self._pop_por_bairro: dict[str, float] = {}
        self._regiao_por_bairro: dict[str, str] = {}
        agrupado: dict[str, list[str]] = {r: [] for r in self.cidade.regioes}

        for idx, bairro_id in enumerate(self.cidade.ids):
            idx_reg = int(self.cidade.regiao[idx])
            if idx_reg < 0:
                continue
            regiao = self.cidade.regioes[idx_reg]
            self._pop_por_bairro[bairro_id] = float(self.cidade.pop[idx])
            self._regiao_por_bairro[bairro_id] = regiao
            agrupado[regiao].append(bairro_id)

        self._bairros_por_regiao: dict[str, tuple[str, ...]] = {
            r: tuple(bs) for r, bs in agrupado.items()
        }
        self._bairros: tuple[str, ...] = tuple(self._pop_por_bairro.keys())

        t_imune = max(0, int(round(self._param("duracao_imunidade"))))
        self._t_imune: int = t_imune

        self._infectados_est: dict[str, float] = {
            b: max(
                0.0,
                min(
                    self._pop_por_bairro[b],
                    float((infectados_est_inicial or {}).get(b, 0.0)),
                ),
            )
            for b in self._bairros
        }
        self._imunes_est: dict[str, deque[float]] = {
            b: deque([0.0] * t_imune, maxlen=t_imune) for b in self._bairros
        }
        self._novos_est: dict[str, float] = {b: 0.0 for b in self._bairros}
        self._p_notif: dict[str, float] = {b: 1.0 for b in self._bairros}
        self._suscetiveis_est: dict[str, float] = {
            b: max(0.0, self._pop_por_bairro[b] - self._infectados_est[b])
            for b in self._bairros
        }

        self._doses_pendentes: dict[str, float] = {}
        self._ultimo_turno_estimado: int | None = None
        self._snapshot_pre_turno: _SnapshotPreTurno | None = None
        self._ultima_estimativa: EstimativaSaude | None = None

        self._cache_dist_rota: dict[
            tuple[AlgoritmoBusca, str, frozenset[str]], float
        ] = {}
        self._cache_dist_par: dict[tuple[str, str], float] = {}

    # ------------------------------------------------------------------
    # Configuração de interface e leitura de parâmetros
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

    def _param(self, nome: str) -> float:
        if isinstance(self.params, dict):
            return float(self.params[nome])
        return float(getattr(self.params, nome))

    @property
    def estimativa_atual(self) -> EstimativaSaude | None:
        return self._ultima_estimativa

    @property
    def novos_est(self) -> dict[str, float]:
        return dict(self._novos_est)

    @property
    def infectados_est(self) -> dict[str, float]:
        return dict(self._infectados_est)

    @property
    def suscetiveis_est(self) -> dict[str, float]:
        return dict(self._suscetiveis_est)

    @property
    def imunes_est_total(self) -> dict[str, float]:
        return {b: float(sum(self._imunes_est[b])) for b in self._bairros}

    @property
    def p_notif_atual(self) -> dict[str, float]:
        return dict(self._p_notif)

    def registrar_doses_aplicadas(self, doses: dict[str, float]) -> None:
        """
        Registra as doses aplicadas no Passo 5 para serem abatidas de Î_i
        e inseridas na fila `imunes[i]` na observação do turno seguinte.
        """
        self._doses_pendentes = {
            b: max(0.0, float(qtd))
            for b, qtd in doses.items()
            if b in self._pop_por_bairro and qtd > 0.0
        }

    # ------------------------------------------------------------------
    # Roteamento e distâncias
    # ------------------------------------------------------------------

    def _usar_rotas_nativas(self) -> bool:
        return self._calculador_rota is None and hasattr(self.cidade, "grafo")

    def _calcular_rota_nn(
        self, origem: str, destinos: list[str], algoritmo: AlgoritmoBusca
    ) -> Any:
        if self._calculador_rota is not None:
            return self._calculador_rota(self.cidade, origem, destinos, algoritmo)
        return rota_vizinho_mais_proximo(
            self.cidade.grafo,
            origem,
            destinos,
            custo_km=self._param("custo_km"),
            algoritmo=algoritmo,
        )

    def _distancia_menor_caminho_par(self, origem: str, destino: str) -> float:
        if origem == destino:
            return 0.0
        chave = (origem, destino)
        if chave not in self._cache_dist_par:
            rota = self._calcular_rota_nn(origem, [destino], "astar")
            self._cache_dist_par[chave] = _extrair_distancia_rota(rota)
        return self._cache_dist_par[chave]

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

    def _calcular_t_min_regiao(
        self, origem: str, ativos: list[str]
    ) -> float:
        if not ativos:
            return 0.0
        custo_km = self._param("custo_km")
        if self._usar_rotas_nativas():
            res = calcular_t_min(
                self.cidade.grafo,
                origem,
                ativos,
                custo_km=custo_km,
                algoritmo=self.algoritmo_busca,
            )
            return res.custo
        dist_min = min(
            self._distancia_rota_cached(origem, {b}) for b in ativos
        )
        return custo_km * dist_min

    def _executar_rota_orcamento(
        self,
        origem: str,
        alvos_ordenados: list[str],
        orcamento_transporte: float,
    ) -> ResultadoRota:
        custo_km = self._param("custo_km")
        if self._usar_rotas_nativas():
            return rota_limitada_por_orcamento(
                self.cidade.grafo,
                origem=origem,
                alvos_ordenados=alvos_ordenados,
                orcamento_transporte=orcamento_transporte,
                custo_km=custo_km,
                algoritmo=self.algoritmo_busca,
            )

        # Fallback compatível com dublês de teste que injetam `calculador_rota`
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
    # Notificação p^notif_i e atualização de estimativas (Passos 1 e 2)
    # ------------------------------------------------------------------

    def _postos_ativos(self, regioes_com_posto: frozenset[str]) -> tuple[str, ...]:
        postos = [ID_PREFEITURA]
        for regiao in sorted(regioes_com_posto):
            if regiao in self._bairros_por_regiao:
                postos.append(
                    self.origem_para_regiao(regiao, tem_instalacao=True)
                )
        return tuple(postos)

    def _calcular_p_notif(
        self, observacao: ObservacaoSaude
    ) -> dict[str, float]:
        if observacao.p_notif is not None:
            return {
                b: float(observacao.p_notif[b]) for b in self._bairros
            }

        p_min = self._param("p_notif_min")
        p_max = self._param("p_notif_max")
        escala_l = self._param("escala_dist")
        if escala_l <= _TOL:
            raise ValueError(f"escala_dist (L) deve ser > 0, recebido {escala_l}")

        postos = self._postos_ativos(observacao.regioes_com_posto)
        p_notif: dict[str, float] = {}

        for b in self._bairros:
            regiao = self._regiao_por_bairro[b]
            if regiao in observacao.regioes_com_posto:
                p_notif[b] = p_max
                continue

            if observacao.dist_posto is not None and b in observacao.dist_posto:
                d_i = max(0.0, float(observacao.dist_posto[b]))
            else:
                d_i = min(
                    self._distancia_menor_caminho_par(posto, b)
                    for posto in postos
                )

            p_notif[b] = p_min + (p_max - p_min) * math.exp(-d_i / escala_l)

        return p_notif

    def _atualizar_estado(self, observacao: ObservacaoSaude) -> None:
        self._atualizar_estimativas(observacao)

    def _atualizar_estimativas(
        self, observacao: ObservacaoSaude
    ) -> EstimativaSaude:
        if (
            self._ultimo_turno_estimado == observacao.turno
            and self._snapshot_pre_turno is not None
        ):
            self._infectados_est = dict(self._snapshot_pre_turno.infectados_est)
            self._imunes_est = {
                b: deque(fila, maxlen=self._t_imune)
                for b, fila in self._snapshot_pre_turno.imunes_est.items()
            }
            doses_prev = (
                observacao.doses_aplicadas_anterior
                if observacao.doses_aplicadas_anterior is not None
                else self._snapshot_pre_turno.doses_consumidas
            )
        else:
            doses_prev = (
                observacao.doses_aplicadas_anterior
                if observacao.doses_aplicadas_anterior is not None
                else self._doses_pendentes
            )
            self._snapshot_pre_turno = _SnapshotPreTurno(
                infectados_est=dict(self._infectados_est),
                imunes_est={
                    b: deque(fila, maxlen=self._t_imune)
                    for b, fila in self._imunes_est.items()
                },
                doses_consumidas=dict(doses_prev),
            )
            self._doses_pendentes = {}
            self._ultimo_turno_estimado = observacao.turno

        p_notif = self._calcular_p_notif(observacao)

        novos_est: dict[str, float] = {}
        infectados_est_novo: dict[str, float] = {}
        suscetiveis_est_novo: dict[str, float] = {}
        imunes_total_novo: dict[str, float] = {}

        for b in self._bairros:
            p_i = p_notif[b]
            if p_i <= _TOL:
                raise ValueError(
                    f"p_notif[{b!r}] deve ser > 0 para estimar novos casos, recebido {p_i}"
                )

            notif_i = max(0.0, float(observacao.notificados.get(b, 0.0)))
            doses_i = max(0.0, float(doses_prev.get(b, 0.0)))
            pop_i = self._pop_por_bairro[b]

            novos_i = notif_i / p_i
            novos_est[b] = novos_i

            i_est = self._infectados_est[b] + novos_i - doses_i
            i_est = max(0.0, min(pop_i, i_est))
            infectados_est_novo[b] = i_est

            if self._t_imune > 0:
                self._imunes_est[b].append(doses_i)
                imunes_i = float(sum(self._imunes_est[b]))
            else:
                imunes_i = 0.0
            imunes_total_novo[b] = imunes_i

            s_est = max(0.0, pop_i - i_est - imunes_i)
            suscetiveis_est_novo[b] = s_est

        self._p_notif = p_notif
        self._novos_est = novos_est
        self._infectados_est = infectados_est_novo
        self._suscetiveis_est = suscetiveis_est_novo

        infectados_est_reg = {
            r: sum(self._infectados_est[b] for b in self._bairros_por_regiao[r])
            for r in self.cidade.regioes
        }

        self._ultima_estimativa = EstimativaSaude(
            turno=observacao.turno,
            p_notif=dict(self._p_notif),
            novos_est=dict(self._novos_est),
            infectados_est=dict(self._infectados_est),
            suscetiveis_est=dict(self._suscetiveis_est),
            imunes_est=dict(imunes_total_novo),
            infectados_est_reg=infectados_est_reg,
        )
        return self._ultima_estimativa

    # ------------------------------------------------------------------
    # Passo 3: Proposta regional (M_r, T_r, P_r = M_r + T_r)
    # ------------------------------------------------------------------

    def _propor(self, observacao: ObservacaoSaude) -> PropostaSaude:
        if self._ultima_estimativa is None or (
            self._ultima_estimativa.turno != observacao.turno
        ):
            self._atualizar_estimativas(observacao)

        preco_med = self._param("preco_med")
        custo_km = self._param("custo_km")

        por_regiao: dict[str, PropostaSaudeRegiao] = {}

        for regiao in self.cidade.regioes:
            bairros_r = self._bairros_por_regiao[regiao]
            ativos = [b for b in bairros_r if self._infectados_est[b] > _TOL]
            i_est_r = sum(self._infectados_est[b] for b in ativos)

            if not ativos:
                por_regiao[regiao] = PropostaSaudeRegiao(
                    regiao=regiao,
                    infectados_est_reg=0.0,
                    med_previsto=0.0,
                    transp_previsto=0.0,
                    dist_rota=0.0,
                    dist_rota_posto=0.0,
                    transp_min=0.0,
                    bairros_alvo=(),
                )
                continue

            tem_posto = regiao in observacao.regioes_com_posto
            origem_atual = self.origem_para_regiao(regiao, tem_posto)
            origem_posto = self.origem_para_regiao(regiao, tem_instalacao=True)

            ativos_set = set(ativos)
            d_atual = self._distancia_rota_cached(origem_atual, ativos_set)
            d_posto = (
                d_atual
                if origem_posto == origem_atual
                else self._distancia_rota_cached(origem_posto, ativos_set)
            )
            t_min = self._calcular_t_min_regiao(origem_atual, ativos)

            por_regiao[regiao] = PropostaSaudeRegiao(
                regiao=regiao,
                infectados_est_reg=i_est_r,
                med_previsto=i_est_r * preco_med,
                transp_previsto=custo_km * d_atual,
                dist_rota=d_atual,
                dist_rota_posto=d_posto,
                transp_min=t_min,
                bairros_alvo=tuple(ativos),
            )

        return PropostaSaude(
            turno=observacao.turno,
            por_regiao=por_regiao,
            infectados_est=dict(self._infectados_est),
            novos_est=dict(self._novos_est),
            suscetiveis_est=dict(self._suscetiveis_est),
            imunes_est=self.imunes_est_total,
            p_notif=dict(self._p_notif),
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
                    -self._infectados_est[b],
                    b,
                ),
            )
        return sorted(
            ativos,
            key=lambda b: (
                -self._infectados_est[b],
                self._distancia_rota_cached(origem, {b}),
                b,
            ),
        )

    def _distribuir_doses_rota(
        self, bairros_rota: list[str], med_exec: float
    ) -> tuple[dict[str, float], float]:
        """
        Passo 6: doses = M' / preco_med, distribuídas entre os bairros da rota,
        proporcional a Î_i e no máximo Î_i em cada bairro.
        """
        if not bairros_rota or med_exec <= _TOL:
            return {}, 0.0

        preco_med = self._param("preco_med")
        soma_i_rota = sum(self._infectados_est[b] for b in bairros_rota)
        if soma_i_rota <= _TOL:
            return {}, 0.0

        if preco_med <= _TOL:
            doses = {
                b: self._infectados_est[b]
                for b in bairros_rota
                if self._infectados_est[b] > _TOL
            }
            return doses, 0.0

        doses_disponiveis = med_exec / preco_med
        doses: dict[str, float] = {}
        gasto_med = 0.0

        for b in bairros_rota:
            i_est_b = self._infectados_est[b]
            if i_est_b <= _TOL:
                continue
            proporcional = doses_disponiveis * (i_est_b / soma_i_rota)
            alocada = min(i_est_b, proporcional)
            if alocada > _TOL:
                doses[b] = alocada
                gasto_med += alocada * preco_med

        gasto_med = min(med_exec, gasto_med)
        return doses, gasto_med

    def _executar_regiao(
        self,
        regiao: str,
        verba_regiao: float,
        prop_reg: PropostaSaudeRegiao,
        observacao: ObservacaoSaude,
    ) -> ExecucaoSaudeRegiao:
        pedido_r = prop_reg.pedido
        ativos = list(prop_reg.bairros_alvo)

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
                doses={},
            )

        # 1. rho = v_r / P_r
        razao = verba_regiao / pedido_r

        # 2. M' = rho * M_r, T' = rho * T_r
        med_exec = razao * prop_reg.med_previsto
        transp_exec = razao * prop_reg.transp_previsto

        # 3. T_min = custo da rota até o bairro mais próximo da região
        tem_posto = regiao in observacao.regioes_com_posto
        origem = self.origem_para_regiao(regiao, tem_posto)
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
                    doses={},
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
                doses={},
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
        for regiao in alocacao.verba_saude:
            if regiao not in self._bairros_por_regiao:
                raise ValueError(
                    f"Região desconhecida em verba_saude: {regiao!r}"
                )

        if self.ultima_proposta is None or (
            self.ultima_proposta.turno != observacao.turno
        ):
            proposta = self._propor(observacao)
            self.ultima_proposta = proposta
        else:
            proposta = self.ultima_proposta

        por_regiao: dict[str, ExecucaoSaudeRegiao] = {}
        rotas: list[Any] = []
        doses_totais: dict[str, float] = {}
        gasto_med_total = 0.0
        gasto_transp_total = 0.0

        for regiao in self.cidade.regioes:
            v_r = float(alocacao.verba_saude.get(regiao, 0.0))
            exec_reg = self._executar_regiao(
                regiao=regiao,
                verba_regiao=v_r,
                prop_reg=proposta.por_regiao[regiao],
                observacao=observacao,
            )
            por_regiao[regiao] = exec_reg
            gasto_med_total += exec_reg.gasto_med
            gasto_transp_total += exec_reg.gasto_transporte

            if exec_reg.rota is not None and exec_reg.rota.alvos_visitados:
                rotas.append(exec_reg.rota)

            for bairro, qtd_doses in exec_reg.doses.items():
                if qtd_doses > _TOL:
                    doses_totais[bairro] = (
                        doses_totais.get(bairro, 0.0) + qtd_doses
                    )

        # Registra as doses aplicadas para atualização de Î_i no próximo turno
        self.registrar_doses_aplicadas(doses_totais)

        return ResultadoExecucaoSaude(
            turno=observacao.turno,
            verba_recebida=alocacao.verba_total,
            gasto_insumo=gasto_med_total,
            gasto_transporte=gasto_transp_total,
            rotas=rotas,
            doses=doses_totais,
            por_regiao=por_regiao,
        )

    # ------------------------------------------------------------------
    # Ciclo de vida e clonagem para o Planejador
    # ------------------------------------------------------------------

    def _resetar_estado_interno(self) -> None:
        for b in self._bairros:
            self._infectados_est[b] = 0.0
            self._imunes_est[b] = deque([0.0] * self._t_imune, maxlen=self._t_imune)
            self._novos_est[b] = 0.0
            self._p_notif[b] = 1.0
            self._suscetiveis_est[b] = self._pop_por_bairro[b]
        self._doses_pendentes.clear()
        self._ultimo_turno_estimado = None
        self._snapshot_pre_turno = None
        self._ultima_estimativa = None

    def _clonar_estado_interno(self, origem: SecretarioSaude) -> None:
        self._cache_dist_rota = origem._cache_dist_rota
        self._cache_dist_par = origem._cache_dist_par

        self._criterio_prioridade = origem._criterio_prioridade
        self._t_imune = origem._t_imune
        self._infectados_est = dict(origem._infectados_est)
        self._imunes_est = {
            b: deque(fila, maxlen=origem._t_imune)
            for b, fila in origem._imunes_est.items()
        }
        self._novos_est = dict(origem._novos_est)
        self._p_notif = dict(origem._p_notif)
        self._suscetiveis_est = dict(origem._suscetiveis_est)
        self._doses_pendentes = dict(origem._doses_pendentes)
        self._ultimo_turno_estimado = origem._ultimo_turno_estimado
        self._ultima_estimativa = origem._ultima_estimativa
        if origem._snapshot_pre_turno is not None:
            self._snapshot_pre_turno = _SnapshotPreTurno(
                infectados_est=dict(origem._snapshot_pre_turno.infectados_est),
                imunes_est={
                    b: deque(fila, maxlen=origem._t_imune)
                    for b, fila in origem._snapshot_pre_turno.imunes_est.items()
                },
                doses_consumidas=dict(
                    origem._snapshot_pre_turno.doses_consumidas
                ),
            )
        else:
            self._snapshot_pre_turno = None