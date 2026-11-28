from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.environment.cidade import Cidade, ID_PREFEITURA

from .propostas import (
    AlgoritmoBusca,
    AlocacaoAlimentacao,
    ObservacaoAlimentacao,
    PropostaAlimentacao,
    ResultadoExecucaoAlimentacao,
)
from .secretario_base import SecretarioBase

CalculadorRota = Callable[[Cidade, str, list[str], AlgoritmoBusca], Any]

_EPS_ENTREGA = 1e-6
_TOL = 1e-9


def _importar_calculador_rota_padrao() -> CalculadorRota:
    """
    Importa `rota_vizinho_mais_proximo` do módulo de busca do projeto.
    Ajuste apenas o caminho/assinatura abaixo caso o módulo `src/search`
    use nomes diferentes.
    """
    from src.search.rotas import rota_vizinho_mais_proximo

    def _wrapper(
        cidade: Cidade,
        origem: str,
        destinos: list[str],
        algoritmo: AlgoritmoBusca,
    ) -> Any:
        return rota_vizinho_mais_proximo(
            cidade, origem, destinos, algoritmo=algoritmo
        )

    return _wrapper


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
class _PlanoInterno:
    """Estado mutável auxiliar durante a montagem do plano de entregas."""

    selecionados: set[str]
    cestas: dict[str, float]
    fome_plano: dict[str, float]


class SecretarioAlimentacao(
    SecretarioBase[
        ObservacaoAlimentacao,
        PropostaAlimentacao,
        AlocacaoAlimentacao,
        ResultadoExecucaoAlimentacao,
    ]
):
    """
    Secretário da Alimentação:
      - seleciona bairros com segurança acabando (seg_i <= 1) ou fome alta;
      - calcula cestas de renovação (q * N_i) + redução de fome;
      - monta rotas por origem (prefeitura ou depósito regional);
      - propõe o custo mínimo para manter F <= F_max;
      - executa respeitando reservas regionais e aproveitando verba extra.
    """

    def __init__(
        self,
        cidade: Cidade,
        params: Any,
        algoritmo_busca: AlgoritmoBusca = "astar",
        calculador_rota: CalculadorRota | None = None,
    ) -> None:
        super().__init__(cidade, params, algoritmo_busca)
        self._calculador_rota: CalculadorRota | None = calculador_rota

        # Índices rápidos sobre a cidade estática
        self._pop_por_bairro: dict[str, float] = {}
        self._regiao_por_bairro: dict[str, str] = {}
        self._bairros_por_regiao: dict[str, tuple[str, ...]] = {
            r: () for r in self.cidade.regioes
        }
        agrupado: dict[str, list[str]] = {r: [] for r in self.cidade.regioes}
        for idx, bairro_id in enumerate(self.cidade.ids):
            idx_reg = int(self.cidade.regiao[idx])
            if idx_reg < 0:
                continue  # ignora a prefeitura
            regiao = self.cidade.regioes[idx_reg]
            self._pop_por_bairro[bairro_id] = float(self.cidade.pop[idx])
            self._regiao_por_bairro[bairro_id] = regiao
            agrupado[regiao].append(bairro_id)

        self._bairros_por_regiao = {r: tuple(bs) for r, bs in agrupado.items()}
        self._bairros: tuple[str, ...] = tuple(self._pop_por_bairro.keys())
        self._pop_total: float = sum(self._pop_por_bairro.values())

        # Caches sobre o grafo estático (reaproveitados entre turnos e clones)
        self._cache_dist_rota: dict[
            tuple[AlgoritmoBusca, str, frozenset[str]], float
        ] = {}
        self._cache_ciclos: dict[
            AlgoritmoBusca, tuple[dict[str, float], dict[str, float]]
        ] = {}

    # ------------------------------------------------------------------
    # Leitura de parâmetros (compatível com dataclass ou dict)
    # ------------------------------------------------------------------

    def _param(self, nome: str) -> float:
        if isinstance(self.params, dict):
            return float(self.params[nome])
        return float(getattr(self.params, nome))

    def _obter_calculador_rota(self) -> CalculadorRota:
        if self._calculador_rota is None:
            self._calculador_rota = _importar_calculador_rota_padrao()
        return self._calculador_rota

    # ------------------------------------------------------------------
    # Dinâmica determinística da fome (Passo 6 e Passo 7)
    # ------------------------------------------------------------------

    def _fome_sem_entrega(self, fome_atual: float, seg_atual: int) -> float:
        """Prevê f_i ao final do turno caso o bairro não receba cestas."""
        if seg_atual > 1:
            return fome_atual
        s = self._param("fome_retorno")
        r = self._param("cresc_fome")
        base = s if fome_atual <= _TOL else fome_atual
        return min(1.0, base + r * base * (1.0 - base))

    def _cestas_renovacao(self, bairro: str) -> float:
        """Mínimo de cestas para renovar a segurança alimentar do bairro."""
        q = self._param("cestas_por_hab")
        cestas_q = q * self._pop_por_bairro[bairro]
        return cestas_q if cestas_q > 0.0 else _EPS_ENTREGA

    def _fome_media_ponderada(self, fome_por_bairro: dict[str, float]) -> float:
        if self._pop_total <= 0.0:
            return 0.0
        soma = sum(
            self._pop_por_bairro[b] * fome_por_bairro[b] for b in self._bairros
        )
        return soma / self._pop_total

    # ------------------------------------------------------------------
    # Rotas e custos de transporte
    # ------------------------------------------------------------------

    def _origem_bairro(
        self, bairro: str, regioes_com_deposito: frozenset[str]
    ) -> str:
        regiao = self._regiao_por_bairro[bairro]
        return self.origem_para_regiao(regiao, regiao in regioes_com_deposito)

    def _distancia_rota_cached(self, origem: str, destinos: set[str]) -> float:
        if not destinos:
            return 0.0
        # Se o único destino é a própria origem (ex.: depósito na mediana), distância = 0
        destinos_efetivos = destinos - {origem}
        if not destinos_efetivos:
            return 0.0

        chave = (self.algoritmo_busca, origem, frozenset(destinos_efetivos))
        if chave not in self._cache_dist_rota:
            calc = self._obter_calculador_rota()
            rota = calc(
                self.cidade,
                origem,
                sorted(destinos_efetivos),
                self.algoritmo_busca,
            )
            self._cache_dist_rota[chave] = _extrair_distancia_rota(rota)
        return self._cache_dist_rota[chave]

    def _agrupar_por_origem(
        self,
        selecionados: set[str],
        regioes_com_deposito: frozenset[str],
    ) -> dict[str, set[str]]:
        grupos: dict[str, set[str]] = {}
        for bairro in selecionados:
            origem = self._origem_bairro(bairro, regioes_com_deposito)
            grupos.setdefault(origem, set()).add(bairro)
        return grupos

    def _distancia_total_plano(
        self,
        selecionados: set[str],
        regioes_com_deposito: frozenset[str],
    ) -> float:
        grupos = self._agrupar_por_origem(selecionados, regioes_com_deposito)
        return sum(
            self._distancia_rota_cached(origem, destinos)
            for origem, destinos in grupos.items()
        )

    def _custo_transporte_plano(
        self,
        selecionados: set[str],
        regioes_com_deposito: frozenset[str],
    ) -> float:
        return self._param("custo_km") * self._distancia_total_plano(
            selecionados, regioes_com_deposito
        )

    def _custo_cestas_plano(self, cestas: dict[str, float]) -> float:
        return self._param("preco_cesta") * sum(cestas.values())

    def _custo_total_plano(
        self,
        plano: _PlanoInterno,
        regioes_com_deposito: frozenset[str],
    ) -> float:
        return self._custo_cestas_plano(plano.cestas) + self._custo_transporte_plano(
            plano.selecionados, regioes_com_deposito
        )

    def _delta_transporte(
        self,
        bairro: str,
        selecionados: set[str],
        regioes_com_deposito: frozenset[str],
    ) -> float:
        """Custo adicional de transporte ao incluir `bairro` na rota de sua origem."""
        if bairro in selecionados:
            return 0.0
        origem = self._origem_bairro(bairro, regioes_com_deposito)
        mesmo_grupo = {
            b
            for b in selecionados
            if self._origem_bairro(b, regioes_com_deposito) == origem
        }
        dist_antes = self._distancia_rota_cached(origem, mesmo_grupo)
        dist_depois = self._distancia_rota_cached(origem, mesmo_grupo | {bairro})
        return max(0.0, (dist_depois - dist_antes) * self._param("custo_km"))

    def _construir_rotas_finais(
        self,
        selecionados: set[str],
        regioes_com_deposito: frozenset[str],
    ) -> tuple[list[Any], float]:
        """
        Gera os objetos finais de rota (sem cache) para registro de métricas
        da busca e renderização na interface.
        """
        grupos = self._agrupar_por_origem(selecionados, regioes_com_deposito)
        calc = self._obter_calculador_rota()
        rotas: list[Any] = []
        dist_total = 0.0

        for origem in sorted(grupos.keys()):
            destinos_efetivos = sorted(grupos[origem] - {origem})
            if not destinos_efetivos:
                continue
            rota = calc(self.cidade, origem, destinos_efetivos, self.algoritmo_busca)
            rotas.append(rota)
            dist_total += _extrair_distancia_rota(rota)

        return rotas, dist_total

    def _calcular_custos_ciclo(self) -> tuple[dict[str, float], dict[str, float]]:
        """
        Calcula custo_ciclo[r] (saindo da prefeitura) e custo_ciclo_dep[r]
        (saindo do depósito na mediana) para a regra de payback do Guloso.
        """
        alg = self.algoritmo_busca
        if alg in self._cache_ciclos:
            c_pref, c_dep = self._cache_ciclos[alg]
            return dict(c_pref), dict(c_dep)

        preco_cesta = self._param("preco_cesta")
        custo_km = self._param("custo_km")
        custo_ciclo: dict[str, float] = {}
        custo_ciclo_dep: dict[str, float] = {}

        for regiao in self.cidade.regioes:
            bairros_r = set(self._bairros_por_regiao[regiao])
            cestas_r = sum(self._cestas_renovacao(b) for b in bairros_r)
            custo_cestas_r = cestas_r * preco_cesta

            dist_pref = self._distancia_rota_cached(ID_PREFEITURA, bairros_r)
            origem_dep = self.origem_para_regiao(regiao, tem_instalacao=True)
            dist_dep = self._distancia_rota_cached(origem_dep, bairros_r)

            custo_ciclo[regiao] = custo_cestas_r + custo_km * dist_pref
            custo_ciclo_dep[regiao] = custo_cestas_r + custo_km * dist_dep

        self._cache_ciclos[alg] = (custo_ciclo, custo_ciclo_dep)
        return dict(custo_ciclo), dict(custo_ciclo_dep)

    # ------------------------------------------------------------------
    # Motor de planejamento guloso (reutilizado em propor() e executar())
    # ------------------------------------------------------------------

    def _inicializar_plano(
        self, observacao: ObservacaoAlimentacao
    ) -> tuple[_PlanoInterno, dict[str, float]]:
        fome_sem = {
            b: self._fome_sem_entrega(observacao.fome[b], observacao.seguranca[b])
            for b in self._bairros
        }
        plano = _PlanoInterno(
            selecionados=set(),
            cestas={},
            fome_plano=dict(fome_sem),
        )
        return plano, fome_sem

    def _aplicar_passos_gulosos(
        self,
        plano: _PlanoInterno,
        observacao: ObservacaoAlimentacao,
        fome_sem: dict[str, float],
        *,
        candidatos: set[str],
        alvo_reducao_ponderada: float | None,
        teto_custo_total: float | None,
    ) -> None:
        """
        Expande `plano` iterativamente escolhendo a ação de menor custo por
        unidade de fome ponderada reduzida:
          - Opção A: enviar cestas extras a um bairro já selecionado;
          - Opção B: incluir um novo bairro de `candidatos` (renovação e/ou redução).

        Paradas:
          - `alvo_reducao_ponderada` atingido (usado em `_propor` e na fase
            mínima de `_executar`), ou
          - `teto_custo_total` atingido (usado em reservas regionais e verba extra).
        """
        preco_cesta = self._param("preco_cesta")
        k = self._param("eficacia_cesta")
        regioes_dep = observacao.regioes_com_deposito
        reducao_acumulada = 0.0

        while True:
            if alvo_reducao_ponderada is not None:
                deficit_restante = alvo_reducao_ponderada - reducao_acumulada
                if deficit_restante <= _TOL:
                    break
            else:
                deficit_restante = float("inf")

            custo_atual = self._custo_total_plano(plano, regioes_dep)
            orcamento_restante = (
                float("inf")
                if teto_custo_total is None
                else max(0.0, teto_custo_total - custo_atual)
            )
            if orcamento_restante <= _TOL:
                break

            melhor_razao = float("inf")
            melhor_acao: tuple[str, str, float, float] | None = None
            # formato: (tipo, bairro, cestas_adicionais, reducao_ponderada)

            # ---- Opção A: cestas extras em bairros já selecionados (Δtransp = 0) ----
            if k > _TOL:
                for b in sorted(plano.selecionados & candidatos):
                    f_b = plano.fome_plano[b]
                    if f_b <= _TOL:
                        continue
                    ganho_max = self._pop_por_bairro[b] * f_b
                    ganho_alvo = min(ganho_max, deficit_restante)
                    cestas_nec = ganho_alvo / k
                    custo_nec = cestas_nec * preco_cesta

                    if custo_nec > orcamento_restante + _TOL:
                        if preco_cesta <= _TOL:
                            continue
                        cestas_nec = orcamento_restante / preco_cesta
                        ganho_alvo = cestas_nec * k
                        custo_nec = orcamento_restante

                    if ganho_alvo <= _TOL:
                        continue

                    razao = custo_nec / ganho_alvo
                    if razao < melhor_razao - _TOL:
                        melhor_razao = razao
                        melhor_acao = ("extra", b, cestas_nec, ganho_alvo)

            # ---- Opção B: incluir um novo bairro ainda não selecionado ----
            for b in sorted(candidatos - plano.selecionados):
                pop_b = self._pop_por_bairro[b]
                f_atual = observacao.fome[b]
                f_sem_b = fome_sem[b]
                ganho_renov = pop_b * max(0.0, f_sem_b - f_atual)
                ganho_red_max = pop_b * f_atual if k > _TOL else 0.0

                if ganho_renov <= _TOL and ganho_red_max <= _TOL:
                    continue

                delta_t = self._delta_transporte(b, plano.selecionados, regioes_dep)
                cestas_renov = self._cestas_renovacao(b)
                custo_renov = delta_t + cestas_renov * preco_cesta

                if custo_renov > orcamento_restante + _TOL:
                    continue

                # Sub-opção B1: apenas renovar a segurança (quando seg_i <= 1)
                if ganho_renov > _TOL:
                    ganho_util = min(ganho_renov, deficit_restante)
                    razao_b1 = custo_renov / ganho_util
                    if razao_b1 < melhor_razao - _TOL:
                        melhor_razao = razao_b1
                        melhor_acao = ("novo", b, cestas_renov, ganho_renov)

                # Sub-opção B2: renovar + reduzir fome no mesmo turno
                if ganho_red_max > _TOL and k > _TOL:
                    folga_orcamento = max(0.0, orcamento_restante - custo_renov)
                    ganho_extra_desejado = (
                        ganho_red_max
                        if deficit_restante == float("inf")
                        else max(0.0, min(ganho_red_max, deficit_restante - ganho_renov))
                    )
                    cestas_extra = ganho_extra_desejado / k
                    custo_extra = cestas_extra * preco_cesta

                    if custo_extra > folga_orcamento + _TOL:
                        cestas_extra = (
                            folga_orcamento / preco_cesta if preco_cesta > _TOL else 0.0
                        )
                        ganho_extra_desejado = cestas_extra * k
                        custo_extra = folga_orcamento

                    if ganho_extra_desejado > _TOL:
                        ganho_total = ganho_renov + ganho_extra_desejado
                        ganho_util = min(ganho_total, deficit_restante)
                        custo_total_b2 = custo_renov + custo_extra
                        razao_b2 = custo_total_b2 / ganho_util
                        if razao_b2 < melhor_razao - _TOL:
                            melhor_razao = razao_b2
                            melhor_acao = (
                                "novo",
                                b,
                                cestas_renov + cestas_extra,
                                ganho_total,
                            )

            if melhor_acao is None:
                break

            tipo, b, cestas_add, ganho_real = melhor_acao
            pop_b = self._pop_por_bairro[b]

            if tipo == "extra":
                plano.cestas[b] = plano.cestas.get(b, 0.0) + cestas_add
                plano.fome_plano[b] = max(
                    0.0, plano.fome_plano[b] - k * cestas_add / pop_b
                )
            else:
                plano.selecionados.add(b)
                plano.cestas[b] = cestas_add
                excedente = max(
                    0.0, cestas_add - self._param("cestas_por_hab") * pop_b
                )
                plano.fome_plano[b] = max(
                    0.0, observacao.fome[b] - k * excedente / pop_b
                )

            reducao_acumulada += ganho_real

    def _custo_por_regiao(
        self,
        plano: _PlanoInterno,
        regioes_com_deposito: frozenset[str],
    ) -> dict[str, float]:
        """Reparte custo de cestas e transporte por região para diagnóstico/prefeito."""
        preco_cesta = self._param("preco_cesta")
        custo_km = self._param("custo_km")
        custos = {r: 0.0 for r in self.cidade.regioes}

        for b, qtd in plano.cestas.items():
            custos[self._regiao_por_bairro[b]] += qtd * preco_cesta

        grupos = self._agrupar_por_origem(plano.selecionados, regioes_com_deposito)
        for origem, destinos in grupos.items():
            custo_transp_grupo = custo_km * self._distancia_rota_cached(
                origem, destinos
            )
            if not destinos or custo_transp_grupo <= 0.0:
                continue
            por_reg: dict[str, int] = {}
            for b in destinos:
                r = self._regiao_por_bairro[b]
                por_reg[r] = por_reg.get(r, 0) + 1
            total_destinos = len(destinos)
            for r, qtd_b in por_reg.items():
                custos[r] += custo_transp_grupo * (qtd_b / total_destinos)

        return custos

    # ------------------------------------------------------------------
    # Passo 3: Proposta (custo mínimo para manter F <= F_max)
    # ------------------------------------------------------------------

    def _propor(self, observacao: ObservacaoAlimentacao) -> PropostaAlimentacao:
        plano, fome_sem = self._inicializar_plano(observacao)

        fome_media_atual = self._fome_media_ponderada(observacao.fome)
        w_proj = sum(self._pop_por_bairro[b] * fome_sem[b] for b in self._bairros)
        w_max = self._param("fome_max") * self._pop_total
        deficit = max(0.0, w_proj - w_max)

        if deficit > _TOL:
            self._aplicar_passos_gulosos(
                plano,
                observacao,
                fome_sem,
                candidatos=set(self._bairros),
                alvo_reducao_ponderada=deficit,
                teto_custo_total=None,
            )

        dist_rota = self._distancia_total_plano(
            plano.selecionados, observacao.regioes_com_deposito
        )
        custo_cestas = self._custo_cestas_plano(plano.cestas)
        custo_transporte = self._param("custo_km") * dist_rota
        custo_ciclo, custo_ciclo_dep = self._calcular_custos_ciclo()

        # Bairros com segurança acabando (seg_i <= 1), ordenados por impacto na fome
        criticos = sorted(
            (b for b in self._bairros if observacao.seguranca[b] <= 1),
            key=lambda b: self._pop_por_bairro[b]
            * (fome_sem[b] - observacao.fome[b]),
            reverse=True,
        )

        return PropostaAlimentacao(
            turno=observacao.turno,
            custo_cestas=custo_cestas,
            custo_transporte=custo_transporte,
            dist_rota=dist_rota,
            cestas_previstas=dict(plano.cestas),
            custo_por_regiao=self._custo_por_regiao(
                plano, observacao.regioes_com_deposito
            ),
            custo_ciclo=custo_ciclo,
            custo_ciclo_dep=custo_ciclo_dep,
            fome_media_atual=fome_media_atual,
            fome_media_projetada=self._fome_media_ponderada(plano.fome_plano),
            bairros_criticos=tuple(criticos),
        )

    # ------------------------------------------------------------------
    # Passo 5: Execução (reservas regionais + mínimo + verba extra)
    # ------------------------------------------------------------------

    def _executar(
        self,
        alocacao: AlocacaoAlimentacao,
        observacao: ObservacaoAlimentacao,
    ) -> ResultadoExecucaoAlimentacao:
        if alocacao.verba_total <= _TOL:
            return ResultadoExecucaoAlimentacao(
                turno=observacao.turno,
                verba_recebida=alocacao.verba_total,
                gasto_insumo=0.0,
                gasto_transporte=0.0,
                rotas=[],
                cestas={},
            )

        plano, fome_sem = self._inicializar_plano(observacao)
        regioes_dep = observacao.regioes_com_deposito

        # Fase 1: Reservas regionais (força entregas nas regiões escolhidas pelo prefeito)
        for regiao, valor_reserva in alocacao.reserva_regional.items():
            if valor_reserva <= _TOL:
                continue
            if regiao not in self._bairros_por_regiao:
                raise ValueError(f"Região desconhecida em reserva_regional: {regiao!r}")

            custo_antes = self._custo_total_plano(plano, regioes_dep)
            teto_regiao = min(alocacao.verba_total, custo_antes + valor_reserva)
            self._aplicar_passos_gulosos(
                plano,
                observacao,
                fome_sem,
                candidatos=set(self._bairros_por_regiao[regiao]),
                alvo_reducao_ponderada=None,
                teto_custo_total=teto_regiao,
            )

        # Fase 2: Verba livre — garante F <= F_max (se ainda houver déficit)
        custo_pos_reservas = self._custo_total_plano(plano, regioes_dep)
        teto_verba_livre = min(
            alocacao.verba_total, custo_pos_reservas + alocacao.verba_livre
        )

        w_atual_plano = sum(
            self._pop_por_bairro[b] * plano.fome_plano[b] for b in self._bairros
        )
        w_max = self._param("fome_max") * self._pop_total
        deficit_restante = max(0.0, w_atual_plano - w_max)

        if deficit_restante > _TOL and teto_verba_livre > custo_pos_reservas + _TOL:
            self._aplicar_passos_gulosos(
                plano,
                observacao,
                fome_sem,
                candidatos=set(self._bairros),
                alvo_reducao_ponderada=deficit_restante,
                teto_custo_total=teto_verba_livre,
            )

        # Fase 3: Verba extra restante (Oráculo / Nível 3 reduzindo fome para conter contágio)
        custo_pos_minimo = self._custo_total_plano(plano, regioes_dep)
        if teto_verba_livre > custo_pos_minimo + _TOL:
            self._aplicar_passos_gulosos(
                plano,
                observacao,
                fome_sem,
                candidatos=set(self._bairros),
                alvo_reducao_ponderada=None,
                teto_custo_total=teto_verba_livre,
            )

        rotas, dist_total = self._construir_rotas_finais(
            plano.selecionados, regioes_dep
        )
        gasto_cestas = self._custo_cestas_plano(plano.cestas)
        gasto_transporte = self._param("custo_km") * dist_total

        return ResultadoExecucaoAlimentacao(
            turno=observacao.turno,
            verba_recebida=alocacao.verba_total,
            gasto_insumo=gasto_cestas,
            gasto_transporte=gasto_transporte,
            rotas=rotas,
            cestas=dict(plano.cestas),
        )

    def _clonar_estado_interno(self, origem: SecretarioAlimentacao) -> None:
        # Caches sobre o grafo estático podem ser compartilhados com segurança
        self._cache_dist_rota = origem._cache_dist_rota
        self._cache_ciclos = origem._cache_ciclos