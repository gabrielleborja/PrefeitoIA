from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from src.algorithms.rotas import rota_vizinho_mais_proximo
from src.environment.cidade import Cidade, ID_PREFEITURA
from src.environment.fome import fome_media
from src.environment.params import Params

from .propostas import (
    AlgoritmoBusca,
    AlocacaoAlimentacao,
    ObservacaoAlimentacao,
    PropostaAlimentacao,
    ResultadoExecucaoAlimentacao,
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
class _PlanoInterno:
    """Estado mutável auxiliar durante a montagem do plano de entregas."""

    selecionados: set[int]
    cestas: np.ndarray
    fome_plano: np.ndarray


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
      - seleciona bairros com segurança acabando ou fome alta;
      - calcula cestas usando pessoas_por_cesta (cobertura total N / k renova segurança);
      - monta rotas por origem (prefeitura ou depósito regional);
      - propõe o custo mínimo para manter F <= F_max;
      - executa respeitando reservas regionais e aproveitando verba extra.
    """

    def __init__(
        self,
        cidade: Cidade,
        params: Params,
        algoritmo_busca: AlgoritmoBusca = "astar",
        calculador_rota: CalculadorRota | None = None,
    ) -> None:
        super().__init__(cidade, params, algoritmo_busca)
        self._calculador_rota: CalculadorRota | None = calculador_rota

        # Caches sobre o grafo estático (reaproveitados entre turnos e clones)
        self._cache_dist_rota: dict[
            tuple[AlgoritmoBusca, str, frozenset[str]], float
        ] = {}
        self._cache_ciclos: dict[
            AlgoritmoBusca, tuple[np.ndarray, np.ndarray]
        ] = {}

    # ------------------------------------------------------------------
    # Dinâmica determinística da fome (Passo 6 e Passo 7)
    # ------------------------------------------------------------------

    def _cestas_cheias(self) -> np.ndarray:
        """Cestas necessárias para cobertura total (N_i / k) em cada bairro."""
        return self.cidade.pop / self.params.pessoas_por_cesta

    def _fome_sem_entrega(
        self, fome: np.ndarray, seguranca: np.ndarray
    ) -> np.ndarray:
        """Prevê f_i ao final do turno para todos os bairros caso não haja entrega."""
        p = self.params
        fome_sem = np.asarray(fome, dtype=float).copy()
        sem_seg = np.asarray(seguranca, dtype=int) == 0
        if np.any(sem_seg):
            base = np.where(
                fome_sem[sem_seg] <= _TOL, p.fome_retorno, fome_sem[sem_seg]
            )
            fome_sem[sem_seg] = np.clip(
                base + p.cresc_fome * base * (1.0 - base), 0.0, 1.0
            )
        return fome_sem

    def _fome_final_bairro(
        self, fome_atual: float, seg_atual: int, cestas: float, pop: float
    ) -> float:
        """Prevê f_i ao final do turno (aplicar_entregas + passo_fome) para um bairro."""
        p = self.params
        necessarias = pop / p.pessoas_por_cesta
        cobertura = min(1.0, p.pessoas_por_cesta * cestas / pop)
        f_pos = max(0.0, fome_atual * (1.0 - cobertura))
        renovou = cestas >= necessarias - _TOL
        if seg_atual == 0 and not renovou:
            base = p.fome_retorno if f_pos <= _TOL else f_pos
            return min(1.0, max(0.0, base + p.cresc_fome * base * (1.0 - base)))
        return f_pos

    def _cestas_para_fome_alvo(
        self,
        fome_atual: float,
        seg_atual: int,
        fome_alvo: float,
        pop: float,
    ) -> float | None:
        """Calcula o total de cestas (cobertura parcial) para levar o bairro a `fome_alvo`.

        Retorna None quando a cobertura parcial não consegue atingir `fome_alvo`
        (por exemplo, quando `fome_atual == 0` ou abaixo do piso de retorno sem segurança).
        """
        if fome_atual <= _TOL:
            return None
        p = self.params
        necessarias = pop / p.pessoas_por_cesta

        if seg_atual > 0:
            if fome_alvo <= _TOL:
                return necessarias
            f_pos_desejado = fome_alvo
        else:
            r = p.cresc_fome
            if r <= _TOL:
                f_pos_desejado = fome_alvo
            else:
                disc = (1.0 + r) ** 2 - 4.0 * r * fome_alvo
                if disc < 0.0:
                    return None
                f_pos_desejado = ((1.0 + r) - math.sqrt(disc)) / (2.0 * r)
            if f_pos_desejado <= _TOL:
                return None

        if f_pos_desejado >= fome_atual:
            return 0.0

        cobertura = 1.0 - f_pos_desejado / fome_atual
        cestas_total = cobertura * necessarias
        if cestas_total >= necessarias - _TOL:
            return None
        return max(0.0, cestas_total)

    # ------------------------------------------------------------------
    # Rotas e custos de transporte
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

    def _origem_bairro(self, idx_bairro: int, deposito: np.ndarray) -> str:
        idx_reg = int(self.cidade.regiao[idx_bairro])
        return self.origem_para_regiao(idx_reg, bool(deposito[idx_reg]))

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

    def _agrupar_por_origem(
        self,
        selecionados: set[int],
        deposito: np.ndarray,
    ) -> dict[str, set[str]]:
        grupos: dict[str, set[str]] = {}
        for idx in selecionados:
            origem = self._origem_bairro(idx, deposito)
            grupos.setdefault(origem, set()).add(self.cidade.ids[idx])
        return grupos

    def _distancia_total_plano(
        self,
        selecionados: set[int],
        deposito: np.ndarray,
    ) -> float:
        grupos = self._agrupar_por_origem(selecionados, deposito)
        return sum(
            self._distancia_rota_cached(origem, destinos)
            for origem, destinos in grupos.items()
        )

    def _custo_transporte_plano(
        self,
        selecionados: set[int],
        deposito: np.ndarray,
    ) -> float:
        return self.params.custo_km * self._distancia_total_plano(
            selecionados, deposito
        )

    def _custo_cestas_plano(self, cestas: np.ndarray) -> float:
        return float(self.params.preco_cesta * cestas.sum())

    def _custo_total_plano(
        self,
        plano: _PlanoInterno,
        deposito: np.ndarray,
    ) -> float:
        return self._custo_cestas_plano(plano.cestas) + self._custo_transporte_plano(
            plano.selecionados, deposito
        )

    def _delta_transporte(
        self,
        idx_bairro: int,
        selecionados: set[int],
        deposito: np.ndarray,
    ) -> float:
        """Custo adicional de transporte ao incluir `idx_bairro` na rota de sua origem."""
        if idx_bairro in selecionados:
            return 0.0
        origem = self._origem_bairro(idx_bairro, deposito)
        mesmo_grupo = {
            self.cidade.ids[i]
            for i in selecionados
            if self._origem_bairro(i, deposito) == origem
        }
        nome = self.cidade.ids[idx_bairro]
        dist_antes = self._distancia_rota_cached(origem, mesmo_grupo)
        dist_depois = self._distancia_rota_cached(origem, mesmo_grupo | {nome})
        return max(0.0, (dist_depois - dist_antes) * self.params.custo_km)

    def _construir_rotas_finais(
        self,
        selecionados: set[int],
        deposito: np.ndarray,
    ) -> tuple[list[Any], float]:
        """Gera os objetos finais de rota para métricas da busca e renderização na UI."""
        grupos = self._agrupar_por_origem(selecionados, deposito)
        rotas: list[Any] = []
        dist_total = 0.0

        for origem in sorted(grupos.keys()):
            destinos_efetivos = sorted(grupos[origem] - {origem})
            if not destinos_efetivos:
                continue
            rota = self._calcular_rota_nn(
                origem, destinos_efetivos, self.algoritmo_busca
            )
            rotas.append(rota)
            dist_total += _extrair_distancia_rota(rota)

        return rotas, dist_total

    def _calcular_custos_ciclo(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Calcula custo_ciclo[r] (saindo da prefeitura) e custo_ciclo_dep[r]
        (saindo do depósito na mediana) para a regra de payback do Guloso.
        """
        alg = self.algoritmo_busca
        if alg in self._cache_ciclos:
            c_pref, c_dep = self._cache_ciclos[alg]
            return c_pref.copy(), c_dep.copy()

        n_regioes = len(self.cidade.regioes)
        preco_cesta = self.params.preco_cesta
        custo_km = self.params.custo_km
        necessarias = self._cestas_cheias()

        custo_ciclo = np.zeros(n_regioes, dtype=float)
        custo_ciclo_dep = np.zeros(n_regioes, dtype=float)

        for r in range(n_regioes):
            indices_r = np.flatnonzero(self.cidade.regiao == r)
            custo_cestas_r = float(necessarias[indices_r].sum() * preco_cesta)
            bairros_r = {self.cidade.ids[int(i)] for i in indices_r}

            dist_pref = self._distancia_rota_cached(ID_PREFEITURA, bairros_r)
            origem_dep = self.origem_para_regiao(r, tem_instalacao=True)
            dist_dep = self._distancia_rota_cached(origem_dep, bairros_r)

            custo_ciclo[r] = custo_cestas_r + custo_km * dist_pref
            custo_ciclo_dep[r] = custo_cestas_r + custo_km * dist_dep

        self._cache_ciclos[alg] = (custo_ciclo, custo_ciclo_dep)
        return custo_ciclo.copy(), custo_ciclo_dep.copy()

    # ------------------------------------------------------------------
    # Motor de planejamento guloso (reutilizado em propor() e executar())
    # ------------------------------------------------------------------

    def _validar_observacao(
        self, observacao: ObservacaoAlimentacao
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = self.cidade.n
        n_regioes = len(self.cidade.regioes)

        fome = np.asarray(observacao.fome, dtype=float)
        if fome.shape != (n,):
            raise ValueError(f"fome deve ter shape ({n},), recebeu {fome.shape}")

        seguranca = np.asarray(observacao.seguranca, dtype=int)
        if seguranca.shape != (n,):
            raise ValueError(
                f"seguranca deve ter shape ({n},), recebeu {seguranca.shape}"
            )

        deposito = np.asarray(observacao.deposito, dtype=bool)
        if deposito.shape != (n_regioes,):
            raise ValueError(
                f"deposito deve ter shape ({n_regioes},), recebeu {deposito.shape}"
            )

        return fome, seguranca, deposito

    def _inicializar_plano(
        self, fome: np.ndarray, seguranca: np.ndarray
    ) -> tuple[_PlanoInterno, np.ndarray]:
        fome_sem = self._fome_sem_entrega(fome, seguranca)
        plano = _PlanoInterno(
            selecionados=set(),
            cestas=np.zeros(self.cidade.n, dtype=float),
            fome_plano=fome_sem.copy(),
        )
        return plano, fome_sem

    def _aplicar_passos_gulosos(
        self,
        plano: _PlanoInterno,
        fome: np.ndarray,
        seguranca: np.ndarray,
        deposito: np.ndarray,
        *,
        candidatos: np.ndarray,
        alvo_reducao_ponderada: float | None,
        teto_custo_total: float | None,
    ) -> None:
        """
        Expande `plano` iterativamente escolhendo a ação de menor custo por
        unidade de fome ponderada reduzida:
          - Cobertura total (cestas = N_i / k): zera a fome e renova a segurança;
          - Cobertura parcial (0 < cestas < N_i / k): reduz a fome na proporção
            da cobertura quando suficiente para o déficit ou limitada pela verba.
        """
        preco_cesta = self.params.preco_cesta
        necessarias = self._cestas_cheias()
        reducao_acumulada = 0.0

        while True:
            if alvo_reducao_ponderada is not None:
                deficit_restante = alvo_reducao_ponderada - reducao_acumulada
                if deficit_restante <= _TOL:
                    break
            else:
                deficit_restante = float("inf")

            custo_atual = self._custo_total_plano(plano, deposito)
            orcamento_restante = (
                float("inf")
                if teto_custo_total is None
                else max(0.0, teto_custo_total - custo_atual)
            )
            if orcamento_restante <= _TOL:
                break

            melhor_razao = float("inf")
            # formato: (idx_bairro, cestas_total_novo, fome_final_nova, ganho_ponderado)
            melhor_acao: tuple[int, float, float, float] | None = None

            for idx_raw in candidatos:
                idx = int(idx_raw)
                f_plano_atual = float(plano.fome_plano[idx])
                if f_plano_atual <= _TOL:
                    continue

                pop_i = float(self.cidade.pop[idx])
                f_i = float(fome[idx])
                seg_i = int(seguranca[idx])
                c_atual = float(plano.cestas[idx])
                c_cheia = float(necessarias[idx])
                c_faltando = c_cheia - c_atual
                if c_faltando <= _TOL:
                    continue

                delta_t = self._delta_transporte(idx, plano.selecionados, deposito)
                if delta_t > orcamento_restante + _TOL:
                    continue

                folga_cestas = max(0.0, orcamento_restante - delta_t)
                c_add_max = (
                    c_faltando
                    if preco_cesta <= _TOL
                    else min(c_faltando, folga_cestas / preco_cesta)
                )
                if c_add_max <= _TOL:
                    continue

                # Opção 1: cobertura total (zera fome e renova segurança)
                if c_add_max >= c_faltando - _TOL:
                    ganho_cheio = pop_i * f_plano_atual
                    custo_cheio = delta_t + c_faltando * preco_cesta
                    ganho_util = min(ganho_cheio, deficit_restante)
                    if ganho_util > _TOL:
                        razao = custo_cheio / ganho_util
                        if razao < melhor_razao - _TOL:
                            melhor_razao = razao
                            melhor_acao = (idx, c_cheia, 0.0, ganho_cheio)

                # Opção 2: cobertura parcial (quando reduz déficit exato ou verba não fecha cheia)
                candidatos_c_total: list[float] = []
                if deficit_restante < pop_i * f_plano_atual - _TOL:
                    f_alvo = max(0.0, f_plano_atual - deficit_restante / pop_i)
                    c_exato = self._cestas_para_fome_alvo(f_i, seg_i, f_alvo, pop_i)
                    if c_exato is not None and c_exato > c_atual + _TOL:
                        c_add_exato = c_exato - c_atual
                        if c_add_exato <= c_add_max + _TOL:
                            candidatos_c_total.append(c_exato)

                if c_add_max < c_faltando - _TOL:
                    candidatos_c_total.append(c_atual + c_add_max)

                for c_total_cand in candidatos_c_total:
                    c_add = c_total_cand - c_atual
                    if c_add <= _TOL:
                        continue
                    f_nova = self._fome_final_bairro(f_i, seg_i, c_total_cand, pop_i)
                    ganho_parcial = pop_i * (f_plano_atual - f_nova)
                    if ganho_parcial <= _TOL:
                        continue
                    custo_parcial = delta_t + c_add * preco_cesta
                    ganho_util = min(ganho_parcial, deficit_restante)
                    razao = custo_parcial / ganho_util
                    if razao < melhor_razao - _TOL:
                        melhor_razao = razao
                        melhor_acao = (idx, c_total_cand, f_nova, ganho_parcial)

            if melhor_acao is None:
                break

            idx, c_total_novo, f_nova, ganho_real = melhor_acao
            plano.selecionados.add(idx)
            plano.cestas[idx] = c_total_novo
            plano.fome_plano[idx] = f_nova
            reducao_acumulada += ganho_real

    def _custo_por_regiao(
        self,
        plano: _PlanoInterno,
        deposito: np.ndarray,
    ) -> np.ndarray:
        """Reparte custo de cestas e transporte por região na ordem de cidade.regioes."""
        n_regioes = len(self.cidade.regioes)
        preco_cesta = self.params.preco_cesta
        custo_km = self.params.custo_km

        custos = np.bincount(
            self.cidade.regiao,
            weights=plano.cestas * preco_cesta,
            minlength=n_regioes,
        ).astype(float)

        grupos = self._agrupar_por_origem(plano.selecionados, deposito)
        for origem, destinos in grupos.items():
            custo_transp_grupo = custo_km * self._distancia_rota_cached(
                origem, destinos
            )
            if not destinos or custo_transp_grupo <= 0.0:
                continue
            indices_dest = np.array(
                [self.cidade.ids.index(b) for b in destinos], dtype=int
            )
            contagem_reg = np.bincount(
                self.cidade.regiao[indices_dest], minlength=n_regioes
            )
            custos += custo_transp_grupo * (contagem_reg / len(destinos))

        return custos

    # ------------------------------------------------------------------
    # Passo 3: Proposta (custo mínimo para manter F <= F_max)
    # ------------------------------------------------------------------

    def _propor(self, observacao: ObservacaoAlimentacao) -> PropostaAlimentacao:
        fome, seguranca, deposito = self._validar_observacao(observacao)
        plano, fome_sem = self._inicializar_plano(fome, seguranca)

        fome_media_atual = fome_media(fome, self.cidade)
        w_proj = float(self.cidade.pop @ fome_sem)
        w_max = float(self.params.fome_max * self.cidade.pop.sum())
        deficit = max(0.0, w_proj - w_max)

        if deficit > _TOL:
            self._aplicar_passos_gulosos(
                plano,
                fome,
                seguranca,
                deposito,
                candidatos=np.arange(self.cidade.n, dtype=int),
                alvo_reducao_ponderada=deficit,
                teto_custo_total=None,
            )

        dist_rota = self._distancia_total_plano(plano.selecionados, deposito)
        custo_cestas = self._custo_cestas_plano(plano.cestas)
        custo_transporte = self.params.custo_km * dist_rota
        custo_ciclo, custo_ciclo_dep = self._calcular_custos_ciclo()

        # Bairros com segurança zerada ou expirando no turno, ordenados por impacto
        impacto = self.cidade.pop * (fome_sem - fome)
        indices_criticos = np.flatnonzero(seguranca <= 1)
        ordem_criticos = sorted(
            (int(i) for i in indices_criticos),
            key=lambda i: (-float(impacto[i]), -float(self.cidade.pop[i] * fome_sem[i]), i),
        )
        criticos = tuple(self.cidade.ids[i] for i in ordem_criticos)

        return PropostaAlimentacao(
            turno=observacao.turno,
            custo_cestas=custo_cestas,
            custo_transporte=custo_transporte,
            dist_rota=dist_rota,
            cestas_previstas=plano.cestas.copy(),
            custo_por_regiao=self._custo_por_regiao(plano, deposito),
            custo_ciclo=custo_ciclo,
            custo_ciclo_dep=custo_ciclo_dep,
            fome_media_atual=fome_media_atual,
            fome_media_projetada=fome_media(plano.fome_plano, self.cidade),
            bairros_criticos=criticos,
        )

    # ------------------------------------------------------------------
    # Passo 5: Execução (reservas regionais + mínimo + verba extra)
    # ------------------------------------------------------------------

    def _executar(
        self,
        alocacao: AlocacaoAlimentacao,
        observacao: ObservacaoAlimentacao,
    ) -> ResultadoExecucaoAlimentacao:
        fome, seguranca, deposito = self._validar_observacao(observacao)
        n = self.cidade.n
        n_regioes = len(self.cidade.regioes)

        if alocacao.reserva_regional is not None and alocacao.reserva_regional.shape != (
            n_regioes,
        ):
            raise ValueError(
                f"reserva_regional deve ter shape ({n_regioes},), "
                f"recebeu {alocacao.reserva_regional.shape}"
            )

        if alocacao.verba_total <= _TOL:
            return ResultadoExecucaoAlimentacao(
                turno=observacao.turno,
                verba_recebida=alocacao.verba_total,
                gasto_insumo=0.0,
                gasto_transporte=0.0,
                rotas=[],
                cestas=np.zeros(n, dtype=float),
            )

        plano, _ = self._inicializar_plano(fome, seguranca)
        todos_bairros = np.arange(n, dtype=int)

        # Fase 1: Reservas regionais (força entregas nas regiões escolhidas pelo prefeito)
        if alocacao.reserva_regional is not None:
            for r in range(n_regioes):
                valor_reserva = float(alocacao.reserva_regional[r])
                if valor_reserva <= _TOL:
                    continue
                custo_antes = self._custo_total_plano(plano, deposito)
                teto_regiao = min(alocacao.verba_total, custo_antes + valor_reserva)
                candidatos_r = np.flatnonzero(self.cidade.regiao == r)
                self._aplicar_passos_gulosos(
                    plano,
                    fome,
                    seguranca,
                    deposito,
                    candidatos=candidatos_r,
                    alvo_reducao_ponderada=None,
                    teto_custo_total=teto_regiao,
                )

        # Fase 2: Verba livre — garante F <= F_max (se ainda houver déficit)
        custo_pos_reservas = self._custo_total_plano(plano, deposito)
        teto_verba_livre = min(
            alocacao.verba_total, custo_pos_reservas + alocacao.verba_livre
        )

        w_atual_plano = float(self.cidade.pop @ plano.fome_plano)
        w_max = float(self.params.fome_max * self.cidade.pop.sum())
        deficit_restante = max(0.0, w_atual_plano - w_max)

        if deficit_restante > _TOL and teto_verba_livre > custo_pos_reservas + _TOL:
            self._aplicar_passos_gulosos(
                plano,
                fome,
                seguranca,
                deposito,
                candidatos=todos_bairros,
                alvo_reducao_ponderada=deficit_restante,
                teto_custo_total=teto_verba_livre,
            )

        # Fase 3: Verba extra restante (Oráculo / Nível 3 reduzindo fome para conter contágio)
        custo_pos_minimo = self._custo_total_plano(plano, deposito)
        if teto_verba_livre > custo_pos_minimo + _TOL:
            self._aplicar_passos_gulosos(
                plano,
                fome,
                seguranca,
                deposito,
                candidatos=todos_bairros,
                alvo_reducao_ponderada=None,
                teto_custo_total=teto_verba_livre,
            )

        rotas, dist_total = self._construir_rotas_finais(plano.selecionados, deposito)
        gasto_cestas = self._custo_cestas_plano(plano.cestas)
        gasto_transporte = self.params.custo_km * dist_total

        return ResultadoExecucaoAlimentacao(
            turno=observacao.turno,
            verba_recebida=alocacao.verba_total,
            gasto_insumo=gasto_cestas,
            gasto_transporte=gasto_transporte,
            rotas=rotas,
            cestas=plano.cestas.copy(),
        )

    def _clonar_estado_interno(self, origem: SecretarioAlimentacao) -> None:
        self._cache_dist_rota = (
            origem._cache_dist_rota if self.cidade is origem.cidade else {}
        )
        self._cache_ciclos = (
            origem._cache_ciclos
            if self.cidade is origem.cidade and self.params == origem.params
            else {}
        )
