# motor de planejamento em clones: alocação de 1 turno e obras em horizonte de H turnos
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

from src.environment.cidade import Cidade
from src.environment.fome import aplicar_entregas, fome_media, passo_fome
from src.environment.instalacoes import (
    construir_instalacao,
    custo_manutencao_turno,
    opcoes_construcao_disponiveis,
)
from src.environment.notificacao import notificar, observacao_saude
from src.environment.saude import passo_saude
from src.environment.state import CityState

from .prefeito_base import (
    ContextoTurnoPrefeito,
    EscolhaObra,
    alocar_saude_proporcional,
    criar_contexto_turno,
)
from .propostas import (
    AlocacaoAlimentacao,
    AlocacaoSaude,
    ObservacaoAlimentacao,
    ResultadoExecucaoAlimentacao,
    ResultadoExecucaoSaude,
)
from .secretario_base import SecretarioBase

PoliticaHorizonte = Literal["rapida", "completa"]

_TOL = 1e-9


@dataclass(frozen=True)
class PesosPlanejamento:
    """Pesos da função de custo usada para ranquear perfis e trajetórias."""

    peso_infectados: float = 10.0
    peso_fome: float = 2.5
    peso_caos: float = 1.5
    peso_caixa: float = 0.25
    penalidade_inviavel_fome: float = 1e3
    penalidade_derrota: float = 1e6


@dataclass(frozen=True)
class ResultadoPassoSimulacao:
    """Estado e métricas resultantes da simulação de 1 turno sobre um clone."""

    state: CityState
    fome_media: float
    infectados_totais: float
    caos: float
    saldo_final: float
    derrota: bool
    vitoria: bool
    motivo_termino: str | None = None
    resultado_alimentacao: ResultadoExecucaoAlimentacao | None = None
    resultado_saude: ResultadoExecucaoSaude | None = None
    doses_efetivas: np.ndarray | None = None


@dataclass(frozen=True)
class PerfilAlocacao:
    """Perfil candidato de alocação (e obra opcional) avaliado pelo planejador."""

    nome: str
    alocacao_alimentacao: AlocacaoAlimentacao
    alocacao_saude: AlocacaoSaude
    obra: EscolhaObra | None = None


@dataclass(frozen=True)
class AvaliacaoPerfil:
    """Resultado completo da avaliação de um perfil candidato."""

    perfil: PerfilAlocacao
    resultado: ResultadoPassoSimulacao
    respeita_fome: bool
    viavel: bool
    custo_objetivo: float


@dataclass(frozen=True)
class ResultadoPlanejamentoAlocacao:
    """Melhor perfil escolhido pelo planejador de 1 turno e diagnósticos."""

    melhor: AvaliacaoPerfil
    avaliacoes: tuple[AvaliacaoPerfil, ...]
    usou_fallback_fome: bool


@dataclass(frozen=True)
class AvaliacaoObraHorizonte:
    """Resultado da simulação de H turnos para uma opção candidata de obra."""

    obra: EscolhaObra | None
    melhor_alocacao_inicial: AvaliacaoPerfil
    trajetoria: tuple[ResultadoPassoSimulacao, ...]
    respeita_fome: bool
    derrota_no_horizonte: bool
    viavel: bool
    custo_trajetoria: float
    infectados_finais: float
    fome_media_final: float
    saldo_final: float


@dataclass(frozen=True)
class ResultadoPlanejamentoObras:
    """Melhor dupla (obra + alocação do turno) escolhida sobre o horizonte H."""

    melhor: AvaliacaoObraHorizonte
    avaliacoes: tuple[AvaliacaoObraHorizonte, ...]
    horizonte_usado: int
    politica_horizonte: PoliticaHorizonte
    usou_fallback_fome: bool


class SimuladorPassoTurno(Protocol):
    """Protocolo injetável que executa 1 turno completo sobre clones isolados."""

    def __call__(
        self,
        state: CityState,
        cidade: Cidade,
        alocacao_alimentacao: AlocacaoAlimentacao,
        alocacao_saude: AlocacaoSaude,
        *,
        obra: EscolhaObra | None = None,
        sec_alimentacao: SecretarioBase | None = None,
        sec_saude: SecretarioBase | None = None,
    ) -> ResultadoPassoSimulacao: ...


def _garantir_observacao_secretarios(
    state: CityState,
    cidade: Cidade,
    sec_alim: SecretarioBase | None,
    sec_saude: SecretarioBase | None,
    *,
    forcar_atualizacao: bool = False,
    doses_aplicadas_anterior: np.ndarray | None = None,
) -> None:
    if sec_alim is not None:
        obs_atual = sec_alim.ultima_observacao
        if forcar_atualizacao or obs_atual is None or obs_atual.turno != state.turno:
            if forcar_atualizacao:
                sec_alim.ultima_proposta = None
            sec_alim.observar(
                ObservacaoAlimentacao(
                    turno=int(state.turno),
                    fome=state.fome.copy(),
                    seguranca=state.seguranca.copy(),
                    deposito=state.deposito.copy(),
                )
            )

    if sec_saude is not None:
        obs_atual = sec_saude.ultima_observacao
        if forcar_atualizacao or obs_atual is None or obs_atual.turno != state.turno:
            if forcar_atualizacao:
                sec_saude.ultima_proposta = None
            sec_saude.observar(
                observacao_saude(
                    state,
                    cidade,
                    doses_anteriores=doses_aplicadas_anterior,
                )
            )


def _executar_alimentacao_fallback(
    state: CityState, cidade: Cidade, aloc: AlocacaoAlimentacao
) -> tuple[np.ndarray, float]:
    """Aproximação determinística de entregas quando não há instância de secretário."""
    p = state.params
    preco_cesta = max(float(p.preco_cesta), _TOL)
    verba = max(0.0, float(aloc.verba_total))
    cestas = np.zeros(cidade.n, dtype=float)
    if verba <= _TOL:
        return cestas, 0.0

    verba_usada = 0.0
    if aloc.reserva_regional is not None:
        for idx_reg, verba_reg_raw in enumerate(aloc.reserva_regional):
            verba_reg = float(verba_reg_raw)
            if verba_reg <= _TOL or idx_reg >= len(cidade.regioes):
                continue
            bairros_r = np.flatnonzero(cidade.regiao == idx_reg)
            if len(bairros_r) == 0:
                continue
            fome_r = state.fome[bairros_r]
            soma_peso = float(np.dot(cidade.pop[bairros_r], np.maximum(fome_r, 0.01)))
            for idx_b in bairros_r:
                peso = float(cidade.pop[idx_b] * max(state.fome[idx_b], 0.01))
                parcela = verba_reg * (peso / soma_peso)
                cestas[idx_b] += parcela / preco_cesta
            verba_usada += verba_reg

    verba_livre = max(0.0, verba - verba_usada)
    if verba_livre > _TOL:
        ordem = sorted(
            range(cidade.n),
            key=lambda i: (
                state.seguranca[i] <= 1,
                float(state.fome[i]),
                float(cidade.pop[i]),
            ),
            reverse=True,
        )
        pesos = np.array(
            [
                float(cidade.pop[i])
                * (max(float(state.fome[i]), 0.05) + (0.2 if state.seguranca[i] <= 1 else 0.0))
                for i in ordem
            ],
            dtype=float,
        )
        soma_pesos = float(pesos.sum())
        if soma_pesos > _TOL:
            for pos_ord, idx_b in enumerate(ordem):
                cestas[idx_b] += (verba_livre * (pesos[pos_ord] / soma_pesos)) / preco_cesta
            verba_usada += verba_livre

    return cestas, min(verba, verba_usada)


def _executar_saude_fallback(
    state: CityState, cidade: Cidade, aloc: AlocacaoSaude
) -> tuple[np.ndarray, float]:
    """Aproximação determinística de doses quando não há instância de secretário."""
    p = state.params
    preco_med = max(float(p.preco_med), _TOL)
    custo_km = max(0.0, float(p.custo_km))
    doses = np.zeros(cidade.n, dtype=float)
    gasto_total = 0.0

    for idx_reg in range(len(cidade.regioes)):
        verba_r = (
            max(0.0, float(aloc.verba_saude[idx_reg]))
            if idx_reg < aloc.verba_saude.size
            else 0.0
        )
        if verba_r <= _TOL:
            continue
        bairros_r = np.flatnonzero((cidade.regiao == idx_reg) & (state.I > _TOL))
        if len(bairros_r) == 0:
            continue

        origem = int(cidade.mediana[idx_reg]) if state.posto[idx_reg] else cidade.prefeitura
        dist_min = float(cidade.D[origem, bairros_r].min())
        custo_transp_est = min(verba_r, custo_km * dist_min)
        if verba_r < custo_km * dist_min - _TOL:
            continue

        verba_med = max(0.0, verba_r - custo_transp_est)
        doses_disp = verba_med / preco_med
        soma_i = float(state.I[bairros_r].sum())
        if soma_i <= _TOL:
            continue

        gasto_med = 0.0
        for idx_b in bairros_r:
            alvo = min(float(state.I[idx_b]), doses_disp * (float(state.I[idx_b]) / soma_i))
            doses[idx_b] = alvo
            gasto_med += alvo * preco_med
        gasto_total += min(verba_r, custo_transp_est + gasto_med)

    return doses, gasto_total


def _executar_passo_em_clone(
    estado: CityState,
    cidade: Cidade,
    alocacao_alimentacao: AlocacaoAlimentacao,
    alocacao_saude: AlocacaoSaude,
    *,
    obra: EscolhaObra | None = None,
    sec_alim_c: SecretarioBase | None = None,
    sec_saude_c: SecretarioBase | None = None,
    doses_aplicadas_anterior: np.ndarray | None = None,
) -> ResultadoPassoSimulacao:
    """Avança 1 turno diretamente sobre `estado`, `sec_alim_c` e `sec_saude_c` já clonados."""
    p = estado.params

    if obra is not None:
        construir_instalacao(estado, cidade, obra.tipo, obra.regiao, debitar_saldo=True)

    manutencao = custo_manutencao_turno(estado, cidade)

    _garantir_observacao_secretarios(
        estado,
        cidade,
        sec_alim_c,
        sec_saude_c,
        forcar_atualizacao=False,
        doses_aplicadas_anterior=doses_aplicadas_anterior,
    )

    res_alim: ResultadoExecucaoAlimentacao | None = None
    res_saude: ResultadoExecucaoSaude | None = None

    if sec_alim_c is not None:
        res_alim = sec_alim_c.executar(alocacao_alimentacao)
        cestas = np.asarray(res_alim.cestas, dtype=float)
        gasto_alim = float(res_alim.gasto_total)
    else:
        cestas, gasto_alim = _executar_alimentacao_fallback(
            estado, cidade, alocacao_alimentacao
        )

    if sec_saude_c is not None:
        res_saude = sec_saude_c.executar(alocacao_saude)
        doses = np.asarray(res_saude.doses, dtype=float)
        gasto_saude = float(res_saude.gasto_total)
    else:
        doses, gasto_saude = _executar_saude_fallback(estado, cidade, alocacao_saude)

    # Passo 6: dinâmica determinística da fome
    aplicar_entregas(estado, cidade, cestas)
    passo_fome(estado, cidade)
    f_media = fome_media(estado, cidade)

    # Passo 7: contágio e notificação
    novos, doses_ef = passo_saude(estado, cidade, doses)
    notificar(estado, cidade, novos)

    # Passo 8: caos, arrecadação e atualização do saldo
    i_total = float(estado.I.sum())
    taxa_fome = f_media / max(float(p.fome_max), 1e-6)
    taxa_doenca = i_total / max(float(p.infectados_max), 1.0)
    caos = float(
        np.clip(float(p.peso_fome) * taxa_fome + float(p.peso_saude) * taxa_doenca, 0.0, 1.0)
    )
    arrecadacao = float(p.arrecadacao_base) * (1.0 - caos)
    estado.saldo = max(
        0.0, float(estado.saldo) - gasto_alim - gasto_saude - manutencao + arrecadacao
    )
    estado.turno += 1

    derrota_fome = f_media > float(p.fome_max) + _TOL
    derrota_doenca = i_total >= float(p.infectados_max)
    derrota = derrota_fome or derrota_doenca
    vitoria = (not derrota) and (estado.turno >= int(p.turnos_max))

    motivo: str | None = None
    if derrota_fome:
        motivo = "fome"
    elif derrota_doenca:
        motivo = "infectados"
    elif vitoria:
        motivo = "vitoria"

    return ResultadoPassoSimulacao(
        state=estado,
        fome_media=f_media,
        infectados_totais=i_total,
        caos=caos,
        saldo_final=float(estado.saldo),
        derrota=derrota,
        vitoria=vitoria,
        motivo_termino=motivo,
        resultado_alimentacao=res_alim,
        resultado_saude=res_saude,
        doses_efetivas=doses_ef.copy(),
    )


def simular_passo_turno_padrao(
    state: CityState,
    cidade: Cidade,
    alocacao_alimentacao: AlocacaoAlimentacao,
    alocacao_saude: AlocacaoSaude,
    *,
    obra: EscolhaObra | None = None,
    sec_alimentacao: SecretarioBase | None = None,
    sec_saude: SecretarioBase | None = None,
) -> ResultadoPassoSimulacao:
    """Simula 1 turno completo sobre clones isolados de estado e secretários."""
    estado = state.clone()
    p = estado.params
    sec_alim_c = (
        None
        if sec_alimentacao is None
        else sec_alimentacao.clonar(cidade, novos_params=p)
    )
    sec_saude_c = (
        None if sec_saude is None else sec_saude.clonar(cidade, novos_params=p)
    )
    return _executar_passo_em_clone(
        estado,
        cidade,
        alocacao_alimentacao,
        alocacao_saude,
        obra=obra,
        sec_alim_c=sec_alim_c,
        sec_saude_c=sec_saude_c,
    )


class PlanejadorAlocacao:
    """Seleciona a melhor alocação em 1 turno simulando perfis candidatos em clones."""

    def __init__(
        self,
        cidade: Cidade,
        *,
        simulador_passo: SimuladorPassoTurno | None = None,
        pesos: PesosPlanejamento | None = None,
    ) -> None:
        self.cidade: Cidade = cidade
        self.simulador_passo: SimuladorPassoTurno = (
            simular_passo_turno_padrao if simulador_passo is None else simulador_passo
        )
        self.pesos: PesosPlanejamento = (
            PesosPlanejamento() if pesos is None else pesos
        )

    def _fome_media_por_regiao(self, fome: np.ndarray) -> np.ndarray:
        n_regioes = len(self.cidade.regioes)
        medias = np.zeros(n_regioes, dtype=float)
        if fome.size != self.cidade.n:
            return medias
        for idx_reg in range(n_regioes):
            bairros_r = np.flatnonzero(self.cidade.regiao == idx_reg)
            pop_r = float(self.cidade.pop[bairros_r].sum())
            if pop_r > _TOL:
                medias[idx_reg] = float(
                    np.dot(self.cidade.pop[bairros_r], fome[bairros_r]) / pop_r
                )
        return medias

    def _regiao_critica_fome_doenca(
        self, contexto: ContextoTurnoPrefeito
    ) -> int | None:
        inf_reg = contexto.proposta_saude.infectados_est_reg
        fome_reg = self._fome_media_por_regiao(contexto.fome)
        if inf_reg.size != len(self.cidade.regioes):
            return None
        scores = fome_reg * (1.0 + inf_reg)
        if scores.size == 0 or float(scores.max()) <= _TOL:
            return None
        return int(np.argmax(scores))

    def _alocar_saude_priorizada(
        self,
        contexto: ContextoTurnoPrefeito,
        verba_disponivel: float,
        *,
        respeitar_piso_t_min: bool,
    ) -> AlocacaoSaude:
        n_regioes = len(self.cidade.regioes)
        verba_restante = max(0.0, float(verba_disponivel))
        aloc = np.zeros(n_regioes, dtype=float)
        if verba_restante <= _TOL:
            return AlocacaoSaude(verba_saude=aloc)

        prop_saude = contexto.proposta_saude
        pedidos = prop_saude.pedido
        t_mins = prop_saude.transp_min
        inf_regs = prop_saude.infectados_est_reg
        fome_reg = self._fome_media_por_regiao(contexto.fome)

        def _chave_risco(idx_reg: int) -> tuple[float, float, int]:
            inf_r = float(inf_regs[idx_reg]) if idx_reg < inf_regs.size else 0.0
            ped_r = float(pedidos[idx_reg]) if idx_reg < pedidos.size else 0.0
            return (-(inf_r * (1.0 + float(fome_reg[idx_reg]))), -ped_r, idx_reg)

        for idx_reg in sorted(range(n_regioes), key=_chave_risco):
            pedido_r = max(0.0, float(pedidos[idx_reg]))
            t_min_r = max(0.0, float(t_mins[idx_reg]))
            if pedido_r <= _TOL or verba_restante <= _TOL:
                continue
            if respeitar_piso_t_min and verba_restante < t_min_r - _TOL:
                continue
            entrega = min(pedido_r, verba_restante)
            aloc[idx_reg] = entrega
            verba_restante = max(0.0, verba_restante - entrega)

        return AlocacaoSaude(verba_saude=aloc)

    def gerar_perfis_candidatos(
        self,
        contexto: ContextoTurnoPrefeito,
        *,
        obra: EscolhaObra | None = None,
    ) -> list[PerfilAlocacao]:
        """Gera um conjunto discreto e deduplicado de perfis factíveis no orçamento."""
        n_regioes = len(self.cidade.regioes)
        custo_obra = 0.0 if obra is None else max(0.0, float(obra.custo_estimado))
        saldo_livre = max(0.0, float(contexto.saldo) - custo_obra)
        minimo_alim = min(
            saldo_livre, max(0.0, float(contexto.proposta_alimentacao.custo_minimo))
        )
        folga_apos_min = max(0.0, saldo_livre - minimo_alim)
        regiao_critica = self._regiao_critica_fome_doenca(contexto)

        opcoes_alim: list[tuple[str, AlocacaoAlimentacao]] = [
            ("alim_min", AlocacaoAlimentacao(verba_total=minimo_alim, reserva_regional=None))
        ]

        if folga_apos_min > _TOL:
            for frac, tag in ((0.25, "alim_extra_25"), (0.50, "alim_extra_50")):
                verba_a = min(saldo_livre, minimo_alim + frac * folga_apos_min)
                opcoes_alim.append(
                    (tag, AlocacaoAlimentacao(verba_total=verba_a, reserva_regional=None))
                )
            if regiao_critica is not None:
                extra_res = 0.30 * folga_apos_min
                verba_a = min(saldo_livre, minimo_alim + extra_res)
                reserva = np.zeros(n_regioes, dtype=float)
                reserva[regiao_critica] = extra_res
                opcoes_alim.append(
                    (
                        f"alim_reserva_{self.cidade.regioes[regiao_critica]}",
                        AlocacaoAlimentacao(
                            verba_total=verba_a,
                            reserva_regional=reserva,
                        ),
                    )
                )

        pedidos_saude = contexto.proposta_saude.pedido
        perfis: list[PerfilAlocacao] = []
        vistos: set[tuple[Any, ...]] = set()

        for nome_a, aloc_a in opcoes_alim:
            folga_saude = max(0.0, saldo_livre - aloc_a.verba_total)
            opcoes_saude = [
                ("saude_prop", alocar_saude_proporcional(self.cidade, pedidos_saude, folga_saude)),
                (
                    "saude_caixa_30",
                    alocar_saude_proporcional(self.cidade, pedidos_saude, 0.70 * folga_saude),
                ),
                (
                    "saude_risco",
                    self._alocar_saude_priorizada(
                        contexto, folga_saude, respeitar_piso_t_min=False
                    ),
                ),
                (
                    "saude_tmin",
                    self._alocar_saude_priorizada(
                        contexto, folga_saude, respeitar_piso_t_min=True
                    ),
                ),
            ]

            for nome_s, aloc_s in opcoes_saude:
                chave_res = (
                    ()
                    if aloc_a.reserva_regional is None
                    else tuple(round(float(x), 6) for x in aloc_a.reserva_regional)
                )
                chave = (
                    round(aloc_a.verba_total, 6),
                    chave_res,
                    tuple(round(float(x), 6) for x in aloc_s.verba_saude),
                )
                if chave in vistos:
                    continue
                vistos.add(chave)
                perfis.append(
                    PerfilAlocacao(
                        nome=f"{nome_a}__{nome_s}",
                        alocacao_alimentacao=aloc_a,
                        alocacao_saude=aloc_s,
                        obra=obra,
                    )
                )

        return perfis

    def calcular_custo_objetivo(
        self, resultado: ResultadoPassoSimulacao, state_referencia: CityState
    ) -> tuple[bool, bool, float]:
        """Calcula se respeita `fome_max`, se é viável e o custo objetivo (menor é melhor)."""
        p = state_referencia.params
        fome_max = max(float(p.fome_max), 1e-6)
        inf_max = max(float(p.infectados_max), 1.0)
        arrec_base = max(float(p.arrecadacao_base), 1.0)

        respeita_fome = resultado.fome_media <= fome_max + _TOL
        viavel = respeita_fome and (not resultado.derrota)

        custo = (
            self.pesos.peso_infectados * (resultado.infectados_totais / inf_max)
            + self.pesos.peso_fome * (resultado.fome_media / fome_max)
            + self.pesos.peso_caos * resultado.caos
            - self.pesos.peso_caixa * (resultado.saldo_final / arrec_base)
        )
        if not respeita_fome:
            custo += self.pesos.penalidade_inviavel_fome * (
                1.0 + max(0.0, resultado.fome_media - fome_max) / fome_max
            )
        if resultado.derrota:
            custo += self.pesos.penalidade_derrota
        return respeita_fome, viavel, float(custo)

    def planejar_alocacao(
        self,
        state: CityState,
        contexto: ContextoTurnoPrefeito,
        *,
        obra: EscolhaObra | None = None,
        sec_alimentacao: SecretarioBase | None = None,
        sec_saude: SecretarioBase | None = None,
    ) -> ResultadoPlanejamentoAlocacao:
        """Simula todos os perfis em clones de 1 turno e retorna o melhor perfil."""
        perfis = self.gerar_perfis_candidatos(contexto, obra=obra)
        avaliacoes: list[AvaliacaoPerfil] = []

        for perfil in perfis:
            res = self.simulador_passo(
                state,
                self.cidade,
                perfil.alocacao_alimentacao,
                perfil.alocacao_saude,
                obra=obra,
                sec_alimentacao=sec_alimentacao,
                sec_saude=sec_saude,
            )
            respeita_fome, viavel, custo_obj = self.calcular_custo_objetivo(res, state)
            avaliacoes.append(
                AvaliacaoPerfil(
                    perfil=perfil,
                    resultado=res,
                    respeita_fome=respeita_fome,
                    viavel=viavel,
                    custo_objetivo=custo_obj,
                )
            )

        viaveis = [av for av in avaliacoes if av.viavel]
        com_fome_ok = [av for av in avaliacoes if av.respeita_fome]

        if viaveis:
            melhor = min(viaveis, key=lambda av: (av.custo_objetivo, av.perfil.nome))
            usou_fallback = False
        elif com_fome_ok:
            melhor = min(com_fome_ok, key=lambda av: (av.custo_objetivo, av.perfil.nome))
            usou_fallback = False
        else:
            melhor = min(
                avaliacoes,
                key=lambda av: (
                    av.resultado.fome_media,
                    av.resultado.infectados_totais,
                    av.custo_objetivo,
                ),
            )
            usou_fallback = True

        return ResultadoPlanejamentoAlocacao(
            melhor=melhor,
            avaliacoes=tuple(avaliacoes),
            usou_fallback_fome=usou_fallback,
        )


class PlanejadorObras:
    """Planejador de obras em horizonte de H turnos para as opções de construção."""

    def __init__(
        self,
        cidade: Cidade,
        *,
        horizonte: int = 6,
        politica_horizonte: PoliticaHorizonte = "rapida",
        planejador_alocacao: PlanejadorAlocacao | None = None,
        pesos: PesosPlanejamento | None = None,
    ) -> None:
        if horizonte < 1:
            raise ValueError(f"horizonte deve ser >= 1, recebeu {horizonte}")
        if politica_horizonte not in ("rapida", "completa"):
            raise ValueError(
                f"politica_horizonte inválida: {politica_horizonte!r}. Use 'rapida' ou 'completa'."
            )
        self.cidade: Cidade = cidade
        self.horizonte: int = int(horizonte)
        self.politica_horizonte: PoliticaHorizonte = politica_horizonte
        self.planejador_alocacao: PlanejadorAlocacao = (
            PlanejadorAlocacao(cidade, pesos=pesos)
            if planejador_alocacao is None
            else planejador_alocacao
        )
        self.pesos: PesosPlanejamento = (
            self.planejador_alocacao.pesos if pesos is None else pesos
        )

    def listar_opcoes_construcao(
        self, state: CityState, *, incluir_nao_construir: bool = True
    ) -> list[EscolhaObra | None]:
        """Enumera 'não construir' + instalações ainda não construídas que cabem no saldo."""
        opcoes: list[EscolhaObra | None] = [None] if incluir_nao_construir else []
        for tipo, regiao, custo in opcoes_construcao_disponiveis(
            state, self.cidade, apenas_com_saldo=True
        ):
            opcoes.append(EscolhaObra(tipo=tipo, regiao=regiao, custo_estimado=custo))
        return opcoes

    def _montar_contexto_clone(
        self,
        estado: CityState,
        sec_alim: SecretarioBase,
        sec_saude: SecretarioBase,
        *,
        forcar_atualizacao: bool,
        doses_anteriores: np.ndarray | None,
        incluir_estado_real: bool,
    ) -> ContextoTurnoPrefeito:
        _garantir_observacao_secretarios(
            estado,
            self.cidade,
            sec_alim,
            sec_saude,
            forcar_atualizacao=forcar_atualizacao,
            doses_aplicadas_anterior=doses_anteriores,
        )
        prop_alim = sec_alim.propor()
        prop_saude = sec_saude.propor()
        return criar_contexto_turno(
            estado,
            self.cidade,
            prop_alim,
            prop_saude,
            doses_aplicadas_anterior=doses_anteriores,
            incluir_estado_real=incluir_estado_real,
        )

    def _decidir_alocacao_rapida_futuro(
        self, estado: CityState, contexto: ContextoTurnoPrefeito
    ) -> tuple[AlocacaoAlimentacao, AlocacaoSaude]:
        """Política rápida e consistente para os turnos futuros k >= 1 no horizonte."""
        saldo = max(0.0, float(contexto.saldo))
        minimo_alim = min(
            saldo, max(0.0, float(contexto.proposta_alimentacao.custo_minimo))
        )
        folga = max(0.0, saldo - minimo_alim)

        verba_alim = minimo_alim
        f_proj = float(contexto.proposta_alimentacao.fome_media_projetada)
        f_max = max(float(estado.params.fome_max), 1e-6)
        if folga > _TOL and f_proj > 0.65 * f_max and float(contexto.proposta_saude.infectados_est_total) > _TOL:
            verba_alim = min(saldo, minimo_alim + 0.15 * folga)

        aloc_alim = AlocacaoAlimentacao(verba_total=verba_alim, reserva_regional=None)
        folga_saude = max(0.0, saldo - verba_alim)

        if float(contexto.proposta_saude.pedido_total) <= _TOL or folga_saude <= _TOL:
            aloc_saude = AlocacaoSaude(
                verba_saude=np.zeros(len(self.cidade.regioes), dtype=float)
            )
        else:
            aloc_saude = self.planejador_alocacao._alocar_saude_priorizada(
                contexto, folga_saude, respeitar_piso_t_min=True
            )
            if aloc_saude.verba_total <= _TOL:
                aloc_saude = alocar_saude_proporcional(
                    self.cidade, contexto.proposta_saude.pedido, folga_saude
                )
        return aloc_alim, aloc_saude

    def _avaliar_trajetoria(
        self,
        passos: tuple[ResultadoPassoSimulacao, ...],
        state_referencia: CityState,
        horizonte_alvo: int,
    ) -> tuple[bool, bool, bool, float]:
        custos_passo: list[float] = []
        respeita_fome_todos = True
        derrota_algum = False

        for passo in passos:
            respeita_fome, _, custo_p = self.planejador_alocacao.calcular_custo_objetivo(
                passo, state_referencia
            )
            custos_passo.append(custo_p)
            if not respeita_fome:
                respeita_fome_todos = False
            if passo.derrota:
                derrota_algum = True

        custo_medio = float(np.mean(custos_passo))
        custo_final = float(custos_passo[-1])
        custo_trajetoria = 0.6 * custo_medio + 0.4 * custo_final

        # Penaliza derrotas precoces para preferir trajetórias que sobrevivem mais turnos
        if derrota_algum and horizonte_alvo > 0:
            turnos_faltando = max(0, horizonte_alvo - len(passos))
            custo_trajetoria += self.pesos.penalidade_derrota * (
                turnos_faltando / horizonte_alvo
            )

        viavel = respeita_fome_todos and (not derrota_algum)
        return respeita_fome_todos, derrota_algum, viavel, float(custo_trajetoria)

    def _simular_opcao(
        self,
        state: CityState,
        contexto: ContextoTurnoPrefeito,
        obra: EscolhaObra | None,
        *,
        horizonte_alvo: int,
        sec_alimentacao: SecretarioBase | None,
        sec_saude: SecretarioBase | None,
    ) -> AvaliacaoObraHorizonte:
        usa_simulador_padrao = (
            self.planejador_alocacao.simulador_passo is simular_passo_turno_padrao
        )
        incluir_real = contexto.state_real is not None

        # Turno 0: aplica construção candidata no clone e planeja a melhor alocação do turno
        if usa_simulador_padrao and sec_alimentacao is not None and sec_saude is not None:
            estado_pos_obra = state.clone()
            p = estado_pos_obra.params
            sec_alim_0 = sec_alimentacao.clonar(self.cidade, novos_params=p)
            sec_saude_0 = sec_saude.clonar(self.cidade, novos_params=p)
            if obra is not None:
                construir_instalacao(
                    estado_pos_obra,
                    self.cidade,
                    obra.tipo,
                    obra.regiao,
                    debitar_saldo=True,
                )
            ctx_0 = criar_contexto_turno(
                estado_pos_obra,
                self.cidade,
                contexto.proposta_alimentacao,
                contexto.proposta_saude,
                doses_aplicadas_anterior=contexto.doses_aplicadas_anterior,
                incluir_estado_real=incluir_real,
            )

            res_aloc_0 = self.planejador_alocacao.planejar_alocacao(
                estado_pos_obra,
                ctx_0,
                obra=None,
                sec_alimentacao=sec_alim_0,
                sec_saude=sec_saude_0,
            )
            melhor_0 = res_aloc_0.melhor
            melhor_perfil_0 = PerfilAlocacao(
                nome=melhor_0.perfil.nome,
                alocacao_alimentacao=melhor_0.perfil.alocacao_alimentacao,
                alocacao_saude=melhor_0.perfil.alocacao_saude,
                obra=obra,
            )
            melhor_av_0 = AvaliacaoPerfil(
                perfil=melhor_perfil_0,
                resultado=melhor_0.resultado,
                respeita_fome=melhor_0.respeita_fome,
                viavel=melhor_0.viavel,
                custo_objetivo=melhor_0.custo_objetivo,
            )

            # Reconstrói estado pós-turno 0 preservando os clones dos secretários para k >= 1
            estado_roll = estado_pos_obra
            passo_0 = _executar_passo_em_clone(
                estado_roll,
                self.cidade,
                melhor_perfil_0.alocacao_alimentacao,
                melhor_perfil_0.alocacao_saude,
                obra=None,
                sec_alim_c=sec_alim_0,
                sec_saude_c=sec_saude_0,
            )
            passos: list[ResultadoPassoSimulacao] = [passo_0]
            doses_ant = passo_0.doses_efetivas

            for _ in range(1, horizonte_alvo):
                if passos[-1].derrota or passos[-1].vitoria:
                    break
                ctx_k = self._montar_contexto_clone(
                    estado_roll,
                    sec_alim_0,
                    sec_saude_0,
                    forcar_atualizacao=False,
                    doses_anteriores=doses_ant,
                    incluir_estado_real=incluir_real,
                )
                if self.politica_horizonte == "completa":
                    res_k = self.planejador_alocacao.planejar_alocacao(
                        estado_roll,
                        ctx_k,
                        obra=None,
                        sec_alimentacao=sec_alim_0,
                        sec_saude=sec_saude_0,
                    )
                    aloc_a_k = res_k.melhor.perfil.alocacao_alimentacao
                    aloc_s_k = res_k.melhor.perfil.alocacao_saude
                else:
                    aloc_a_k, aloc_s_k = self._decidir_alocacao_rapida_futuro(
                        estado_roll, ctx_k
                    )

                passo_k = _executar_passo_em_clone(
                    estado_roll,
                    self.cidade,
                    aloc_a_k,
                    aloc_s_k,
                    obra=None,
                    sec_alim_c=sec_alim_0,
                    sec_saude_c=sec_saude_0,
                    doses_aplicadas_anterior=doses_ant,
                )
                passos.append(passo_k)
                doses_ant = passo_k.doses_efetivas
        else:
            # Caminho compatível com simuladores injetáveis ou ausência de secretários
            res_aloc_0 = self.planejador_alocacao.planejar_alocacao(
                state,
                contexto,
                obra=obra,
                sec_alimentacao=sec_alimentacao,
                sec_saude=sec_saude,
            )
            melhor_av_0 = res_aloc_0.melhor
            passos = [melhor_av_0.resultado]
            estado_roll = melhor_av_0.resultado.state
            sec_alim_k = (
                None
                if sec_alimentacao is None
                else sec_alimentacao.clonar(self.cidade, novos_params=estado_roll.params)
            )
            sec_saude_k = (
                None
                if sec_saude is None
                else sec_saude.clonar(self.cidade, novos_params=estado_roll.params)
            )

            for _ in range(1, horizonte_alvo):
                if passos[-1].derrota or passos[-1].vitoria:
                    break
                if sec_alim_k is not None and sec_saude_k is not None:
                    ctx_k = self._montar_contexto_clone(
                        estado_roll,
                        sec_alim_k,
                        sec_saude_k,
                        forcar_atualizacao=False,
                        doses_anteriores=passos[-1].doses_efetivas,
                        incluir_estado_real=incluir_real,
                    )
                    if self.politica_horizonte == "completa":
                        res_k = self.planejador_alocacao.planejar_alocacao(
                            estado_roll,
                            ctx_k,
                            obra=None,
                            sec_alimentacao=sec_alim_k,
                            sec_saude=sec_saude_k,
                        )
                        aloc_a_k = res_k.melhor.perfil.alocacao_alimentacao
                        aloc_s_k = res_k.melhor.perfil.alocacao_saude
                    else:
                        aloc_a_k, aloc_s_k = self._decidir_alocacao_rapida_futuro(
                            estado_roll, ctx_k
                        )
                else:
                    aloc_a_k = AlocacaoAlimentacao(verba_total=0.0, reserva_regional=None)
                    aloc_s_k = AlocacaoSaude(
                        verba_saude=np.zeros(len(self.cidade.regioes), dtype=float)
                    )

                passo_k = self.planejador_alocacao.simulador_passo(
                    estado_roll,
                    self.cidade,
                    aloc_a_k,
                    aloc_s_k,
                    obra=None,
                    sec_alimentacao=sec_alim_k,
                    sec_saude=sec_saude_k,
                )
                passos.append(passo_k)
                estado_roll = passo_k.state

        passos_t = tuple(passos)
        respeita_fome, derrota_h, viavel, custo_traj = self._avaliar_trajetoria(
            passos_t, state, horizonte_alvo
        )
        ultimo = passos_t[-1]
        return AvaliacaoObraHorizonte(
            obra=obra,
            melhor_alocacao_inicial=melhor_av_0,
            trajetoria=passos_t,
            respeita_fome=respeita_fome,
            derrota_no_horizonte=derrota_h,
            viavel=viavel,
            custo_trajetoria=custo_traj,
            infectados_finais=ultimo.infectados_totais,
            fome_media_final=ultimo.fome_media,
            saldo_final=ultimo.saldo_final,
        )

    def planejar(
        self,
        state: CityState,
        contexto: ContextoTurnoPrefeito,
        *,
        sec_alimentacao: SecretarioBase | None = None,
        sec_saude: SecretarioBase | None = None,
        horizonte: int | None = None,
    ) -> ResultadoPlanejamentoObras:
        """Avalia 'não construir' + obras viáveis ao longo de H turnos e escolhe a melhor."""
        h_solicitado = self.horizonte if horizonte is None else int(horizonte)
        if h_solicitado < 1:
            raise ValueError(f"horizonte deve ser >= 1, recebeu {h_solicitado}")
        turnos_restantes = max(1, int(state.params.turnos_max) - int(state.turno))
        horizonte_alvo = min(h_solicitado, turnos_restantes)

        opcoes = self.listar_opcoes_construcao(state, incluir_nao_construir=True)
        avaliacoes = [
            self._simular_opcao(
                state,
                contexto,
                obra,
                horizonte_alvo=horizonte_alvo,
                sec_alimentacao=sec_alimentacao,
                sec_saude=sec_saude,
            )
            for obra in opcoes
        ]

        def _chave_desempate_obra(av: AvaliacaoObraHorizonte) -> tuple[int, str, str]:
            if av.obra is None:
                return (0, "", "")
            return (1, av.obra.tipo, av.obra.regiao)

        viaveis = [av for av in avaliacoes if av.viavel]
        com_fome_ok = [av for av in avaliacoes if av.respeita_fome]

        if viaveis:
            melhor = min(
                viaveis, key=lambda av: (av.custo_trajetoria, _chave_desempate_obra(av))
            )
            usou_fallback = False
        elif com_fome_ok:
            melhor = min(
                com_fome_ok,
                key=lambda av: (av.custo_trajetoria, _chave_desempate_obra(av)),
            )
            usou_fallback = False
        else:
            melhor = min(
                avaliacoes,
                key=lambda av: (
                    av.fome_media_final,
                    av.infectados_finais,
                    av.custo_trajetoria,
                    _chave_desempate_obra(av),
                ),
            )
            usou_fallback = True

        return ResultadoPlanejamentoObras(
            melhor=melhor,
            avaliacoes=tuple(avaliacoes),
            horizonte_usado=horizonte_alvo,
            politica_horizonte=self.politica_horizonte,
            usou_fallback_fome=usou_fallback,
        )
