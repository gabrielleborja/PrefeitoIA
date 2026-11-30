# motor de planejamento em clones: simulação de 1 turno, perfis candidatos e restrição de fome
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from src.environment.cidade import Cidade
from src.environment.fome import aplicar_entregas, dinamica_fome, fome_media
from src.environment.instalacoes import (
    construir_instalacao,
    custo_manutencao_turno,
    distancia_posto_mais_proximo,
    regioes_com_deposito,
    regioes_com_posto,
)
from src.environment.state import CityState

from .prefeito_base import (
    ContextoTurnoPrefeito,
    EscolhaObra,
    alocar_saude_proporcional,
)
from .propostas import (
    AlocacaoAlimentacao,
    AlocacaoSaude,
    ObservacaoAlimentacao,
    ObservacaoSaude,
    PropostaAlimentacao,
    PropostaSaude,
    ResultadoExecucaoAlimentacao,
    ResultadoExecucaoSaude,
)
from .secretario_base import SecretarioBase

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


def _calcular_p_notif_estado(state: CityState, cidade: Cidade) -> np.ndarray:
    p = state.params
    p_min = float(p.p_notif_min)
    p_max = float(p.p_notif_max)
    dist = distancia_posto_mais_proximo(state, cidade)

    if hasattr(p, "escala_dist"):
        escala = max(float(getattr(p, "escala_dist")), _TOL)
        dec = np.exp(-dist / escala)
    else:
        dec = np.exp(-float(p.decaimento_notif) * dist)

    p_notif = p_min + (p_max - p_min) * dec
    tem_posto_bairro = state.posto[cidade.regiao]
    return np.where(tem_posto_bairro, p_max, p_notif)


def _garantir_observacao_secretarios(
    state: CityState,
    cidade: Cidade,
    sec_alim: SecretarioBase | None,
    sec_saude: SecretarioBase | None,
    *,
    forcar_atualizacao: bool = False,
    doses_aplicadas_anterior: dict[str, float] | None = None,
) -> None:
    if sec_alim is not None:
        obs_atual = sec_alim.ultima_observacao
        if forcar_atualizacao or obs_atual is None or obs_atual.turno != state.turno:
            if forcar_atualizacao:
                sec_alim.ultima_proposta = None
            sec_alim.observar(
                ObservacaoAlimentacao(
                    turno=int(state.turno),
                    fome={b: float(state.fome[i]) for i, b in enumerate(cidade.ids)},
                    seguranca={
                        b: int(state.seguranca[i]) for i, b in enumerate(cidade.ids)
                    },
                    regioes_com_deposito=regioes_com_deposito(state, cidade),
                )
            )

    if sec_saude is not None:
        obs_atual = sec_saude.ultima_observacao
        if forcar_atualizacao or obs_atual is None or obs_atual.turno != state.turno:
            if forcar_atualizacao:
                sec_saude.ultima_proposta = None
            p_notif_arr = _calcular_p_notif_estado(state, cidade)
            sec_saude.observar(
                ObservacaoSaude(
                    turno=int(state.turno),
                    notificados={
                        b: float(state.notificados[i]) for i, b in enumerate(cidade.ids)
                    },
                    p_notif={
                        b: float(p_notif_arr[i]) for i, b in enumerate(cidade.ids)
                    },
                    regioes_com_posto=regioes_com_posto(state, cidade),
                    doses_aplicadas_anterior=doses_aplicadas_anterior,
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

    # Reserva por região seguida pelo restante nos bairros de maior fome ponderada
    verba_usada = 0.0
    for reg_nome, verba_reg in aloc.reserva_regional.items():
        if verba_reg <= _TOL or reg_nome not in cidade.regioes:
            continue
        idx_reg = list(cidade.regioes).index(reg_nome)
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
                float(cidade.pop[i]) * (max(float(state.fome[i]), 0.05) + (0.2 if state.seguranca[i] <= 1 else 0.0))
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

    for idx_reg, reg_nome in enumerate(cidade.regioes):
        verba_r = max(0.0, float(aloc.verba_saude.get(str(reg_nome), 0.0)))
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
    sec_alim_c = None if sec_alimentacao is None else sec_alimentacao.clonar(cidade)
    sec_saude_c = None if sec_saude is None else sec_saude.clonar(cidade)
    p = estado.params

    if obra is not None:
        construir_instalacao(estado, cidade, obra.tipo, obra.regiao, debitar_saldo=True)

    manutencao = custo_manutencao_turno(estado, cidade)

    _garantir_observacao_secretarios(
        estado,
        cidade,
        sec_alim_c,
        sec_saude_c,
        forcar_atualizacao=(obra is not None),
    )

    res_alim: ResultadoExecucaoAlimentacao | None = None
    res_saude: ResultadoExecucaoSaude | None = None

    if sec_alim_c is not None:
        res_alim = sec_alim_c.executar(alocacao_alimentacao)
        cestas = np.array(
            [float(res_alim.cestas.get(b, 0.0)) for b in cidade.ids], dtype=float
        )
        gasto_alim = float(res_alim.gasto_total)
    else:
        cestas, gasto_alim = _executar_alimentacao_fallback(
            estado, cidade, alocacao_alimentacao
        )

    if sec_saude_c is not None:
        res_saude = sec_saude_c.executar(alocacao_saude)
        doses = np.array(
            [float(res_saude.doses.get(b, 0.0)) for b in cidade.ids], dtype=float
        )
        gasto_saude = float(res_saude.gasto_total)
    else:
        doses, gasto_saude = _executar_saude_fallback(estado, cidade, alocacao_saude)

    # Passo 6: dinâmica determinística da fome
    renovou = aplicar_entregas(estado, cidade, cestas)
    dinamica_fome(estado, renovou=renovou)
    f_media = fome_media(estado, cidade)

    # Passo 7: contágio com fome e vizinhos, doses e fila de imunidade
    pop_segura = np.where(cidade.pop > _TOL, cidade.pop, 1.0)
    p_inf = np.where(cidade.pop > _TOL, np.clip(estado.I, 0.0, cidade.pop) / pop_segura, 0.0)
    pressao = p_inf + float(p.contagio_vizinhos) * (cidade.A @ p_inf)
    lambdas = float(p.beta0) * (1.0 + float(p.acoplamento_fome) * estado.fome) * pressao
    novos = np.minimum(estado.S, estado.S * np.clip(lambdas, 0.0, 1.0))

    doses_efetivas = np.minimum(estado.I, np.maximum(0.0, doses))
    t_imune = estado.imunes.shape[1] if estado.imunes.ndim == 2 else 0
    if t_imune > 0:
        expiram = estado.imunes[:, 0].copy()
        estado.imunes[:, :-1] = estado.imunes[:, 1:]
        estado.imunes[:, -1] = doses_efetivas
        estado.S = np.clip(estado.S - novos + expiram, 0.0, cidade.pop)
    else:
        estado.S = np.clip(estado.S - novos + doses_efetivas, 0.0, cidade.pop)
    estado.I = np.clip(estado.I - doses_efetivas + novos, 0.0, cidade.pop)

    # Passo 7b: notificação esperada do turno
    p_notif = _calcular_p_notif_estado(estado, cidade)
    estado.notificados = novos * p_notif

    # Passo 8: caos, arrecadação e atualização do saldo
    i_total = float(estado.I.sum())
    taxa_fome = f_media / max(float(p.fome_max), 1e-6)
    taxa_doenca = i_total / max(float(p.infectados_max), 1.0)
    caos = float(np.clip(float(p.peso_fome) * taxa_fome + float(p.peso_saude) * taxa_doenca, 0.0, 1.0))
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

    def _alocar_saude_priorizada(
        self,
        contexto: ContextoTurnoPrefeito,
        verba_disponivel: float,
        *,
        respeitar_piso_t_min: bool,
    ) -> AlocacaoSaude:
        verba_restante = max(0.0, float(verba_disponivel))
        regioes = [str(r) for r in self.cidade.regioes]
        aloc = {r: 0.0 for r in regioes}
        if verba_restante <= _TOL:
            return AlocacaoSaude(verba_saude=aloc)

        prop_saude = contexto.proposta_saude
        fome_por_regiao = self._fome_media_por_regiao(contexto.fome)

        # Prioriza regiões onde há maior carga de infectados e amplificação por fome
        def _chave_risco(reg: str) -> tuple[float, float, str]:
            inf_reg = float(prop_saude.infectados_est_reg.get(reg, 0.0))
            fome_reg = fome_por_regiao.get(reg, 0.0)
            return (-(inf_reg * (1.0 + fome_reg)), -float(prop_saude.pedido.get(reg, 0.0)), reg)

        for reg in sorted(regioes, key=_chave_risco):
            pedido_r = max(0.0, float(prop_saude.pedido.get(reg, 0.0)))
            t_min_r = max(0.0, float(prop_saude.transp_min.get(reg, 0.0)))
            if pedido_r <= _TOL or verba_restante <= _TOL:
                continue
            if respeitar_piso_t_min and verba_restante < t_min_r - _TOL:
                continue
            entrega = min(pedido_r, verba_restante)
            aloc[reg] = entrega
            verba_restante = max(0.0, verba_restante - entrega)

        return AlocacaoSaude(verba_saude=aloc)

    def _fome_media_por_regiao(self, fome: dict[str, float]) -> dict[str, float]:
        medias: dict[str, float] = {}
        for idx_reg, reg_nome in enumerate(self.cidade.regioes):
            bairros_r = np.flatnonzero(self.cidade.regiao == idx_reg)
            pop_r = float(self.cidade.pop[bairros_r].sum())
            if pop_r <= _TOL:
                medias[str(reg_nome)] = 0.0
                continue
            soma = sum(
                float(self.cidade.pop[i]) * float(fome.get(self.cidade.ids[i], 0.0))
                for i in bairros_r
            )
            medias[str(reg_nome)] = soma / pop_r
        return medias

    def _regiao_critica_fome_doenca(self, contexto: ContextoTurnoPrefeito) -> str | None:
        prop_saude = contexto.proposta_saude
        fome_reg = self._fome_media_por_regiao(contexto.fome)
        melhor_reg: str | None = None
        melhor_score = 0.0
        for reg_nome in self.cidade.regioes:
            reg = str(reg_nome)
            inf_r = float(prop_saude.infectados_est_reg.get(reg, 0.0))
            score = fome_reg.get(reg, 0.0) * (1.0 + inf_r)
            if score > melhor_score + _TOL:
                melhor_score = score
                melhor_reg = reg
        return melhor_reg

    def gerar_perfis_candidatos(
        self,
        contexto: ContextoTurnoPrefeito,
        *,
        obra: EscolhaObra | None = None,
    ) -> list[PerfilAlocacao]:
        """Gera um conjunto discreto e deduplicado de perfis factíveis no orçamento."""
        custo_obra = 0.0 if obra is None else max(0.0, float(obra.custo_estimado))
        saldo_livre = max(0.0, float(contexto.saldo) - custo_obra)
        minimo_alim = min(
            saldo_livre, max(0.0, float(contexto.proposta_alimentacao.custo_minimo))
        )
        folga_apos_min = max(0.0, saldo_livre - minimo_alim)
        regiao_critica = self._regiao_critica_fome_doenca(contexto)

        opcoes_alim: list[tuple[str, AlocacaoAlimentacao]] = [
            ("alim_min", AlocacaoAlimentacao(verba_total=minimo_alim, reserva_regional={}))
        ]

        if folga_apos_min > _TOL:
            for frac, tag in ((0.25, "alim_extra_25"), (0.50, "alim_extra_50")):
                verba_a = min(saldo_livre, minimo_alim + frac * folga_apos_min)
                opcoes_alim.append(
                    (tag, AlocacaoAlimentacao(verba_total=verba_a, reserva_regional={}))
                )
            if regiao_critica is not None:
                extra_res = 0.30 * folga_apos_min
                verba_a = min(saldo_livre, minimo_alim + extra_res)
                opcoes_alim.append(
                    (
                        f"alim_reserva_{regiao_critica}",
                        AlocacaoAlimentacao(
                            verba_total=verba_a,
                            reserva_regional={regiao_critica: extra_res},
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
                ("saude_caixa_30", alocar_saude_proporcional(self.cidade, pedidos_saude, 0.70 * folga_saude)),
                ("saude_risco", self._alocar_saude_priorizada(contexto, folga_saude, respeitar_piso_t_min=False)),
                ("saude_tmin", self._alocar_saude_priorizada(contexto, folga_saude, respeitar_piso_t_min=True)),
            ]

            for nome_s, aloc_s in opcoes_saude:
                chave = (
                    round(aloc_a.verba_total, 6),
                    tuple(sorted((k, round(v, 6)) for k, v in aloc_a.reserva_regional.items())),
                    tuple(sorted((k, round(v, 6)) for k, v in aloc_s.verba_saude.items())),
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
