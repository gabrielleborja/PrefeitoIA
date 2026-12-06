from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Self

import numpy as np

from src.environment.cidade import Cidade
from src.environment.economia import ResultadoEconomia, passo_economia
from src.environment.fome import aplicar_entregas, passo_fome
from src.environment.instalacoes import (
    construir,
    opcoes_construcao_disponiveis,
)
from src.environment.notificacao import notificar, observacao_saude
from src.environment.saude import passo_saude
from src.environment.state import CityState
from src.environment.ambiente import LIMITE_ERRADICACAO

from .alimentacao import SecretarioAlimentacao
from .prefeito_base import (
    ContextoTurnoPrefeito,
    DecisaoPrefeito,
    EscolhaObra,
    PrefeitoBase,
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
from .saude import SecretarioSaude
from .secretario_base import SecretarioBase

PoliticaHorizonte = Literal["rapida", "completa"]

_TOL = 1e-9


@dataclass(frozen=True)
class PesosPlanejamento:
    peso_infectados: float = 10.0
    peso_fome: float = 2.5
    peso_caos: float = 1.5
    peso_caixa: float = 0.25
    penalidade_inviavel_fome: float = 1e3
    penalidade_derrota: float = 1e6


@dataclass(frozen=True)
class ResultadoPassoSimulacao:
    estado: CityState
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
    economia: ResultadoEconomia | None = None


@dataclass(frozen=True)
class PerfilAlocacao:
    nome: str
    alocacao_alimentacao: AlocacaoAlimentacao
    alocacao_saude: AlocacaoSaude
    obra: EscolhaObra | None = None


@dataclass(frozen=True)
class AvaliacaoPerfil:
    perfil: PerfilAlocacao
    resultado: ResultadoPassoSimulacao
    respeita_fome: bool
    viavel: bool
    custo_objetivo: float


@dataclass(frozen=True)
class ResultadoPlanejamentoAlocacao:
    melhor: AvaliacaoPerfil
    avaliacoes: tuple[AvaliacaoPerfil, ...]
    usou_fallback_fome: bool


@dataclass(frozen=True)
class AvaliacaoObraHorizonte:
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
    melhor: AvaliacaoObraHorizonte
    avaliacoes: tuple[AvaliacaoObraHorizonte, ...]
    horizonte_usado: int
    politica_horizonte: PoliticaHorizonte
    usou_fallback_fome: bool


def _garantir_observacao_secretarios(
    estado: CityState,
    cidade: Cidade,
    sec_alim: SecretarioBase | None,
    sec_saude: SecretarioBase | None,
    *,
    doses_aplicadas_anterior: np.ndarray | None = None,
) -> None:
    if sec_alim is not None:
        obs_atual = sec_alim.ultima_observacao
        if obs_atual is None or obs_atual.turno != estado.turno:
            sec_alim.observar(
                ObservacaoAlimentacao(
                    turno=int(estado.turno),
                    fome=estado.fome.copy(),
                    seguranca=estado.seguranca.copy(),
                    deposito=estado.deposito.copy(),
                )
            )

    if sec_saude is not None:
        obs_atual = sec_saude.ultima_observacao
        if obs_atual is None or obs_atual.turno != estado.turno:
            sec_saude.observar(
                observacao_saude(estado, cidade, doses_anteriores=doses_aplicadas_anterior)
            )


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
    """Avança 1 turno diretamente sobre estado e secretários já clonados."""
    p = estado.params

    if obra is not None:
        construir(estado, cidade, obra.tipo, obra.regiao)

    if sec_alim_c is None:
        sec_alim_c = SecretarioAlimentacao(cidade, p)
    if sec_saude_c is None:
        sec_saude_c = SecretarioSaude(cidade, p)

    _garantir_observacao_secretarios(
        estado, cidade, sec_alim_c, sec_saude_c, doses_aplicadas_anterior=doses_aplicadas_anterior
    )
    if sec_saude_c.ultima_proposta is None or sec_saude_c.ultima_proposta.turno != estado.turno:
        sec_saude_c.propor()

    res_alim = sec_alim_c.executar(alocacao_alimentacao)
    res_saude = sec_saude_c.executar(alocacao_saude)

    novos, doses_ef = passo_saude(estado, cidade, np.asarray(res_saude.doses, dtype=float))
    notificar(estado, cidade, novos)

    aplicar_entregas(estado, cidade, np.asarray(res_alim.cestas, dtype=float))
    passo_fome(estado, cidade)

    economia = passo_economia(
        estado,
        cidade,
        gasto_alimentacao=res_alim.gasto_total,
        gasto_saude=res_saude.gasto_total,
    )
    estado.turno += 1

    f_media = economia.fome_media
    i_total = economia.infectados_reais
    derrota_fome = f_media > float(p.fome_max) + _TOL
    derrota_doenca = i_total > float(p.infectados_max) + _TOL
    derrota_saldo = economia.saldo_final < -_TOL
    derrota = derrota_fome or derrota_doenca or derrota_saldo
    vitoria = (not derrota) and (i_total < LIMITE_ERRADICACAO)
    fim_tempo = (not derrota) and (not vitoria) and (estado.turno >= int(p.turnos_max))

    if derrota_fome:
        motivo = "fome"
    elif derrota_doenca:
        motivo = "infectados"
    elif derrota_saldo:
        motivo = "saldo"
    elif vitoria:
        motivo = "vitoria"
    elif fim_tempo:
        motivo = "tempo"
    else:
        motivo = None

    return ResultadoPassoSimulacao(
        estado=estado,
        fome_media=f_media,
        infectados_totais=i_total,
        caos=economia.caos,
        saldo_final=economia.saldo_final,
        derrota=derrota,
        vitoria=vitoria,
        motivo_termino=motivo,
        resultado_alimentacao=res_alim,
        resultado_saude=res_saude,
        doses_efetivas=doses_ef.copy(),
        economia=economia,
    )


def simular_passo_turno_padrao(
    estado: CityState,
    cidade: Cidade,
    alocacao_alimentacao: AlocacaoAlimentacao,
    alocacao_saude: AlocacaoSaude,
    *,
    obra: EscolhaObra | None = None,
    sec_alimentacao: SecretarioBase | None = None,
    sec_saude: SecretarioBase | None = None,
) -> ResultadoPassoSimulacao:
    """Simula 1 turno completo sobre clones isolados de estado e secretários."""
    estado_clone = estado.clone()
    p = estado_clone.params
    sec_alim_c = None if sec_alimentacao is None else sec_alimentacao.clonar(cidade, novos_params=p)
    sec_saude_c = None if sec_saude is None else sec_saude.clonar(cidade, novos_params=p)
    return _executar_passo_em_clone(
        estado_clone,
        cidade,
        alocacao_alimentacao,
        alocacao_saude,
        obra=obra,
        sec_alim_c=sec_alim_c,
        sec_saude_c=sec_saude_c,
    )


def _selecionar_melhor(
    avaliacoes: list[Any],
    chave_custo: Callable[[Any], tuple[Any, ...]],
    chave_fallback: Callable[[Any], tuple[Any, ...]],
) -> tuple[Any, bool]:
    viaveis = [av for av in avaliacoes if av.viavel]
    if viaveis:
        return min(viaveis, key=chave_custo), False
    com_fome_ok = [av for av in avaliacoes if av.respeita_fome]
    if com_fome_ok:
        return min(com_fome_ok, key=chave_custo), False
    return min(avaliacoes, key=chave_fallback), True


class PlanejadorAlocacao:
    """Seleciona a alocação de 1 turno avaliando perfis candidatos em clones."""

    def __init__(
        self,
        cidade: Cidade,
        *,
        simulador_passo: Callable[..., ResultadoPassoSimulacao] | None = None,
        pesos: PesosPlanejamento | None = None,
    ) -> None:
        self.cidade = cidade
        self.simulador_passo = simular_passo_turno_padrao if simulador_passo is None else simulador_passo
        self.pesos = PesosPlanejamento() if pesos is None else pesos

    def _fome_media_por_regiao(self, fome: np.ndarray) -> np.ndarray:
        n_regioes = len(self.cidade.regioes)
        medias = np.zeros(n_regioes, dtype=float)
        if fome.size != self.cidade.n:
            return medias
        for idx_reg in range(n_regioes):
            bairros_r = np.flatnonzero(self.cidade.regiao == idx_reg)
            pop_r = float(self.cidade.pop[bairros_r].sum())
            if pop_r > _TOL:
                medias[idx_reg] = float(np.dot(self.cidade.pop[bairros_r], fome[bairros_r]) / pop_r)
        return medias

    def _regiao_critica_fome_doenca(self, contexto: ContextoTurnoPrefeito) -> int | None:
        inf_reg = contexto.proposta_saude.infectados_est_reg
        if inf_reg.size != len(self.cidade.regioes):
            return None
        scores = self._fome_media_por_regiao(contexto.fome) * (1.0 + inf_reg)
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
        n_regioes = len(self.cidade.regioes)
        custo_obra = 0.0 if obra is None else max(0.0, float(obra.custo_estimado))
        saldo_livre = max(0.0, float(contexto.saldo) - custo_obra)
        minimo_alim = min(saldo_livre, max(0.0, float(contexto.proposta_alimentacao.custo_minimo)))
        folga_apos_min = max(0.0, saldo_livre - minimo_alim)
        regiao_critica = self._regiao_critica_fome_doenca(contexto)

        opcoes_alim: list[tuple[str, AlocacaoAlimentacao]] = [
            ("alim_min", AlocacaoAlimentacao(verba_total=minimo_alim, reserva_regional=None))
        ]
        if folga_apos_min > _TOL:
            for frac, tag in ((0.25, "alim_extra_25"), (0.50, "alim_extra_50")):
                opcoes_alim.append(
                    (tag, AlocacaoAlimentacao(verba_total=min(saldo_livre, minimo_alim + frac * folga_apos_min)))
                )
            if regiao_critica is not None:
                extra_res = 0.30 * folga_apos_min
                reserva = np.zeros(n_regioes, dtype=float)
                reserva[regiao_critica] = extra_res
                opcoes_alim.append(
                    (
                        f"alim_reserva_{self.cidade.regioes[regiao_critica]}",
                        AlocacaoAlimentacao(
                            verba_total=min(saldo_livre, minimo_alim + extra_res),
                            reserva_regional=reserva,
                        ),
                    )
                )

        pedidos_saude = contexto.proposta_saude.pedido
        perfis: list[PerfilAlocacao] = []
        vistos: set[tuple[Any, ...]] = set()

        for nome_a, aloc_a in opcoes_alim:
            folga_saude = max(0.0, saldo_livre - aloc_a.verba_total)
            opcoes_saude = (
                ("saude_prop", alocar_saude_proporcional(self.cidade, pedidos_saude, folga_saude)),
                ("saude_caixa_30", alocar_saude_proporcional(self.cidade, pedidos_saude, 0.70 * folga_saude)),
                ("saude_risco", self._alocar_saude_priorizada(contexto, folga_saude, respeitar_piso_t_min=False)),
                ("saude_tmin", self._alocar_saude_priorizada(contexto, folga_saude, respeitar_piso_t_min=True)),
            )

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
        self, resultado: ResultadoPassoSimulacao, estado_referencia: CityState
    ) -> tuple[bool, bool, float]:
        p = estado_referencia.params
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
        estado: CityState,
        contexto: ContextoTurnoPrefeito,
        *,
        obra: EscolhaObra | None = None,
        sec_alimentacao: SecretarioBase | None = None,
        sec_saude: SecretarioBase | None = None,
    ) -> ResultadoPlanejamentoAlocacao:
        perfis = self.gerar_perfis_candidatos(contexto, obra=obra)
        avaliacoes: list[AvaliacaoPerfil] = []

        for perfil in perfis:
            res = self.simulador_passo(
                estado,
                self.cidade,
                perfil.alocacao_alimentacao,
                perfil.alocacao_saude,
                obra=obra,
                sec_alimentacao=sec_alimentacao,
                sec_saude=sec_saude,
            )
            respeita_fome, viavel, custo_obj = self.calcular_custo_objetivo(res, estado)
            avaliacoes.append(
                AvaliacaoPerfil(
                    perfil=perfil,
                    resultado=res,
                    respeita_fome=respeita_fome,
                    viavel=viavel,
                    custo_objetivo=custo_obj,
                )
            )

        melhor, usou_fallback = _selecionar_melhor(
            avaliacoes,
            lambda av: (av.custo_objetivo, av.perfil.nome),
            lambda av: (av.resultado.fome_media, av.resultado.infectados_totais, av.custo_objetivo),
        )
        return ResultadoPlanejamentoAlocacao(
            melhor=melhor,
            avaliacoes=tuple(avaliacoes),
            usou_fallback_fome=usou_fallback,
        )


class PlanejadorObras:
    """Planeja construção de obras simulando um horizonte de H turnos."""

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
            raise ValueError(f"politica_horizonte inválida: {politica_horizonte!r}")
        self.cidade = cidade
        self.horizonte = int(horizonte)
        self.politica_horizonte: PoliticaHorizonte = politica_horizonte
        self.planejador_alocacao = (
            PlanejadorAlocacao(cidade, pesos=pesos)
            if planejador_alocacao is None
            else planejador_alocacao
        )
        self.pesos = self.planejador_alocacao.pesos if pesos is None else pesos

    def listar_opcoes_construcao(
        self, estado: CityState, *, incluir_nao_construir: bool = True
    ) -> list[EscolhaObra | None]:
        opcoes: list[EscolhaObra | None] = [None] if incluir_nao_construir else []
        for tipo, regiao, custo in opcoes_construcao_disponiveis(estado, self.cidade, apenas_com_saldo=True):
            opcoes.append(EscolhaObra(tipo=tipo, regiao=regiao, custo_estimado=custo))
        return opcoes

    def _montar_contexto_clone(
        self,
        estado: CityState,
        sec_alim: SecretarioBase,
        sec_saude: SecretarioBase,
        *,
        doses_anteriores: np.ndarray | None,
        incluir_estado_real: bool,
    ) -> ContextoTurnoPrefeito:
        _garantir_observacao_secretarios(
            estado, self.cidade, sec_alim, sec_saude, doses_aplicadas_anterior=doses_anteriores
        )
        return criar_contexto_turno(
            estado,
            self.cidade,
            sec_alim.propor(),
            sec_saude.propor(),
            doses_aplicadas_anterior=doses_anteriores,
            incluir_estado_real=incluir_estado_real,
        )

    def _decidir_alocacao_rapida_futuro(
        self, estado: CityState, contexto: ContextoTurnoPrefeito
    ) -> tuple[AlocacaoAlimentacao, AlocacaoSaude]:
        saldo = max(0.0, float(contexto.saldo))
        minimo_alim = min(saldo, max(0.0, float(contexto.proposta_alimentacao.custo_minimo)))
        folga = max(0.0, saldo - minimo_alim)

        verba_alim = minimo_alim
        f_proj = float(contexto.proposta_alimentacao.fome_media_projetada)
        f_max = max(float(estado.params.fome_max), 1e-6)
        if folga > _TOL and f_proj > 0.65 * f_max and float(contexto.proposta_saude.infectados_est_total) > _TOL:
            verba_alim = min(saldo, minimo_alim + 0.15 * folga)

        aloc_alim = AlocacaoAlimentacao(verba_total=verba_alim, reserva_regional=None)
        folga_saude = max(0.0, saldo - verba_alim)

        if float(contexto.proposta_saude.pedido_total) <= _TOL or folga_saude <= _TOL:
            aloc_saude = AlocacaoSaude(verba_saude=np.zeros(len(self.cidade.regioes), dtype=float))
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
        estado_referencia: CityState,
        horizonte_alvo: int,
    ) -> tuple[bool, bool, bool, float]:
        custos_passo: list[float] = []
        respeita_fome_todos = True
        derrota_algum = False

        for passo in passos:
            respeita_fome, _, custo_p = self.planejador_alocacao.calcular_custo_objetivo(
                passo, estado_referencia
            )
            custos_passo.append(custo_p)
            respeita_fome_todos = respeita_fome_todos and respeita_fome
            derrota_algum = derrota_algum or passo.derrota

        custo_trajetoria = 0.6 * float(np.mean(custos_passo)) + 0.4 * float(custos_passo[-1])
        if derrota_algum and horizonte_alvo > 0:
            turnos_faltando = max(0, horizonte_alvo - len(passos))
            custo_trajetoria += self.pesos.penalidade_derrota * (turnos_faltando / horizonte_alvo)

        return respeita_fome_todos, derrota_algum, (respeita_fome_todos and not derrota_algum), float(custo_trajetoria)

    def _simular_opcao(
        self,
        estado: CityState,
        contexto: ContextoTurnoPrefeito,
        obra: EscolhaObra | None,
        *,
        horizonte_alvo: int,
        sec_alimentacao: SecretarioBase | None,
        sec_saude: SecretarioBase | None,
    ) -> AvaliacaoObraHorizonte:
        usa_padrao = (
            self.planejador_alocacao.simulador_passo is simular_passo_turno_padrao
            and sec_alimentacao is not None
            and sec_saude is not None
        )
        incluir_real = contexto.estado_real is not None

        if usa_padrao:
            estado_roll = estado.clone()
            p = estado_roll.params
            sec_alim_k: SecretarioBase | None = sec_alimentacao.clonar(self.cidade, novos_params=p)
            sec_saude_k: SecretarioBase | None = sec_saude.clonar(self.cidade, novos_params=p)
            if obra is not None:
                construir(estado_roll, self.cidade, obra.tipo, obra.regiao)
            ctx_0 = criar_contexto_turno(
                estado_roll,
                self.cidade,
                contexto.proposta_alimentacao,
                contexto.proposta_saude,
                doses_aplicadas_anterior=contexto.doses_aplicadas_anterior,
                incluir_estado_real=incluir_real,
            )
            melhor_0 = self.planejador_alocacao.planejar_alocacao(
                estado_roll, ctx_0, obra=None, sec_alimentacao=sec_alim_k, sec_saude=sec_saude_k
            ).melhor
            perfil_0 = PerfilAlocacao(
                nome=melhor_0.perfil.nome,
                alocacao_alimentacao=melhor_0.perfil.alocacao_alimentacao,
                alocacao_saude=melhor_0.perfil.alocacao_saude,
                obra=obra,
            )
            melhor_av_0 = AvaliacaoPerfil(
                perfil=perfil_0,
                resultado=melhor_0.resultado,
                respeita_fome=melhor_0.respeita_fome,
                viavel=melhor_0.viavel,
                custo_objetivo=melhor_0.custo_objetivo,
            )
            passo_0 = _executar_passo_em_clone(
                estado_roll,
                self.cidade,
                perfil_0.alocacao_alimentacao,
                perfil_0.alocacao_saude,
                sec_alim_c=sec_alim_k,
                sec_saude_c=sec_saude_k,
            )
        else:
            melhor_av_0 = self.planejador_alocacao.planejar_alocacao(
                estado, contexto, obra=obra, sec_alimentacao=sec_alimentacao, sec_saude=sec_saude
            ).melhor
            passo_0 = melhor_av_0.resultado
            estado_roll = passo_0.estado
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

        passos = [passo_0]
        for _ in range(1, horizonte_alvo):
            if passos[-1].derrota or passos[-1].vitoria:
                break
            if sec_alim_k is not None and sec_saude_k is not None:
                ctx_k = self._montar_contexto_clone(
                    estado_roll,
                    sec_alim_k,
                    sec_saude_k,
                    doses_anteriores=passos[-1].doses_efetivas,
                    incluir_estado_real=incluir_real,
                )
                if self.politica_horizonte == "completa":
                    perfil_k = self.planejador_alocacao.planejar_alocacao(
                        estado_roll, ctx_k, sec_alimentacao=sec_alim_k, sec_saude=sec_saude_k
                    ).melhor.perfil
                    aloc_a_k, aloc_s_k = perfil_k.alocacao_alimentacao, perfil_k.alocacao_saude
                else:
                    aloc_a_k, aloc_s_k = self._decidir_alocacao_rapida_futuro(estado_roll, ctx_k)
            else:
                aloc_a_k = AlocacaoAlimentacao(verba_total=0.0, reserva_regional=None)
                aloc_s_k = AlocacaoSaude(verba_saude=np.zeros(len(self.cidade.regioes), dtype=float))

            if usa_padrao:
                passo_k = _executar_passo_em_clone(
                    estado_roll,
                    self.cidade,
                    aloc_a_k,
                    aloc_s_k,
                    sec_alim_c=sec_alim_k,
                    sec_saude_c=sec_saude_k,
                    doses_aplicadas_anterior=passos[-1].doses_efetivas,
                )
            else:
                passo_k = self.planejador_alocacao.simulador_passo(
                    estado_roll,
                    self.cidade,
                    aloc_a_k,
                    aloc_s_k,
                    obra=None,
                    sec_alimentacao=sec_alim_k,
                    sec_saude=sec_saude_k,
                )
                estado_roll = passo_k.estado
            passos.append(passo_k)

        passos_t = tuple(passos)
        respeita_fome, derrota_h, viavel, custo_traj = self._avaliar_trajetoria(
            passos_t, estado, horizonte_alvo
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
        estado: CityState,
        contexto: ContextoTurnoPrefeito,
        *,
        sec_alimentacao: SecretarioBase | None = None,
        sec_saude: SecretarioBase | None = None,
        horizonte: int | None = None,
    ) -> ResultadoPlanejamentoObras:
        h_solicitado = self.horizonte if horizonte is None else int(horizonte)
        if h_solicitado < 1:
            raise ValueError(f"horizonte deve ser >= 1, recebeu {h_solicitado}")
        turnos_restantes = max(1, int(estado.params.turnos_max) - int(estado.turno))
        horizonte_alvo = min(h_solicitado, turnos_restantes)

        opcoes = self.listar_opcoes_construcao(estado, incluir_nao_construir=True)
        avaliacoes = [
            self._simular_opcao(
                estado,
                contexto,
                obra,
                horizonte_alvo=horizonte_alvo,
                sec_alimentacao=sec_alimentacao,
                sec_saude=sec_saude,
            )
            for obra in opcoes
        ]

        def _desempate(av: AvaliacaoObraHorizonte) -> tuple[int, str, str]:
            return (0, "", "") if av.obra is None else (1, av.obra.tipo, av.obra.regiao)

        melhor, usou_fallback = _selecionar_melhor(
            avaliacoes,
            lambda av: (av.custo_trajetoria, _desempate(av)),
            lambda av: (av.fome_media_final, av.infectados_finais, av.custo_trajetoria, _desempate(av)),
        )
        return ResultadoPlanejamentoObras(
            melhor=melhor,
            avaliacoes=tuple(avaliacoes),
            horizonte_usado=horizonte_alvo,
            politica_horizonte=self.politica_horizonte,
            usou_fallback_fome=usou_fallback,
        )


class PrefeitoPlanejadorBase(PrefeitoBase):
    """Base comum para prefeitos com rollout (Oráculo e Nível 3)."""

    def __init__(
        self,
        cidade: Cidade,
        params: Any = None,
        *,
        horizonte: int = 6,
        politica_horizonte: PoliticaHorizonte = "rapida",
        pesos: PesosPlanejamento | None = None,
        planejador_obras: PlanejadorObras | None = None,
        sec_alimentacao: SecretarioBase | None = None,
        sec_saude: SecretarioBase | None = None,
    ) -> None:
        super().__init__(cidade, params)
        self.pesos = PesosPlanejamento() if pesos is None else pesos
        if planejador_obras is not None:
            self.planejador_obras = planejador_obras
        else:
            self.planejador_obras = PlanejadorObras(
                cidade,
                horizonte=horizonte,
                politica_horizonte=politica_horizonte,
                planejador_alocacao=PlanejadorAlocacao(cidade, pesos=self.pesos),
                pesos=self.pesos,
            )
        self._sec_alimentacao = sec_alimentacao
        self._sec_saude = sec_saude
        self._sec_alim_padrao: SecretarioAlimentacao | None = None
        self._sec_saude_padrao: SecretarioSaude | None = None
        self.ultimo_planejamento: ResultadoPlanejamentoObras | None = None

    @property
    def horizonte(self) -> int:
        return self.planejador_obras.horizonte

    def vincular_secretarios(
        self,
        sec_alimentacao: SecretarioBase | None,
        sec_saude: SecretarioBase | None,
    ) -> None:
        self._sec_alimentacao = sec_alimentacao
        self._sec_saude = sec_saude

    def _preparar_secretario_alimentacao(
        self, estado_ref: CityState, contexto: ContextoTurnoPrefeito
    ) -> SecretarioBase:
        if self._sec_alimentacao is not None:
            return self._sec_alimentacao
        if self._sec_alim_padrao is None:
            self._sec_alim_padrao = SecretarioAlimentacao(self.cidade, estado_ref.params)
        elif self._sec_alim_padrao.params != estado_ref.params:
            self._sec_alim_padrao = self._sec_alim_padrao.clonar(
                self.cidade, novos_params=estado_ref.params
            )
        sec = self._sec_alim_padrao
        sec.observar(
            ObservacaoAlimentacao(
                turno=int(estado_ref.turno),
                fome=estado_ref.fome.copy(),
                seguranca=estado_ref.seguranca.copy(),
                deposito=estado_ref.deposito.copy(),
            )
        )
        sec.ultima_proposta = contexto.proposta_alimentacao
        return sec

    def _obter_secretario_saude_padrao(self, params_ref: Any) -> SecretarioSaude:
        if self._sec_saude_padrao is None:
            self._sec_saude_padrao = SecretarioSaude(self.cidade, params_ref)
        elif self._sec_saude_padrao.params != params_ref:
            self._sec_saude_padrao = self._sec_saude_padrao.clonar(
                self.cidade, novos_params=params_ref
            )
        return self._sec_saude_padrao

    def _montar_decisao_planejada(
        self,
        contexto: ContextoTurnoPrefeito,
        res_obras: ResultadoPlanejamentoObras,
        extra_diag: dict[str, Any] | None = None,
    ) -> DecisaoPrefeito:
        melhor = res_obras.melhor
        perfil = melhor.melhor_alocacao_inicial.perfil
        obra = melhor.obra
        custo_obra = 0.0 if obra is None else max(0.0, float(obra.custo_estimado))
        verba_alim = float(perfil.alocacao_alimentacao.verba_total)
        verba_saude = float(perfil.alocacao_saude.verba_total)
        caixa = max(0.0, float(contexto.saldo) - custo_obra - verba_alim - verba_saude)

        diag: dict[str, Any] = {
            "estrategia": self.nome,
            "turno": contexto.turno,
            "horizonte_usado": res_obras.horizonte_usado,
            "custo_obra": custo_obra,
            "verba_alimentacao": verba_alim,
            "verba_saude": verba_saude,
            "caixa_preservado": caixa,
            "opcoes_obras_avaliadas": [
                {
                    "tipo": None if av.obra is None else av.obra.tipo,
                    "regiao": None if av.obra is None else av.obra.regiao,
                    "custo_trajetoria": av.custo_trajetoria,
                    "viavel": av.viavel,
                }
                for av in res_obras.avaliacoes
            ],
        }
        if extra_diag:
            diag.update(extra_diag)

        return DecisaoPrefeito(
            obra=obra,
            alocacao_alimentacao=perfil.alocacao_alimentacao,
            alocacao_saude=perfil.alocacao_saude,
            diagnostico=diag,
        )

    def _resetar_estado_interno(self) -> None:
        self.ultimo_planejamento = None
        self._sec_alim_padrao = None
        self._sec_saude_padrao = None

    def _clonar_estado_interno(self, origem: Self) -> None:
        self._sec_alimentacao = (
            None if origem._sec_alimentacao is None else origem._sec_alimentacao.clonar(self.cidade)
        )
        self._sec_saude = (
            None if origem._sec_saude is None else origem._sec_saude.clonar(self.cidade)
        )
        self._sec_alim_padrao = (
            None if origem._sec_alim_padrao is None else origem._sec_alim_padrao.clonar(self.cidade)
        )
        self._sec_saude_padrao = (
            None if origem._sec_saude_padrao is None else origem._sec_saude_padrao.clonar(self.cidade)
        )
        self.ultimo_planejamento = None
