import math

import networkx as nx
import numpy as np
import pytest

from src.agents import (
    ObservacaoAlimentacao,
    SecretarioAlimentacao,
    SecretarioSaude,
)
from src.agents.planejador import (
    PlanejadorAlocacao,
    PlanejadorObras,
    ResultadoPassoSimulacao,
    ResultadoPlanejamentoObras,
    simular_passo_turno_padrao,
)
from src.agents.prefeito_base import EscolhaObra, criar_contexto_turno
from src.agents.prefeito_reativo import PrefeitoReativo
from src.environment.cidade import montar_cidade
from src.environment.notificacao import calcular_p_notif, observacao_saude
from src.environment.state import CityState, estado_inicial
from src.utils import criar_rng
from tests.helpers import cidade_teste_real, params_reais


def _preparar_cenario_real(
    *,
    seed: int = 12,
    saldo: float = 50000.0,
    fome_inicial: list[float] | None = None,
    I_inicial: list[float] | None = None,
    **param_overrides,
):
    params = params_reais(**param_overrides)
    cidade = cidade_teste_real()
    state = estado_inicial(cidade, params, criar_rng(seed))
    state.saldo = float(saldo)
    state.turno = 1

    if fome_inicial is not None:
        state.fome = np.array(fome_inicial, dtype=float)
    if I_inicial is not None:
        state.I = np.array(I_inicial, dtype=float)
        state.S = np.maximum(0.0, cidade.pop - state.I)

    state.notificados = state.I * 0.5

    sec_alim = SecretarioAlimentacao(cidade, params)
    sec_saude = SecretarioSaude(cidade, params)

    obs_alim = ObservacaoAlimentacao(
        turno=state.turno,
        fome=state.fome.copy(),
        seguranca=state.seguranca.copy(),
        deposito=state.deposito.copy(),
    )
    obs_saude = observacao_saude(state, cidade)

    sec_alim.observar(obs_alim)
    sec_saude.observar(obs_saude)
    prop_alim = sec_alim.propor()
    prop_saude = sec_saude.propor()
    ctx = criar_contexto_turno(state, cidade, prop_alim, prop_saude)
    return cidade, state, sec_alim, sec_saude, ctx


def test_planejador_isola_estado_e_secretarios_originais():
    cidade, state, sec_alim, sec_saude, ctx = _preparar_cenario_real(
        saldo=35000.0,
        fome_inicial=[0.45, 0.35, 0.30],
        I_inicial=[400.0, 200.0, 100.0],
    )

    S_antes = state.S.copy()
    I_antes = state.I.copy()
    fome_antes = state.fome.copy()
    seg_antes = state.seguranca.copy()
    dep_antes = state.deposito.copy()
    saldo_antes = state.saldo
    turno_antes = state.turno
    inf_est_antes = sec_saude.infectados_est.copy()

    planejador = PlanejadorAlocacao(cidade)
    resultado = planejador.planejar_alocacao(
        state,
        ctx,
        obra=EscolhaObra(tipo="deposito", regiao="norte", custo_estimado=24000.0),
        sec_alimentacao=sec_alim,
        sec_saude=sec_saude,
    )

    assert len(resultado.avaliacoes) >= 1
    assert np.array_equal(state.S, S_antes)
    assert np.array_equal(state.I, I_antes)
    assert np.array_equal(state.fome, fome_antes)
    assert np.array_equal(state.seguranca, seg_antes)
    assert np.array_equal(state.deposito, dep_antes)
    assert state.saldo == pytest.approx(saldo_antes)
    assert state.turno == turno_antes
    assert sec_alim.ultimo_resultado is None
    assert sec_saude.ultimo_resultado is None
    assert np.allclose(sec_saude.infectados_est, inf_est_antes)


def test_perfis_candidatos_sao_factiveis_e_deduplicados():
    cidade, _, _, _, ctx = _preparar_cenario_real(
        saldo=40000.0,
        fome_inicial=[0.50, 0.40, 0.25],
        I_inicial=[300.0, 100.0, 500.0],
    )
    planejador = PlanejadorAlocacao(cidade)
    perfis = planejador.gerar_perfis_candidatos(ctx)

    assert len(perfis) >= 4
    chaves = set()
    for p in perfis:
        gasto = p.alocacao_alimentacao.verba_total + p.alocacao_saude.verba_total
        assert gasto <= ctx.saldo + 1e-9
        res = (
            ()
            if p.alocacao_alimentacao.reserva_regional is None
            else tuple(round(float(x), 6) for x in p.alocacao_alimentacao.reserva_regional)
        )
        chave = (
            round(p.alocacao_alimentacao.verba_total, 6),
            res,
            tuple(round(float(x), 6) for x in p.alocacao_saude.verba_saude),
        )
        assert chave not in chaves
        chaves.add(chave)


def test_planejador_respeita_restricao_rigida_de_fome_e_usa_fallback_quando_impossivel():
    cidade, state, sec_alim, sec_saude, ctx = _preparar_cenario_real(
        saldo=25000.0,
        fome_inicial=[0.55, 0.55, 0.55],
        I_inicial=[500.0, 200.0, 600.0],
        fome_max=0.40,
    )

    # Caso 1: existe caixa para manter fome <= fome_max
    planejador = PlanejadorAlocacao(cidade)
    res_viavel = planejador.planejar_alocacao(
        state, ctx, sec_alimentacao=sec_alim, sec_saude=sec_saude
    )
    assert not res_viavel.usou_fallback_fome
    assert res_viavel.melhor.respeita_fome
    assert res_viavel.melhor.resultado.fome_media <= 0.40 + 1e-9

    # Caso 2: caixa quase zerado torna impossível cumprir fome_max -> ativa fallback pela menor fome
    _, state_crit, sec_alim_c, sec_saude_c, ctx_crit = _preparar_cenario_real(
        saldo=200.0,
        fome_inicial=[0.70, 0.70, 0.70],
        I_inicial=[200.0, 100.0, 200.0],
        fome_max=0.20,
    )
    res_fallback = planejador.planejar_alocacao(
        state_crit, ctx_crit, sec_alimentacao=sec_alim_c, sec_saude=sec_saude_c
    )
    assert res_fallback.usou_fallback_fome
    menor_fome_possivel = min(av.resultado.fome_media for av in res_fallback.avaliacoes)
    assert res_fallback.melhor.resultado.fome_media == pytest.approx(menor_fome_possivel)


def test_planejador_supera_reativo_em_cenario_com_acoplamento_fome_e_t_min():
    cidade, state, sec_alim, sec_saude, ctx = _preparar_cenario_real(
        saldo=12000.0,
        fome_inicial=[0.55, 0.55, 0.15],
        I_inicial=[1200.0, 600.0, 150.0],
        beta0=0.35,
        acoplamento_fome=2.5,
        custo_km=8.0,
    )

    dec_reativo = PrefeitoReativo(cidade).decidir(ctx)
    res_reativo = simular_passo_turno_padrao(
        state,
        cidade,
        dec_reativo.alocacao_alimentacao,
        dec_reativo.alocacao_saude,
        sec_alimentacao=sec_alim,
        sec_saude=sec_saude,
    )

    planejador = PlanejadorAlocacao(cidade)
    res_plan = planejador.planejar_alocacao(
        state, ctx, sec_alimentacao=sec_alim, sec_saude=sec_saude
    )

    _, _, custo_reativo = planejador.calcular_custo_objetivo(res_reativo, state)
    assert res_plan.melhor.custo_objetivo <= custo_reativo + 1e-9
    assert (
        res_plan.melhor.resultado.infectados_totais
        <= res_reativo.infectados_totais + 1e-6
    )


def test_planejador_aceita_simulador_injetavel_e_filtra_por_fome():
    cidade, state, _, _, ctx = _preparar_cenario_real(
        saldo=15000.0,
        fome_inicial=[0.40, 0.30, 0.30],
        I_inicial=[100.0, 50.0, 50.0],
        fome_max=0.40,
    )
    chamadas = []

    def simulador_stub(
        st: CityState,
        cid,
        aloc_alim,
        aloc_saude,
        *,
        obra=None,
        sec_alimentacao=None,
        sec_saude=None,
    ) -> ResultadoPassoSimulacao:
        chamadas.append(aloc_alim.verba_total)
        f_media = 0.50 if aloc_alim.verba_total <= ctx.proposta_alimentacao.custo_minimo + 1.0 else 0.20
        inf_tot = 100.0 if f_media == 0.50 else 150.0
        st_clone = st.clone()
        st_clone.turno += 1
        return ResultadoPassoSimulacao(
            state=st_clone,
            fome_media=f_media,
            infectados_totais=inf_tot,
            caos=0.2,
            saldo_final=5000.0,
            derrota=(f_media > 0.40),
            vitoria=False,
        )

    planejador = PlanejadorAlocacao(cidade, simulador_passo=simulador_stub)
    resultado = planejador.planejar_alocacao(state, ctx)

    assert len(chamadas) == len(resultado.avaliacoes)
    assert resultado.melhor.respeita_fome
    assert resultado.melhor.resultado.fome_media == pytest.approx(0.20)
    assert not resultado.usou_fallback_fome


def _cidade_quatro_regioes():
    """Cidade com 4 regiões para validar enumeração das 9 opções (None + 8 obras)."""
    grafo = nx.Graph()
    coords = {
        "P": (0.0, 0.0, None, 0),
        "N1": (0.0, 100.0, "norte", 3000),
        "N2": (30.0, 120.0, "norte", 2000),
        "S1": (0.0, -100.0, "sul", 3000),
        "S2": (30.0, -120.0, "sul", 2000),
        "L1": (120.0, 0.0, "leste", 3000),
        "L2": (150.0, 20.0, "leste", 2000),
        "O1": (-120.0, 0.0, "oeste", 3000),
        "O2": (-150.0, 20.0, "oeste", 2000),
    }
    for no, (x, y, reg, pop) in coords.items():
        grafo.add_node(no, regiao=reg, pop=pop, pos=(x, y))
    arestas = [
        ("P", "N1"), ("N1", "N2"),
        ("P", "S1"), ("S1", "S2"),
        ("P", "L1"), ("L1", "L2"),
        ("P", "O1"), ("O1", "O2"),
    ]
    for u, v in arestas:
        pos_u, pos_v = grafo.nodes[u]["pos"], grafo.nodes[v]["pos"]
        grafo.add_edge(u, v, weight=math.hypot(pos_u[0] - pos_v[0], pos_u[1] - pos_v[1]))
    return montar_cidade(grafo)


def _cidade_regiao_distante_epidemia():
    """Cidade com região próxima e região distante com surto ativo."""
    grafo = nx.Graph()
    coords = {
        "P": (0.0, 0.0, None, 0),
        "C1": (20.0, 0.0, "centro", 4000),
        "D1": (350.0, 0.0, "distante", 2500),
        "D2": (370.0, 0.0, "distante", 2500),
    }
    for no, (x, y, reg, pop) in coords.items():
        grafo.add_node(no, regiao=reg, pop=pop, pos=(x, y))
    for u, v in [("P", "C1"), ("P", "D1"), ("D1", "D2")]:
        pos_u, pos_v = grafo.nodes[u]["pos"], grafo.nodes[v]["pos"]
        grafo.add_edge(u, v, weight=math.hypot(pos_u[0] - pos_v[0], pos_u[1] - pos_v[1]))
    return montar_cidade(grafo)


def test_planejador_obras_enumera_9_opcoes_e_isola_estado():
    cidade = _cidade_quatro_regioes()
    params = params_reais(saldo_inicial=40000.0)
    state = estado_inicial(cidade, params, criar_rng(5))
    state.turno = 1
    state.I[:] = 100.0
    state.S = cidade.pop - state.I
    state.notificados = state.I * 0.4

    sec_alim = SecretarioAlimentacao(cidade, params)
    sec_saude = SecretarioSaude(cidade, params)
    sec_alim.observar(
        ObservacaoAlimentacao(
            turno=1,
            fome=state.fome.copy(),
            seguranca=state.seguranca.copy(),
            deposito=state.deposito.copy(),
        )
    )
    sec_saude.observar(observacao_saude(state, cidade))
    ctx = criar_contexto_turno(
        state, cidade, sec_alim.propor(), sec_saude.propor(), incluir_estado_real=True
    )

    plan_obras = PlanejadorObras(cidade, horizonte=3)
    opcoes = plan_obras.listar_opcoes_construcao(state)
    assert len(opcoes) == 9  # None + 4 depósitos + 4 postos
    assert opcoes[0] is None

    S_antes = state.S.copy()
    I_antes = state.I.copy()
    saldo_antes = state.saldo

    res = plan_obras.planejar(state, ctx, sec_alimentacao=sec_alim, sec_saude=sec_saude)
    assert isinstance(res, ResultadoPlanejamentoObras)
    assert len(res.avaliacoes) == 9
    assert res.horizonte_usado == 3
    assert np.array_equal(state.S, S_antes)
    assert np.array_equal(state.I, I_antes)
    assert state.saldo == pytest.approx(saldo_antes)
    assert sec_alim.ultimo_resultado is None
    assert sec_saude.ultimo_resultado is None

    custo_obra = 0.0 if res.melhor.obra is None else res.melhor.obra.custo_estimado
    aloc_0 = res.melhor.melhor_alocacao_inicial.perfil
    gasto_total = (
        custo_obra
        + aloc_0.alocacao_alimentacao.verba_total
        + aloc_0.alocacao_saude.verba_total
    )
    assert gasto_total <= state.saldo + 1e-9


def test_planejador_obras_enxerga_posto_em_horizonte_para_conter_epidemia():
    cidade = _cidade_regiao_distante_epidemia()
    params = params_reais(
        saldo_inicial=12000.0,
        arrecadacao_base=3000.0,
        beta0=0.45,
        acoplamento_fome=0.5,
        custo_km=20.0,
        preco_med=5.0,
        base_obra=6000.0,
        obra_por_hab=0.4,
        base_manut=100.0,
        manut_por_hab=0.01,
        infectados_max=3000.0,
    )
    state = estado_inicial(cidade, params, criar_rng(9))
    state.turno = 1
    state.fome = np.array([0.05, 0.05, 0.05])
    state.seguranca = np.array([6, 6, 6], dtype=int)
    state.I = np.array([0.0, 220.0, 220.0])  # surto concentrado na região distante
    state.S = cidade.pop - state.I
    state.notificados = state.I * calcular_p_notif(state, cidade)

    sec_alim = SecretarioAlimentacao(cidade, params)
    sec_saude = SecretarioSaude(cidade, params)
    sec_alim.observar(
        ObservacaoAlimentacao(
            turno=1,
            fome=state.fome.copy(),
            seguranca=state.seguranca.copy(),
            deposito=state.deposito.copy(),
        )
    )
    sec_saude.observar(observacao_saude(state, cidade))
    ctx = criar_contexto_turno(
        state, cidade, sec_alim.propor(), sec_saude.propor(), incluir_estado_real=True
    )

    plan_obras = PlanejadorObras(cidade, horizonte=6)
    res = plan_obras.planejar(state, ctx, sec_alimentacao=sec_alim, sec_saude=sec_saude)

    assert res.melhor.obra is not None
    assert res.melhor.obra.tipo == "posto"
    assert res.melhor.obra.regiao == "distante"

    av_sem_obra = next(av for av in res.avaliacoes if av.obra is None)
    assert res.melhor.custo_trajetoria < av_sem_obra.custo_trajetoria
    assert res.melhor.infectados_finais < av_sem_obra.infectados_finais


def test_planejador_obras_nao_constroi_perto_do_fim_ou_sem_caixa():
    cidade = cidade_teste_real()
    params = params_reais(turnos_max=52)
    state = estado_inicial(cidade, params, criar_rng(3))
    state.turno = 50
    state.saldo = 40000.0
    state.fome = np.array([0.10, 0.10, 0.10])
    state.seguranca = np.array([3, 3, 3], dtype=int)
    state.I = np.array([10.0, 0.0, 0.0])
    state.S = cidade.pop - state.I
    state.notificados = state.I * 0.5

    sec_alim = SecretarioAlimentacao(cidade, params)
    sec_saude = SecretarioSaude(cidade, params)
    sec_alim.observar(
        ObservacaoAlimentacao(
            turno=50,
            fome=state.fome.copy(),
            seguranca=state.seguranca.copy(),
            deposito=state.deposito.copy(),
        )
    )
    sec_saude.observar(observacao_saude(state, cidade))
    ctx = criar_contexto_turno(
        state, cidade, sec_alim.propor(), sec_saude.propor(), incluir_estado_real=True
    )

    plan_obras = PlanejadorObras(cidade, horizonte=6)
    res_fim = plan_obras.planejar(state, ctx, sec_alimentacao=sec_alim, sec_saude=sec_saude)
    assert res_fim.horizonte_usado == 2
    assert res_fim.melhor.obra is None

    # Sem caixa suficiente para qualquer obra: avalia apenas 'não construir'
    state.turno = 5
    state.saldo = 5000.0
    sec_alim.observar(
        ObservacaoAlimentacao(
            turno=5,
            fome=state.fome.copy(),
            seguranca=state.seguranca.copy(),
            deposito=state.deposito.copy(),
        )
    )
    sec_saude.observar(observacao_saude(state, cidade))
    ctx_pobre = criar_contexto_turno(
        state, cidade, sec_alim.propor(), sec_saude.propor(), incluir_estado_real=True
    )
    res_pobre = plan_obras.planejar(
        state, ctx_pobre, sec_alimentacao=sec_alim, sec_saude=sec_saude
    )
    assert len(res_pobre.avaliacoes) == 1
    assert res_pobre.melhor.obra is None


def test_planejador_obras_politica_completa_e_validacoes():
    cidade = cidade_teste_real()
    with pytest.raises(ValueError):
        PlanejadorObras(cidade, horizonte=0)
    with pytest.raises(ValueError):
        PlanejadorObras(cidade, politica_horizonte="invalida")  # type: ignore[arg-type]

    _, state, sec_alim, sec_saude, ctx = _preparar_cenario_real(
        saldo=35000.0,
        fome_inicial=[0.20, 0.20, 0.20],
        I_inicial=[150.0, 80.0, 40.0],
    )
    plan_comp = PlanejadorObras(cidade, horizonte=2, politica_horizonte="completa")
    res = plan_comp.planejar(state, ctx, sec_alimentacao=sec_alim, sec_saude=sec_saude)
    assert res.politica_horizonte == "completa"
    assert res.horizonte_usado == 2
    assert len(res.melhor.trajetoria) == 2

