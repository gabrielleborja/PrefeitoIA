import math

import networkx as nx
import numpy as np
import pytest

from src.agents import (
    AlocacaoAlimentacao,
    AlocacaoSaude,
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
from src.environment.fome import fome_media
from src.environment.notificacao import calcular_p_notif, observacao_saude
from src.environment.saude import passo_saude
from src.environment.state import CityState, estado_inicial
from src.utils import criar_rng
from tests.helpers import cidade_teste_real, params_reais


def _observar_e_criar_ctx(
    estado: CityState,
    cidade,
    sec_alim: SecretarioAlimentacao,
    sec_saude: SecretarioSaude,
    *,
    incluir_estado_real: bool = False,
):
    sec_alim.observar(
        ObservacaoAlimentacao(
            turno=estado.turno,
            fome=estado.fome.copy(),
            seguranca=estado.seguranca.copy(),
            deposito=estado.deposito.copy(),
        )
    )
    sec_saude.observar(observacao_saude(estado, cidade))
    return criar_contexto_turno(
        estado,
        cidade,
        sec_alim.propor(),
        sec_saude.propor(),
        incluir_estado_real=incluir_estado_real,
    )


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
    estado = estado_inicial(cidade, params, criar_rng(seed))
    estado.saldo = float(saldo)
    estado.turno = 1

    if fome_inicial is not None:
        estado.fome = np.array(fome_inicial, dtype=float)
    if I_inicial is not None:
        estado.I = np.array(I_inicial, dtype=float)
        estado.S = np.maximum(0.0, cidade.pop - estado.I)
    estado.notificados = estado.I * 0.5

    sec_alim = SecretarioAlimentacao(cidade, params)
    sec_saude = SecretarioSaude(cidade, params)
    ctx = _observar_e_criar_ctx(estado, cidade, sec_alim, sec_saude)
    return cidade, estado, sec_alim, sec_saude, ctx


def test_planejador_isola_estado_e_secretarios_originais():
    cidade, estado, sec_alim, sec_saude, ctx = _preparar_cenario_real(
        saldo=35000.0,
        fome_inicial=[0.45, 0.35, 0.30],
        I_inicial=[400.0, 200.0, 100.0],
    )

    S_antes, I_antes = estado.S.copy(), estado.I.copy()
    fome_antes, seg_antes = estado.fome.copy(), estado.seguranca.copy()
    dep_antes = estado.deposito.copy()
    saldo_antes, turno_antes = estado.saldo, estado.turno
    inf_est_antes = sec_saude.infectados_est.copy()

    resultado = PlanejadorAlocacao(cidade).planejar_alocacao(
        estado,
        ctx,
        obra=EscolhaObra(tipo="deposito", regiao="norte", custo_estimado=24000.0),
        sec_alimentacao=sec_alim,
        sec_saude=sec_saude,
    )

    assert len(resultado.avaliacoes) >= 1
    assert np.array_equal(estado.S, S_antes)
    assert np.array_equal(estado.I, I_antes)
    assert np.array_equal(estado.fome, fome_antes)
    assert np.array_equal(estado.seguranca, seg_antes)
    assert np.array_equal(estado.deposito, dep_antes)
    assert estado.saldo == pytest.approx(saldo_antes)
    assert estado.turno == turno_antes
    assert sec_alim.ultimo_resultado is None
    assert sec_saude.ultimo_resultado is None
    assert np.allclose(sec_saude.infectados_est, inf_est_antes)


def test_perfis_candidatos_sao_factiveis_e_deduplicados():
    cidade, _, _, _, ctx = _preparar_cenario_real(
        saldo=40000.0,
        fome_inicial=[0.50, 0.40, 0.25],
        I_inicial=[300.0, 100.0, 500.0],
    )
    perfis = PlanejadorAlocacao(cidade).gerar_perfis_candidatos(ctx)

    assert len(perfis) >= 4
    chaves = set()
    for p in perfis:
        assert p.alocacao_alimentacao.verba_total + p.alocacao_saude.verba_total <= ctx.saldo + 1e-9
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
    cidade, estado, sec_alim, sec_saude, ctx = _preparar_cenario_real(
        saldo=25000.0,
        fome_inicial=[0.55, 0.55, 0.55],
        I_inicial=[500.0, 200.0, 600.0],
        fome_max=0.40,
    )

    planejador = PlanejadorAlocacao(cidade)
    res_viavel = planejador.planejar_alocacao(
        estado, ctx, sec_alimentacao=sec_alim, sec_saude=sec_saude
    )
    assert not res_viavel.usou_fallback_fome
    assert res_viavel.melhor.respeita_fome
    assert res_viavel.melhor.resultado.fome_media <= 0.40 + 1e-9

    # Caixa insuficiente força fallback pela menor fome possível
    _, estado_crit, sec_alim_c, sec_saude_c, ctx_crit = _preparar_cenario_real(
        saldo=200.0,
        fome_inicial=[0.70, 0.70, 0.70],
        I_inicial=[200.0, 100.0, 200.0],
        fome_max=0.20,
    )
    res_fallback = planejador.planejar_alocacao(
        estado_crit, ctx_crit, sec_alimentacao=sec_alim_c, sec_saude=sec_saude_c
    )
    assert res_fallback.usou_fallback_fome
    menor_fome = min(av.resultado.fome_media for av in res_fallback.avaliacoes)
    assert res_fallback.melhor.resultado.fome_media == pytest.approx(menor_fome)


def test_planejador_supera_reativo_em_cenario_com_acoplamento_fome_e_t_min():
    # 1) Acoplamento fome -> doença: reduz custo objetivo e caos no 1º turno e reduz contágio em horizonte >= 2
    cidade, estado, sec_alim, sec_saude, ctx = _preparar_cenario_real(
        saldo=12000.0,
        fome_inicial=[0.55, 0.55, 0.15],
        I_inicial=[1200.0, 600.0, 150.0],
        beta0=0.35,
        acoplamento_fome=2.5,
        custo_km=8.0,
    )

    dec_reativo = PrefeitoReativo(cidade).decidir(ctx)
    res_reativo = simular_passo_turno_padrao(
        estado,
        cidade,
        dec_reativo.alocacao_alimentacao,
        dec_reativo.alocacao_saude,
        sec_alimentacao=sec_alim,
        sec_saude=sec_saude,
    )

    planejador = PlanejadorAlocacao(cidade)
    res_plan = planejador.planejar_alocacao(
        estado, ctx, sec_alimentacao=sec_alim, sec_saude=sec_saude
    )

    _, _, custo_reativo = planejador.calcular_custo_objetivo(res_reativo, estado)
    assert res_plan.melhor.custo_objetivo <= custo_reativo + 1e-9
    assert res_plan.melhor.resultado.caos <= res_reativo.caos + 1e-9

    # 2) Gargalo de T_min em 1 turno: divisão proporcional falha T_min; planejador concentra e trata
    cidade_t, estado_t, sec_a_t, sec_s_t, ctx_t = _preparar_cenario_real(
        saldo=1500.0,
        fome_inicial=[0.20, 0.20, 0.20],
        I_inicial=[300.0, 0.0, 300.0],
        custo_km=8.0,
    )
    dec_reat_t = PrefeitoReativo(cidade_t).decidir(ctx_t)
    res_reat_t = simular_passo_turno_padrao(
        estado_t,
        cidade_t,
        dec_reat_t.alocacao_alimentacao,
        dec_reat_t.alocacao_saude,
        sec_alimentacao=sec_a_t,
        sec_saude=sec_s_t,
    )
    plan_t = PlanejadorAlocacao(cidade_t)
    res_plan_t = plan_t.planejar_alocacao(
        estado_t, ctx_t, sec_alimentacao=sec_a_t, sec_saude=sec_s_t
    )
    _, _, custo_reat_t = plan_t.calcular_custo_objetivo(res_reat_t, estado_t)
    assert res_plan_t.melhor.custo_objetivo < custo_reat_t
    assert res_plan_t.melhor.resultado.infectados_totais < res_reat_t.infectados_totais


def test_planejador_aceita_simulador_injetavel_e_filtra_por_fome():
    cidade, estado, _, _, ctx = _preparar_cenario_real(
        saldo=15000.0,
        fome_inicial=[0.40, 0.30, 0.30],
        I_inicial=[100.0, 50.0, 50.0],
        fome_max=0.40,
    )
    chamadas = []

    def simulador_stub(
        estado_stub: CityState,
        cidade_stub,
        aloc_alim,
        aloc_saude,
        *,
        obra=None,
        sec_alimentacao=None,
        sec_saude=None,
    ) -> ResultadoPassoSimulacao:
        del cidade_stub, obra, sec_alimentacao, sec_saude
        chamadas.append(aloc_alim.verba_total)
        f_media = 0.50 if aloc_alim.verba_total <= ctx.proposta_alimentacao.custo_minimo + 1.0 else 0.20
        inf_tot = 100.0 if f_media == 0.50 else 150.0
        estado_clone = estado_stub.clone()
        estado_clone.turno += 1
        return ResultadoPassoSimulacao(
            estado=estado_clone,
            fome_media=f_media,
            infectados_totais=inf_tot,
            caos=0.2,
            saldo_final=5000.0,
            derrota=(f_media > 0.40),
            vitoria=False,
        )

    resultado = PlanejadorAlocacao(cidade, simulador_passo=simulador_stub).planejar_alocacao(estado, ctx)
    assert len(chamadas) == len(resultado.avaliacoes)
    assert resultado.melhor.respeita_fome
    assert resultado.melhor.resultado.fome_media == pytest.approx(0.20)
    assert not resultado.usou_fallback_fome


def _montar_cidade_coords(coords: dict[str, tuple[float, float, str | None, int]], arestas: list[tuple[str, str]]):
    grafo = nx.Graph()
    for no, (x, y, reg, pop) in coords.items():
        grafo.add_node(no, regiao=reg, pop=pop, pos=(x, y))
    for u, v in arestas:
        px, py = grafo.nodes[u]["pos"], grafo.nodes[v]["pos"]
        grafo.add_edge(u, v, weight=math.hypot(px[0] - py[0], px[1] - py[1]))
    return montar_cidade(grafo)


def _cidade_quatro_regioes():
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
    arestas = [
        ("P", "N1"), ("N1", "N2"),
        ("P", "S1"), ("S1", "S2"),
        ("P", "L1"), ("L1", "L2"),
        ("P", "O1"), ("O1", "O2"),
    ]
    return _montar_cidade_coords(coords, arestas)


def _cidade_regiao_distante_epidemia():
    coords = {
        "P": (0.0, 0.0, None, 0),
        "C1": (20.0, 0.0, "centro", 4000),
        "D1": (350.0, 0.0, "distante", 2500),
        "D2": (370.0, 0.0, "distante", 2500),
    }
    return _montar_cidade_coords(coords, [("P", "C1"), ("P", "D1"), ("D1", "D2")])


def test_planejador_obras_enumera_9_opcoes_e_isola_estado():
    cidade = _cidade_quatro_regioes()
    params = params_reais(saldo_inicial=40000.0)
    estado = estado_inicial(cidade, params, criar_rng(5))
    estado.turno = 1
    estado.I[:] = 100.0
    estado.S = cidade.pop - estado.I
    estado.notificados = estado.I * 0.4

    sec_alim = SecretarioAlimentacao(cidade, params)
    sec_saude = SecretarioSaude(cidade, params)
    ctx = _observar_e_criar_ctx(estado, cidade, sec_alim, sec_saude, incluir_estado_real=True)

    plan_obras = PlanejadorObras(cidade, horizonte=3)
    opcoes = plan_obras.listar_opcoes_construcao(estado)
    assert len(opcoes) == 9
    assert opcoes[0] is None

    S_antes, I_antes, saldo_antes = estado.S.copy(), estado.I.copy(), estado.saldo
    res = plan_obras.planejar(estado, ctx, sec_alimentacao=sec_alim, sec_saude=sec_saude)
    assert isinstance(res, ResultadoPlanejamentoObras)
    assert len(res.avaliacoes) == 9
    assert res.horizonte_usado == 3
    assert np.array_equal(estado.S, S_antes)
    assert np.array_equal(estado.I, I_antes)
    assert estado.saldo == pytest.approx(saldo_antes)
    assert sec_alim.ultimo_resultado is None
    assert sec_saude.ultimo_resultado is None

    custo_obra = 0.0 if res.melhor.obra is None else res.melhor.obra.custo_estimado
    aloc_0 = res.melhor.melhor_alocacao_inicial.perfil
    gasto_total = custo_obra + aloc_0.alocacao_alimentacao.verba_total + aloc_0.alocacao_saude.verba_total
    assert gasto_total <= estado.saldo + 1e-9


def test_planejador_obras_enxerga_posto_em_horizonte_para_conter_epidemia():
    cidade = _cidade_regiao_distante_epidemia()
    params = params_reais(
        saldo_inicial=12000.0,
        arrecadacao_base=3000.0,
        beta0=0.45,
        acoplamento_fome=0.5,
        custo_km=40.0,
        preco_med=5.0,
        base_obra=6000.0,
        obra_por_hab=0.4,
        base_manut=100.0,
        manut_por_hab=0.01,
        infectados_max=3000.0,
    )
    estado = estado_inicial(cidade, params, criar_rng(9))
    estado.turno = 1
    estado.fome = np.array([0.05, 0.05, 0.05])
    estado.seguranca = np.array([6, 6, 6], dtype=int)
    estado.I = np.array([0.0, 220.0, 220.0])
    estado.S = cidade.pop - estado.I
    estado.notificados = estado.I * calcular_p_notif(estado, cidade)

    sec_alim = SecretarioAlimentacao(cidade, params)
    sec_saude = SecretarioSaude(cidade, params)
    ctx = _observar_e_criar_ctx(estado, cidade, sec_alim, sec_saude, incluir_estado_real=True)

    res = PlanejadorObras(cidade, horizonte=6).planejar(
        estado, ctx, sec_alimentacao=sec_alim, sec_saude=sec_saude
    )
    assert res.melhor.obra is not None
    assert res.melhor.obra.tipo == "posto"
    assert res.melhor.obra.regiao == "distante"

    av_sem_obra = next(av for av in res.avaliacoes if av.obra is None)
    assert res.melhor.custo_trajetoria < av_sem_obra.custo_trajetoria
    assert res.melhor.infectados_finais < av_sem_obra.infectados_finais


def test_planejador_obras_nao_constroi_perto_do_fim_ou_sem_caixa():
    cidade = cidade_teste_real()
    params = params_reais(turnos_max=52)
    estado = estado_inicial(cidade, params, criar_rng(3))
    estado.turno = 50
    estado.saldo = 40000.0
    estado.fome = np.array([0.10, 0.10, 0.10])
    estado.seguranca = np.array([3, 3, 3], dtype=int)
    estado.I = np.array([10.0, 0.0, 0.0])
    estado.S = cidade.pop - estado.I
    estado.notificados = estado.I * 0.5

    sec_alim = SecretarioAlimentacao(cidade, params)
    sec_saude = SecretarioSaude(cidade, params)
    ctx = _observar_e_criar_ctx(estado, cidade, sec_alim, sec_saude, incluir_estado_real=True)

    plan_obras = PlanejadorObras(cidade, horizonte=6)
    res_fim = plan_obras.planejar(estado, ctx, sec_alimentacao=sec_alim, sec_saude=sec_saude)
    assert res_fim.horizonte_usado == 2
    assert res_fim.melhor.obra is None

    estado.turno = 5
    estado.saldo = 5000.0
    ctx_pobre = _observar_e_criar_ctx(estado, cidade, sec_alim, sec_saude, incluir_estado_real=True)
    res_pobre = plan_obras.planejar(estado, ctx_pobre, sec_alimentacao=sec_alim, sec_saude=sec_saude)
    assert len(res_pobre.avaliacoes) == 1
    assert res_pobre.melhor.obra is None


def test_planejador_obras_politica_completa_e_validacoes():
    cidade = cidade_teste_real()
    with pytest.raises(ValueError):
        PlanejadorObras(cidade, horizonte=0)
    with pytest.raises(ValueError):
        PlanejadorObras(cidade, politica_horizonte="invalida")  # type: ignore[arg-type]

    _, estado, sec_alim, sec_saude, ctx = _preparar_cenario_real(
        saldo=35000.0,
        fome_inicial=[0.20, 0.20, 0.20],
        I_inicial=[150.0, 80.0, 40.0],
    )
    res = PlanejadorObras(cidade, horizonte=2, politica_horizonte="completa").planejar(
        estado, ctx, sec_alimentacao=sec_alim, sec_saude=sec_saude
    )
    assert res.politica_horizonte == "completa"
    assert res.horizonte_usado == 2
    assert len(res.melhor.trajetoria) == 2


def test_simulador_alinha_regras_de_vitoria_derrota_caos_e_ordem_saude_fome():
    # 1) Ordem Saúde -> Fome e delegação do caos para passo_economia (P4)
    cidade, estado, sec_alim, sec_saude, _ = _preparar_cenario_real(
        saldo=20000.0,
        fome_inicial=[0.50, 0.50, 0.50],
        I_inicial=[400.0, 200.0, 100.0],
        acoplamento_fome=2.0,
    )
    estado_saude_ref = estado.clone()
    novos_esperados, _ = passo_saude(estado_saude_ref, cidade, np.zeros(cidade.n))

    res_ordem = simular_passo_turno_padrao(
        estado,
        cidade,
        AlocacaoAlimentacao(verba_total=10000.0),
        AlocacaoSaude(verba_saude=np.zeros(len(cidade.regioes))),
        sec_alimentacao=sec_alim,
        sec_saude=sec_saude,
    )
    assert res_ordem.fome_media < 0.50
    assert res_ordem.fome_media == pytest.approx(fome_media(res_ordem.estado, cidade))
    assert res_ordem.infectados_totais == pytest.approx(float(estado_saude_ref.I.sum()))
    assert np.allclose(res_ordem.estado.I, estado_saude_ref.I)
    assert novos_esperados.sum() > 0.0

    assert res_ordem.economia is not None
    assert res_ordem.caos == pytest.approx(res_ordem.economia.caos)

    # 2) Vitória ocorre apenas ao erradicar (I real = 0), não por chegar a turnos_max
    _, estado_vitoria, sec_a_v, sec_s_v, _ = _preparar_cenario_real(
        saldo=20000.0,
        fome_inicial=[0.0, 0.0, 0.0],
        I_inicial=[0.0, 0.0, 0.0],
        turnos_max=52,
    )
    res_vit = simular_passo_turno_padrao(
        estado_vitoria,
        cidade,
        AlocacaoAlimentacao(verba_total=0.0),
        AlocacaoSaude(verba_saude=np.zeros(len(cidade.regioes))),
        sec_alimentacao=sec_a_v,
        sec_saude=sec_s_v,
    )
    assert res_vit.vitoria
    assert not res_vit.derrota
    assert res_vit.motivo_termino == "vitoria"

    _, estado_tempo, sec_a_t, sec_s_t, _ = _preparar_cenario_real(
        saldo=20000.0,
        fome_inicial=[0.0, 0.0, 0.0],
        I_inicial=[50.0, 0.0, 0.0],
        turnos_max=2,
    )
    estado_tempo.turno = 1
    res_tempo = simular_passo_turno_padrao(
        estado_tempo,
        cidade,
        AlocacaoAlimentacao(verba_total=0.0),
        AlocacaoSaude(verba_saude=np.zeros(len(cidade.regioes))),
        sec_alimentacao=sec_a_t,
        sec_saude=sec_s_t,
    )
    assert res_tempo.estado.turno == 2
    assert not res_tempo.vitoria
    assert not res_tempo.derrota
    assert res_tempo.motivo_termino == "tempo"

    # 3) Derrota por doença é estritamente I > infectados_max (no limite exato não perde)
    _, estado_lim, sec_a_l, sec_s_l, _ = _preparar_cenario_real(
        saldo=20000.0,
        fome_inicial=[0.0, 0.0, 0.0],
        I_inicial=[100.0, 0.0, 0.0],
        beta0=0.0,
        infectados_max=100.0,
    )
    res_limite = simular_passo_turno_padrao(
        estado_lim,
        cidade,
        AlocacaoAlimentacao(verba_total=0.0),
        AlocacaoSaude(verba_saude=np.zeros(len(cidade.regioes))),
        sec_alimentacao=sec_a_l,
        sec_saude=sec_s_l,
    )
    assert res_limite.infectados_totais == pytest.approx(100.0)
    assert not res_limite.derrota

    estado_lim.I[0] = 101.0
    estado_lim.S[0] = cidade.pop[0] - 101.0
    res_acima = simular_passo_turno_padrao(
        estado_lim,
        cidade,
        AlocacaoAlimentacao(verba_total=0.0),
        AlocacaoSaude(verba_saude=np.zeros(len(cidade.regioes))),
        sec_alimentacao=sec_a_l,
        sec_saude=sec_s_l,
    )
    assert res_acima.derrota
    assert res_acima.motivo_termino == "infectados"
