import math

import networkx as nx
import numpy as np
import pytest

from src.agents.alimentacao import SecretarioAlimentacao
from src.agents.propostas import AlocacaoAlimentacao, ObservacaoAlimentacao
from src.environment.cidade import Cidade, montar_cidade
from src.environment.fome import aplicar_entregas, fome_media, passo_fome
from src.environment.state import estado_inicial
from src.utils import criar_rng
from tests.helpers import cidade_teste_real, params_reais


def _cidade_duas_regioes_distantes() -> Cidade:
    """Cidade real (montar_cidade) com região próxima ('azul') e distante ('verde')."""
    pos = {
        "P": (0.0, 0.0),
        "A1": (10.0, 0.0),
        "A2": (20.0, 0.0),
        "V1": (200.0, 0.0),
        "V2": (210.0, 0.0),
    }
    grafo = nx.Graph()
    grafo.add_node("P", regiao=None, pop=0, pos=pos["P"])
    grafo.add_node("A1", regiao="azul", pop=1000, pos=pos["A1"])
    grafo.add_node("A2", regiao="azul", pop=1000, pos=pos["A2"])
    grafo.add_node("V1", regiao="verde", pop=1000, pos=pos["V1"])
    grafo.add_node("V2", regiao="verde", pop=1000, pos=pos["V2"])
    for u, v in [("P", "A1"), ("A1", "A2"), ("P", "V1"), ("V1", "V2")]:
        grafo.add_edge(
            u, v, weight=math.hypot(pos[u][0] - pos[v][0], pos[u][1] - pos[v][1])
        )
    return montar_cidade(grafo)


def test_turno_completo_com_cidade_e_params_reais():
    cidade = cidade_teste_real()
    params = params_reais(fome_max=0.20)
    estado = estado_inicial(cidade, params, criar_rng(42))
    estado.fome = np.array([0.35, 0.35, 0.35])
    estado.seguranca = np.array([0, 0, 0], dtype=int)

    sec = SecretarioAlimentacao(cidade, params)
    obs = ObservacaoAlimentacao(
        turno=estado.turno,
        fome=estado.fome.copy(),
        seguranca=estado.seguranca.copy(),
        deposito=estado.deposito.copy(),
    )
    sec.observar(obs)
    prop = sec.propor()

    assert prop.custo_minimo > 0.0
    assert prop.cestas_previstas.shape == (cidade.n,)
    assert prop.custo_por_regiao.shape == (len(cidade.regioes),)
    assert prop.custo_ciclo.shape == (len(cidade.regioes),)
    assert prop.custo_ciclo_dep.shape == (len(cidade.regioes),)
    assert prop.fome_media_projetada <= params.fome_max + 1e-6

    res = sec.executar(AlocacaoAlimentacao(verba_total=prop.custo_minimo))
    assert res.cestas.shape == (cidade.n,)
    assert res.gasto_total == pytest.approx(prop.custo_minimo)
    assert res.sobra_devolvida == pytest.approx(0.0)

    desperdicio = aplicar_entregas(estado, cidade, res.cestas)
    passo_fome(estado, cidade)
    assert np.allclose(desperdicio, 0.0)
    assert fome_media(estado, cidade) == pytest.approx(
        prop.fome_media_projetada, abs=1e-6
    )
    assert fome_media(estado, cidade) <= params.fome_max + 1e-6


def test_proposta_zero_quando_fome_projetada_ja_esta_abaixo_do_limite():
    cidade = cidade_teste_real()
    params = params_reais(fome_max=0.40)
    sec = SecretarioAlimentacao(cidade, params)
    obs = ObservacaoAlimentacao(
        turno=1,
        fome=np.array([0.10, 0.10, 0.10]),
        seguranca=np.array([2, 2, 2], dtype=int),
        deposito=np.zeros(len(cidade.regioes), dtype=bool),
    )
    sec.observar(obs)
    prop = sec.propor()

    assert prop.custo_minimo == pytest.approx(0.0)
    assert np.allclose(prop.cestas_previstas, 0.0)
    assert prop.fome_media_projetada == pytest.approx(0.10)
    # Custos de ciclo continuam disponíveis em array (n_regioes,) para o Prefeito Guloso
    assert np.all(prop.custo_ciclo > prop.custo_ciclo_dep)


def test_sacrifica_regiao_distante_para_minimizar_custo_e_garante_fome_max():
    cidade = _cidade_duas_regioes_distantes()
    params = params_reais(
        cresc_fome=0.5,
        pessoas_por_cesta=3.0,
        preco_cesta=1.0,
        custo_km=2.0,
        fome_max=0.25,
    )
    sec = SecretarioAlimentacao(cidade, params)
    obs = ObservacaoAlimentacao(
        turno=2,
        fome=np.array([0.25, 0.25, 0.25, 0.25]),
        seguranca=np.array([0, 0, 0, 0], dtype=int),
        deposito=np.zeros(len(cidade.regioes), dtype=bool),
    )
    sec.observar(obs)
    prop = sec.propor()

    assert prop.custo_minimo > 0.0
    assert prop.fome_media_projetada <= params.fome_max + 1e-6

    idx_a1, idx_a2 = cidade.ids.index("A1"), cidade.ids.index("A2")
    idx_v1, idx_v2 = cidade.ids.index("V1"), cidade.ids.index("V2")
    # Prefere a região azul (próxima) e sacrifica a verde (distante)
    assert prop.cestas_previstas[idx_a1] > 0.0 or prop.cestas_previstas[idx_a2] > 0.0
    assert prop.cestas_previstas[idx_v1] == pytest.approx(0.0)
    assert prop.cestas_previstas[idx_v2] == pytest.approx(0.0)

    res = sec.executar(AlocacaoAlimentacao(verba_total=prop.custo_minimo))
    assert res.gasto_total == pytest.approx(prop.custo_minimo)
    assert res.sobra_devolvida == pytest.approx(0.0)


def test_reserva_regional_forca_entrega_na_regiao_distante():
    cidade = _cidade_duas_regioes_distantes()
    params = params_reais(
        cresc_fome=0.5,
        pessoas_por_cesta=3.0,
        preco_cesta=1.0,
        custo_km=2.0,
        fome_max=0.25,
    )
    sec = SecretarioAlimentacao(cidade, params)
    obs = ObservacaoAlimentacao(
        turno=3,
        fome=np.array([0.25, 0.25, 0.25, 0.25]),
        seguranca=np.array([0, 0, 0, 0], dtype=int),
        deposito=np.zeros(len(cidade.regioes), dtype=bool),
    )
    sec.observar(obs)
    prop = sec.propor()

    idx_verde = cidade.regioes.index("verde")
    reserva = np.zeros(len(cidade.regioes), dtype=float)
    reserva[idx_verde] = 900.0  # cobre transporte (200*2=400) + cestas em V1 (1000/3 ≈ 333.33)
    aloc = AlocacaoAlimentacao(
        verba_total=prop.custo_minimo + 900.0,
        reserva_regional=reserva,
    )
    res = sec.executar(aloc)

    idx_v1 = cidade.ids.index("V1")
    assert res.cestas[idx_v1] >= (1000.0 / 3.0) - 1e-6
    assert res.gasto_total <= aloc.verba_total + 1e-9


def test_deposito_muda_origem_para_mediana_e_barateia_transporte():
    cidade = cidade_teste_real()
    params = params_reais(fome_max=0.20)
    sec = SecretarioAlimentacao(cidade, params)

    # Apenas S1 (sul) tem fome alta; com depósito na região sul (mediana = S1),
    # a rota sai do próprio S1 com distância 0 em vez de 130 desde P.
    obs_sem = ObservacaoAlimentacao(
        turno=4,
        fome=np.array([0.0, 0.0, 0.60]),
        seguranca=np.array([3, 3, 0], dtype=int),
        deposito=np.array([False, False], dtype=bool),
    )
    obs_com = ObservacaoAlimentacao(
        turno=4,
        fome=np.array([0.0, 0.0, 0.60]),
        seguranca=np.array([3, 3, 0], dtype=int),
        deposito=np.array([False, True], dtype=bool),
    )

    sec.observar(obs_sem)
    prop_sem = sec.propor()

    sec.observar(obs_com)
    prop_com = sec.propor()

    assert prop_com.custo_transporte < prop_sem.custo_transporte
    assert prop_com.custo_minimo < prop_sem.custo_minimo


def test_verba_extra_reduz_fome_alem_do_minimo_e_devolve_sobra_quando_zera():
    cidade = cidade_teste_real()
    params = params_reais(fome_max=0.30)
    sec = SecretarioAlimentacao(cidade, params)
    obs = ObservacaoAlimentacao(
        turno=5,
        fome=np.array([0.45, 0.45, 0.20]),
        seguranca=np.array([0, 0, 2], dtype=int),
        deposito=np.zeros(len(cidade.regioes), dtype=bool),
    )
    sec.observar(obs)
    prop = sec.propor()

    res_min = sec.executar(AlocacaoAlimentacao(verba_total=prop.custo_minimo))
    res_extra = sec.executar(AlocacaoAlimentacao(verba_total=prop.custo_minimo + 1000.0))

    assert res_extra.cestas.sum() > res_min.cestas.sum()
    assert res_extra.gasto_total <= prop.custo_minimo + 1000.0 + 1e-9

    # Com verba gigantesca, zera toda a fome e devolve o excesso ao caixa
    res_ilimitada = sec.executar(AlocacaoAlimentacao(verba_total=100_000.0))
    assert res_ilimitada.sobra_devolvida > 80_000.0


def test_subfinanciamento_nunca_excede_verba_recebida():
    cidade = cidade_teste_real()
    params = params_reais(fome_max=0.10)
    sec = SecretarioAlimentacao(cidade, params)
    obs = ObservacaoAlimentacao(
        turno=6,
        fome=np.array([0.40, 0.40, 0.40]),
        seguranca=np.array([0, 0, 0], dtype=int),
        deposito=np.zeros(len(cidade.regioes), dtype=bool),
    )
    sec.observar(obs)
    prop = sec.propor()

    verba_curta = prop.custo_minimo * 0.4
    res = sec.executar(AlocacaoAlimentacao(verba_total=verba_curta))

    assert res.gasto_total <= verba_curta + 1e-9
    assert res.sobra_devolvida >= 0.0


def test_clonar_alimentacao_executar_no_clone_nao_altera_original():
    cidade = cidade_teste_real()
    params = params_reais(fome_max=0.20)
    sec = SecretarioAlimentacao(cidade, params)
    obs1 = ObservacaoAlimentacao(
        turno=1,
        fome=np.array([0.30, 0.30, 0.30]),
        seguranca=np.array([0, 0, 0], dtype=int),
        deposito=np.zeros(len(cidade.regioes), dtype=bool),
    )
    sec.observar(obs1)
    prop1 = sec.propor()
    res1 = sec.executar(AlocacaoAlimentacao(verba_total=prop1.custo_minimo))

    clone = sec.clonar()
    obs2 = ObservacaoAlimentacao(
        turno=2,
        fome=np.array([0.80, 0.80, 0.80]),
        seguranca=np.array([0, 0, 0], dtype=int),
        deposito=np.array([True, True], dtype=bool),
    )
    clone.observar(obs2)
    prop_clone = clone.propor()
    res_clone = clone.executar(AlocacaoAlimentacao(verba_total=prop_clone.custo_minimo))

    assert res_clone.turno == 2
    assert sec.ultima_observacao is not None and sec.ultima_observacao.turno == 1
    assert sec.ultima_proposta is not None and sec.ultima_proposta.turno == 1
    assert sec.ultimo_resultado is not None and sec.ultimo_resultado.turno == 1
    assert np.allclose(sec.ultimo_resultado.cestas, res1.cestas)
    assert np.allclose(sec.ultima_proposta.cestas_previstas, prop1.cestas_previstas)
