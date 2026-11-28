import networkx as nx
import numpy as np
import pytest

from src.environment.cidade import montar_cidade
from src.environment.fome import (
    aplicar_entregas,
    dinamica_fome,
    fome_media,
    seguranca_vigente,
)
from src.environment.params import Params
from src.environment.state import CityState


def _params_teste(**overrides) -> Params:
    base = dict(
        beta0=0.2,
        acoplamento_fome=1.0,
        contagio_vizinhos=0.1,
        duracao_imunidade=5,
        p_notif_min=0.3,
        p_notif_max=0.9,
        decaimento_notif=0.01,
        cresc_fome=0.15,
        pessoas_por_cesta=3.0,
        fome_retorno=0.05,
        duracao_seguranca=3,
        duracao_seguranca_dep=6,
        saldo_inicial=50000.0,
        arrecadacao_base=40000.0,
        peso_fome=0.5,
        peso_saude=0.5,
        preco_cesta=1.0,
        preco_med=2.0,
        custo_km=5.0,
        base_obra=20000.0,
        obra_por_hab=0.5,
        base_manut=500.0,
        manut_por_hab=0.02,
        fome_max=0.4,
        infectados_max=10000.0,
        turnos_max=52,
        bairros_infectados_iniciais=1,
        infectados_iniciais_max=0.1,
        fome_inicial_max=0.3,
    )
    base.update(overrides)
    return Params(**base)


def _cidade_e_estado():
    g = nx.Graph()
    g.add_node("P", regiao=None, pop=0)
    g.add_node("A1", regiao="azul", pop=1000)
    g.add_node("V1", regiao="verde", pop=3000)
    g.add_edge("P", "A1", weight=10.0)
    g.add_edge("P", "V1", weight=20.0)

    cidade = montar_cidade(g)
    params = _params_teste()
    state = CityState(
        S=cidade.pop.copy(),
        I=np.zeros(cidade.n),
        imunes=np.zeros((cidade.n, params.duracao_imunidade)),
        fome=np.array([0.5, 0.5]),
        seguranca=np.array([1, 1], dtype=int),
        notificados=np.zeros(cidade.n),
        deposito=np.array([False, True], dtype=bool),  # azul=False, verde=True
        posto=np.zeros(len(cidade.regioes), dtype=bool),
        saldo=params.saldo_inicial,
        turno=0,
        params=params,
    )
    return cidade, state


def test_seguranca_vigente_respeita_deposito():
    cidade, state = _cidade_e_estado()
    seg = seguranca_vigente(state, cidade)
    assert np.array_equal(seg, np.array([3, 6]))


def test_aplicar_entregas_reduz_fome_e_renova_seguranca():
    cidade, state = _cidade_e_estado()
    # A1 (pop 1000): 100 cestas * 3 / 1000 = 0.3 de redução -> fome 0.2, seg 3
    # V1 (pop 3000): 600 cestas * 3 / 3000 = 0.6 de redução -> fome 0.0 (clamp), seg 6
    renovou = aplicar_entregas(state, cidade, np.array([100.0, 600.0]))

    assert np.array_equal(renovou, np.array([True, True]))
    assert np.allclose(state.fome, np.array([0.2, 0.0]))
    assert np.array_equal(state.seguranca, np.array([3, 6]))


def test_zero_cestas_nao_renova_mesmo_com_q_zero():
    cidade, state = _cidade_e_estado()
    renovou = aplicar_entregas(state, cidade, np.array([0.0, 10.0]))

    assert np.array_equal(renovou, np.array([False, True]))
    assert state.seguranca[0] == 1
    assert state.seguranca[1] == 6


def test_dinamica_fome_retorno_e_crescimento_logistico():
    cidade, state = _cidade_e_estado()
    state.fome = np.array([0.0, 0.2])
    state.seguranca = np.array([1, 2], dtype=int)

    dinamica_fome(state, renovou=np.array([False, False]))

    # A1: seg 1->0, fome 0.0 -> retorna 0.05 -> 0.05 + 0.15 * 0.05 * 0.95 = 0.057125
    assert state.seguranca[0] == 0
    assert np.isclose(state.fome[0], 0.057125)

    # V1: seg 2->1 (ainda seguro), fome não muda
    assert state.seguranca[1] == 1
    assert np.isclose(state.fome[1], 0.2)


def test_ciclo_completo_de_duracao_seguranca():
    cidade, state = _cidade_e_estado()
    state.fome = np.array([0.2, 0.2])
    state.seguranca = np.array([0, 0], dtype=int)

    # Turno 1: entrega em A1 (T_seg = 3)
    renovou = aplicar_entregas(state, cidade, np.array([1.0, 0.0]))
    fome_apos_entrega = state.fome[0]
    dinamica_fome(state, renovou=renovou)
    assert state.seguranca[0] == 3
    assert np.isclose(state.fome[0], fome_apos_entrega)

    # Turno 2 e 3: sem entrega, segurança cai 3->2->1 e fome não cresce
    for esperado in (2, 1):
        dinamica_fome(state, renovou=np.array([False, False]))
        assert state.seguranca[0] == esperado
        assert np.isclose(state.fome[0], fome_apos_entrega)

    # Turno 4: sem entrega, segurança zera e fome cresce
    dinamica_fome(state, renovou=np.array([False, False]))
    assert state.seguranca[0] == 0
    assert state.fome[0] > fome_apos_entrega


def test_fome_media_ponderada():
    cidade, state = _cidade_e_estado()
    state.fome = np.array([0.8, 0.2])  # pops 1000 e 3000 -> (800 + 600) / 4000 = 0.35
    assert np.isclose(fome_media(state, cidade), 0.35)


def test_cestas_invalidas_levantam_erro():
    cidade, state = _cidade_e_estado()
    with pytest.raises(ValueError):
        aplicar_entregas(state, cidade, np.array([-1.0, 0.0]))
    with pytest.raises(ValueError):
        aplicar_entregas(state, cidade, np.array([1.0]))