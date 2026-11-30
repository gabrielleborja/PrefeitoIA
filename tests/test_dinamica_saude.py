"""Testes da dinâmica da saúde (src/environment/saude.py) com a cidade de teste."""
import numpy as np
import pytest

from src.environment.cidade import grafo_de_json, montar_cidade
from src.environment.params import carregar_params
from src.environment.saude import passo_saude
from src.environment.state import estado_inicial

N1, N2, S1 = 0, 1, 2  # ordem de cidade.ids na cidade de teste


@pytest.fixture
def cidade():
    return montar_cidade(grafo_de_json("data/cidade_teste.json"))


@pytest.fixture
def estado(cidade):
    """Estado sem fome, sem imunes e com 100 infectados só em N1."""
    e = estado_inicial(cidade, carregar_params(), np.random.default_rng(42))
    e.fome[:] = 0.0
    e.imunes[:] = 0.0
    e.I[:] = 0.0
    e.S = cidade.pop.copy()
    e.I[N1] = 100.0
    e.S[N1] -= 100.0
    return e


def test_sem_infectados_por_perto_nao_ha_novos_casos(cidade, estado):
    # S1 não tem infectados e não é vizinho de N1
    novos, _ = passo_saude(estado, cidade)
    assert novos[S1] == 0.0


def test_doenca_se_espalha_so_pelos_vizinhos(cidade, estado):
    passo_saude(estado, cidade)
    assert estado.I[N2] > 0.0   # N2 é vizinho de N1
    assert estado.I[S1] == 0.0  # S1 não é vizinho de N1
    passo_saude(estado, cidade)
    assert estado.I[S1] > 0.0   # chega a S1 passando por N2


def test_curados_voltam_a_ser_suscetiveis_depois_de_t_imune_turnos(cidade, estado):
    t_imune = estado.params.duracao_imunidade
    passo_saude(estado, cidade, [100.0, 0.0, 0.0])  # cura os 100 de N1
    ganhos = []
    for _ in range(t_imune + 1):
        antes = estado.S[N1]
        passo_saude(estado, cidade)
        ganhos.append(estado.S[N1] - antes)
    # Só no turno +T_imune o S de N1 sobe (os curados voltando)
    assert ganhos[t_imune - 1] > 50.0
    assert all(g <= 0.0 for i, g in enumerate(ganhos) if i != t_imune - 1)


def test_doses_em_excesso_sao_desperdicadas(cidade, estado):
    infectados_antes = estado.I.copy()
    _, doses_efetivas = passo_saude(estado, cidade, infectados_antes + 500.0)
    assert np.allclose(doses_efetivas, infectados_antes)
    assert (estado.I >= 0.0).all()


def test_doses_negativas_sao_ignoradas(cidade, estado):
    _, doses_efetivas = passo_saude(estado, cidade, [-50.0, 0.0, 0.0])
    assert (doses_efetivas == 0.0).all()


def test_fome_aumenta_o_contagio(cidade, estado):
    com_fome = estado.clone()
    com_fome.fome[:] = 0.5
    novos_sem, _ = passo_saude(estado, cidade)
    novos_com, _ = passo_saude(com_fome, cidade)
    assert novos_com[N1] > novos_sem[N1]


def test_populacao_se_conserva(cidade, estado):
    rng = np.random.default_rng(0)
    for _ in range(30):
        passo_saude(estado, cidade, rng.uniform(0.0, 300.0, cidade.n))
        total = estado.S + estado.I + estado.imunes.sum(axis=1)
        assert np.allclose(total, cidade.pop)
        assert (estado.S >= 0.0).all() and (estado.I >= 0.0).all()