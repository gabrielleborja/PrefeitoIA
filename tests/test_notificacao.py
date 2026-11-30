"""Testes da notificação de casos (src/environment/notificacao.py) com a cidade de teste."""
import math

import numpy as np
import pytest

from src.environment.cidade import grafo_de_json, montar_cidade
from src.environment.notificacao import calcular_p_notif, notificar, observacao_saude
from src.environment.params import carregar_params
from src.environment.state import estado_inicial

N1, N2, S1 = 0, 1, 2  # ordem de cidade.ids na cidade de teste
NORTE, SUL = 0, 1     # ordem de cidade.regioes
# Distância de cada bairro até a prefeitura (P) na cidade de teste
D_P = {N1: 100.0, N2: math.dist((100, 150), (0, 100)) + 100.0, S1: 130.0}


@pytest.fixture
def cidade():
    return montar_cidade(grafo_de_json("data/cidade_teste.json"))


@pytest.fixture
def estado(cidade):
    """Estado sem nenhum posto construído."""
    e = estado_inicial(cidade, carregar_params(), np.random.default_rng(42))
    e.posto[:] = False
    return e


def p_pela_distancia(params, d):
    """Fórmula da especificação: p_min + (p_max - p_min) * e^(-L * d)."""
    return params.p_notif_min + (params.p_notif_max - params.p_notif_min) * math.exp(-params.decaimento_notif * d)


def test_sem_postos_taxa_depende_da_distancia_ate_a_prefeitura(cidade, estado):
    p = calcular_p_notif(estado, cidade)
    esperado = [p_pela_distancia(estado.params, D_P[b]) for b in (N1, N2, S1)]
    assert p == pytest.approx(esperado)


def test_quanto_mais_longe_menor_a_taxa(cidade, estado):
    p = calcular_p_notif(estado, cidade)
    assert p[N2] < p[S1] < p[N1]  # N2 (211,8) > S1 (130) > N1 (100)


def test_regiao_com_posto_tem_taxa_maxima_em_todos_os_bairros(cidade, estado):
    estado.posto[NORTE] = True
    p = calcular_p_notif(estado, cidade)
    p_max = estado.params.p_notif_max
    assert p[N1] == pytest.approx(p_max)  # posto fica em N1 (mediana)
    assert p[N2] == pytest.approx(p_max)  # N2 não tem o posto, mas é da mesma região
    # S1: a prefeitura (130) é mais perto que o posto em N1 (230), então nada muda
    assert p[S1] == pytest.approx(p_pela_distancia(estado.params, D_P[S1]))


def test_taxa_fica_entre_p_min_e_p_max(cidade, estado):
    params = estado.params
    for posto in ([False, False], [True, False], [False, True], [True, True]):
        estado.posto[:] = posto
        p = calcular_p_notif(estado, cidade)
        assert np.all(p >= params.p_notif_min)
        assert np.all(p <= params.p_notif_max)


def test_notificados_sao_fracao_dos_novos_casos(cidade, estado):
    novos = np.array([100.0, 50.0, 10.0])
    notificar(estado, cidade, novos)
    assert estado.notificados == pytest.approx(calcular_p_notif(estado, cidade) * novos)
    assert np.all(estado.notificados <= novos)


def test_sem_novos_casos_nao_ha_notificados(cidade, estado):
    notificar(estado, cidade, np.zeros(cidade.n))
    assert np.all(estado.notificados == 0.0)


def test_observacao_nao_expoe_estado_real(cidade, estado):
    obs = observacao_saude(estado, cidade)
    for campo in ("I", "S", "imunes", "novos"):
        assert not hasattr(obs, campo)


def test_alterar_observacao_nao_altera_estado(cidade, estado):
    notificar(estado, cidade, np.array([100.0, 0.0, 0.0]))
    obs = observacao_saude(estado, cidade)
    obs.notificados[:] = -1.0
    obs.posto[:] = True
    assert np.all(estado.notificados >= 0.0)
    assert not np.any(estado.posto)


def test_observacao_repassa_doses_do_turno_anterior(cidade, estado):
    assert observacao_saude(estado, cidade).doses_aplicadas_anterior is None
    doses = np.array([10.0, 0.0, 5.0])
    obs = observacao_saude(estado, cidade, doses)
    assert obs.doses_aplicadas_anterior == pytest.approx(doses)