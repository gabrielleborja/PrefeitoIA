import numpy as np
import pytest

from src.environment.fome import (
    aplicar_entregas,
    fome_media,
    passo_fome,
    seguranca_vigente,
)
from src.environment.state import CityState
from tests.helpers import cidade_teste_real, params_reais


def _cidade_e_estado(**substituicoes):
    cidade = cidade_teste_real()
    params = params_reais(**substituicoes)
    # data/cidade_teste.json: ids=['N1', 'N2', 'S1'], regioes=['norte', 'sul'],
    # pop=[5000, 3000, 8000]
    estado = CityState(
        S=cidade.pop.copy(),
        I=np.zeros(cidade.n),
        imunes=np.zeros((cidade.n, params.duracao_imunidade)),
        fome=np.array([0.5, 0.5, 0.5]),
        seguranca=np.array([1, 1, 1], dtype=int),
        notificados=np.zeros(cidade.n),
        deposito=np.array([False, True], dtype=bool),  # norte=False, sul=True
        posto=np.zeros(len(cidade.regioes), dtype=bool),
        saldo=params.saldo_inicial,
        turno=0,
        params=params,
    )
    return cidade, estado


def test_seguranca_vigente_respeita_deposito():
    cidade, estado = _cidade_e_estado()
    seg = seguranca_vigente(estado, cidade)
    # N1, N2 (norte, sem depósito) -> 3; S1 (sul, com depósito) -> 6
    assert np.array_equal(seg, np.array([3, 3, 6]))


def test_aplicar_entregas_cobertura_parcial_total_e_desperdicio():
    cidade, estado = _cidade_e_estado(pessoas_por_cesta=2.0)
    # Necessárias (N/k): N1=2500, N2=1500, S1=4000
    # Entregas: N1=1250 (50% cobertura), N2=1500 (100%), S1=4500 (100% + 500 de sobra)
    desperdicio = aplicar_entregas(estado, cidade, np.array([1250.0, 1500.0, 4500.0]))

    assert np.allclose(desperdicio, np.array([0.0, 0.0, 500.0]))
    # Fome cai na proporção da cobertura: N1 cai 50% (0.5 -> 0.25); N2 e S1 zeram
    assert np.allclose(estado.fome, np.array([0.25, 0.0, 0.0]))
    # Segurança só renova com cobertura total: N1 mantém 1, N2 vai a 3, S1 vai a 6
    assert np.array_equal(estado.seguranca, np.array([1, 3, 6]))


def test_zero_cestas_nao_altera_fome_nem_renova_seguranca():
    cidade, estado = _cidade_e_estado(pessoas_por_cesta=2.0)
    desperdicio = aplicar_entregas(estado, cidade, np.array([0.0, 0.0, 4000.0]))

    assert np.allclose(desperdicio, np.array([0.0, 0.0, 0.0]))
    assert np.allclose(estado.fome, np.array([0.5, 0.5, 0.0]))
    assert np.array_equal(estado.seguranca, np.array([1, 1, 6]))


def test_passo_fome_checa_seguranca_antes_de_decrementar():
    cidade, estado = _cidade_e_estado()
    estado.fome = np.array([0.0, 0.2, 0.2])
    estado.seguranca = np.array([0, 1, 2], dtype=int)

    passo_fome(estado, cidade)

    # N1: seg==0 -> fome retorna para 0.05 e cresce: 0.05 + 0.15*0.05*0.95 = 0.057125
    assert estado.seguranca[0] == 0
    assert np.isclose(estado.fome[0], 0.057125)

    # N2 e S1: seg > 0 no início do passo -> fome não cresce; seg cai 1->0 e 2->1
    assert estado.seguranca[1] == 0
    assert np.isclose(estado.fome[1], 0.2)
    assert estado.seguranca[2] == 1
    assert np.isclose(estado.fome[2], 0.2)


def test_ciclo_completo_de_duracao_seguranca():
    cidade, estado = _cidade_e_estado(pessoas_por_cesta=2.0, duracao_seguranca=3)
    estado.fome = np.array([0.2, 0.2, 0.2])
    estado.seguranca = np.array([0, 0, 0], dtype=int)

    # Turno 1: entrega com cobertura total em N1 (2500 cestas) -> T_seg = 3
    desperdicio = aplicar_entregas(estado, cidade, np.array([2500.0, 0.0, 0.0]))
    assert np.allclose(desperdicio, 0.0)
    assert estado.fome[0] == pytest.approx(0.0)
    assert estado.seguranca[0] == 3

    passo_fome(estado, cidade)
    # Após turno 1: fome protegida (0.0), segurança cai 3 -> 2
    assert estado.fome[0] == pytest.approx(0.0)
    assert estado.seguranca[0] == 2

    # Turnos 2 e 3 sem entrega: fome continua protegida (0.0), segurança cai 2->1->0
    for esperado in (1, 0):
        passo_fome(estado, cidade)
        assert estado.fome[0] == pytest.approx(0.0)
        assert estado.seguranca[0] == esperado

    # Turno 4 sem entrega: segurança == 0 no início do passo -> fome reaparece e cresce
    passo_fome(estado, cidade)
    assert estado.seguranca[0] == 0
    assert estado.fome[0] > 0.0


def test_fome_media_ponderada():
    cidade, estado = _cidade_e_estado()
    # pops: 5000, 3000, 8000 (total 16000)
    estado.fome = np.array([0.8, 0.4, 0.2])
    esperado = (5000 * 0.8 + 3000 * 0.4 + 8000 * 0.2) / 16000
    assert np.isclose(fome_media(estado, cidade), esperado)
    assert np.isclose(fome_media(estado.fome, cidade), esperado)


def test_cestas_invalidas_levantam_erro():
    cidade, estado = _cidade_e_estado()
    with pytest.raises(ValueError):
        aplicar_entregas(estado, cidade, np.array([-1.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        aplicar_entregas(estado, cidade, np.array([1.0]))
