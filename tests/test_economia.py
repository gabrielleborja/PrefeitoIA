import numpy as np
import pytest

from src.agents.planejador import simular_passo_turno_padrao
from src.agents.prefeito_base import EscolhaObra
from src.agents.propostas import AlocacaoAlimentacao, AlocacaoSaude
from src.environment.economia import passo_economia
from src.environment.instalacoes import construir_instalacao
from src.environment.state import estado_inicial
from src.utils import criar_rng
from tests.helpers import cidade_teste_real, params_reais


def test_economia_mantem_caos_normalizado_pelos_limites_de_derrota():
    cidade = cidade_teste_real()
    params = params_reais(arrecadacao_base=1000.0)
    estado = estado_inicial(cidade, params, criar_rng(1))
    estado.fome[:] = [0.1, 0.2, 0.3]
    estado.I[:] = [100.0, 200.0, 300.0]
    estado.saldo = 200.0

    resultado = passo_economia(
        estado, cidade, gasto_alimentacao=30.0, gasto_saude=40.0
    )

    fome_esperada = (5000 * 0.1 + 3000 * 0.2 + 8000 * 0.3) / 16000
    caos_esperado = 0.5 * (fome_esperada / params.fome_max) + 0.5 * (
        600 / params.infectados_max
    )
    arrecadacao_esperada = 1000 * (1 - caos_esperado)
    assert resultado.fome_media == pytest.approx(fome_esperada)
    assert resultado.infectados_reais == pytest.approx(600.0)
    assert resultado.caos == pytest.approx(caos_esperado)
    assert resultado.arrecadacao == pytest.approx(arrecadacao_esperada)
    assert resultado.manutencao == pytest.approx(0.0)
    assert resultado.gasto_total == pytest.approx(70.0)
    assert resultado.saldo_final == pytest.approx(200 + arrecadacao_esperada - 70)
    assert estado.saldo == pytest.approx(resultado.saldo_final)
    assert estado.turno == 0


def test_caos_limitado_a_um_impede_arrecadacao_negativa():
    cidade = cidade_teste_real()
    params = params_reais(arrecadacao_base=1000.0, fome_max=0.2, infectados_max=100.0)
    estado = estado_inicial(cidade, params, criar_rng(5))
    estado.fome.fill(0.9)
    estado.I.fill(100.0)
    estado.saldo = 0.0

    resultado = passo_economia(
        estado, cidade, gasto_alimentacao=0.0, gasto_saude=0.0
    )

    assert resultado.caos == pytest.approx(1.0)
    assert resultado.arrecadacao == pytest.approx(0.0)
    assert resultado.saldo_final == pytest.approx(0.0)


def test_economia_nao_debita_obra_duas_vezes_e_preserva_falencia():
    cidade = cidade_teste_real()
    params = params_reais(arrecadacao_base=0.0)
    estado = estado_inicial(cidade, params, criar_rng(2))
    estado.saldo = 25000.0
    estado.fome.fill(0.0)
    estado.I.fill(0.0)

    obra = construir_instalacao(estado, cidade, "deposito", "norte")
    assert obra.custo == pytest.approx(24000.0)
    assert estado.saldo == pytest.approx(1000.0)

    resultado = passo_economia(
        estado, cidade, gasto_alimentacao=200.0, gasto_saude=200.0
    )

    assert resultado.saldo_anterior == pytest.approx(1000.0)
    assert resultado.manutencao == pytest.approx(660.0)
    assert resultado.saldo_final == pytest.approx(-60.0)
    assert estado.saldo == pytest.approx(-60.0)


@pytest.mark.parametrize("gasto", [-1.0, float("nan"), float("inf")])
def test_gasto_invalido_nao_altera_saldo(gasto):
    cidade = cidade_teste_real()
    params = params_reais()
    estado = estado_inicial(cidade, params, criar_rng(3))
    saldo_anterior = estado.saldo

    with pytest.raises(ValueError, match="gasto_saude"):
        passo_economia(
            estado, cidade, gasto_alimentacao=0.0, gasto_saude=gasto
        )

    assert estado.saldo == saldo_anterior


def test_simulador_registra_falencia_apos_obra_e_manutencao():
    cidade = cidade_teste_real()
    params = params_reais(arrecadacao_base=0.0)
    estado = estado_inicial(cidade, params, criar_rng(4))
    estado.saldo = 24000.0
    estado.fome.fill(0.0)
    estado.I.fill(0.0)
    estado.S = cidade.pop.copy()
    estado.notificados.fill(0.0)

    resultado = simular_passo_turno_padrao(
        estado,
        cidade,
        AlocacaoAlimentacao(verba_total=0.0),
        AlocacaoSaude(verba_saude=np.zeros(len(cidade.regioes))),
        obra=EscolhaObra("deposito", "norte", 24000.0),
    )

    assert resultado.economia is not None
    assert resultado.economia.manutencao == pytest.approx(660.0)
    assert resultado.saldo_final == pytest.approx(-660.0)
    assert resultado.derrota
    assert resultado.motivo_termino == "saldo"
    assert estado.saldo == pytest.approx(24000.0)
