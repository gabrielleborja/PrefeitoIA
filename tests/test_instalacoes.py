import numpy as np
import pytest

from src.environment.cidade import grafo_de_json, montar_cidade
from src.environment.fome import seguranca_vigente
from src.environment.instalacoes import (
    ResultadoConstrucao,
    construir_instalacao,
    custo_construcao,
    custo_manutencao_regiao,
    custo_manutencao_turno,
    distancia_posto_mais_proximo,
    duracao_seguranca_regiao,
    local_instalacao,
    opcoes_construcao_disponiveis,
    origens_postos_ativos,
    pode_construir,
    populacao_regiao,
    regioes_com_deposito,
    regioes_com_posto,
)
from src.environment.params import carregar_params
from src.environment.state import estado_inicial
from src.utils import criar_rng


def _carregar_cenario_teste(seed: int = 42):
    params = carregar_params()
    cidade = montar_cidade(grafo_de_json("data/cidade_teste.json"))
    state = estado_inicial(cidade, params, criar_rng(seed))
    return params, cidade, state


def test_populacao_e_custos_por_regiao():
    params, cidade, state = _carregar_cenario_teste()

    # cidade_teste.json: norte = N1 (5000) + N2 (3000) = 8000; sul = S1 (8000)
    assert populacao_regiao(cidade, "norte") == pytest.approx(8000.0)
    assert populacao_regiao(cidade, 0) == pytest.approx(8000.0)
    assert populacao_regiao(cidade, "sul") == pytest.approx(8000.0)

    # 20000 + 0.5 * 8000 = 24000
    assert custo_construcao(cidade, params, "deposito", "norte") == pytest.approx(24000.0)
    assert custo_construcao(cidade, params, "posto", 1) == pytest.approx(24000.0)

    # 500 + 0.02 * 8000 = 660
    assert custo_manutencao_regiao(cidade, params, "deposito", "norte") == pytest.approx(660.0)
    assert custo_manutencao_turno(state, cidade) == pytest.approx(0.0)


def test_construcao_manutencao_acumulada_e_efeitos():
    params, cidade, state = _carregar_cenario_teste()

    ok, motivo = pode_construir(state, cidade, "deposito", "norte")
    assert ok and motivo is None

    res_dep = construir_instalacao(state, cidade, "deposito", "norte")
    assert isinstance(res_dep, ResultadoConstrucao)
    assert res_dep.tipo == "deposito"
    assert res_dep.regiao == "norte"
    assert res_dep.indice_regiao == 0
    assert res_dep.bairro_mediana == "N1"
    assert res_dep.custo == pytest.approx(24000.0)
    assert state.saldo == pytest.approx(26000.0)
    assert np.array_equal(state.deposito, np.array([True, False]))
    assert custo_manutencao_turno(state, cidade) == pytest.approx(660.0)

    # Mesma região pode receber também um posto
    res_posto = construir_instalacao(state, cidade, "posto", "norte")
    assert res_posto.bairro_mediana == "N1"
    assert state.saldo == pytest.approx(2000.0)
    assert np.array_equal(state.posto, np.array([True, False]))
    assert custo_manutencao_turno(state, cidade) == pytest.approx(1320.0)

    # Efeitos nos conjuntos, duração de segurança e distância até posto ativo
    assert regioes_com_deposito(state, cidade) == frozenset({"norte"})
    assert regioes_com_posto(state, cidade) == frozenset({"norte"})
    assert local_instalacao(cidade, "sul") == "S1"
    assert duracao_seguranca_regiao(state, cidade, "norte") == params.duracao_seguranca_dep
    assert duracao_seguranca_regiao(state, cidade, "sul") == params.duracao_seguranca
    assert np.array_equal(seguranca_vigente(state, cidade), np.array([6, 6, 3]))

    # N1 passa a ter distância 0 até um posto ativo; N2 encurta para N1->N2; S1 continua via P
    origens = origens_postos_ativos(state, cidade)
    assert origens == [cidade.prefeitura, int(cidade.mediana[0])]
    dists = distancia_posto_mais_proximo(state, cidade)
    assert dists[0] == pytest.approx(0.0)
    assert dists[1] == pytest.approx(cidade.D[1, 0])
    assert dists[2] == pytest.approx(cidade.D[2, cidade.prefeitura])


def test_construcao_sem_debitar_saldo_e_opcoes_disponiveis():
    _, cidade, state = _carregar_cenario_teste()

    todas = opcoes_construcao_disponiveis(state, cidade)
    assert len(todas) == 4  # 2 tipos * 2 regiões

    res = construir_instalacao(state, cidade, "posto", "sul", debitar_saldo=False)
    assert res.custo == pytest.approx(24000.0)
    assert state.saldo == pytest.approx(50000.0)
    assert regioes_com_posto(state, cidade) == frozenset({"sul"})

    restantes = opcoes_construcao_disponiveis(state, cidade)
    assert len(restantes) == 3
    assert ("posto", "sul", 24000.0) not in restantes

    state.saldo = 10000.0
    assert opcoes_construcao_disponiveis(state, cidade, apenas_com_saldo=True) == []


def test_bloqueios_e_validacoes_nao_corrompem_estado():
    _, cidade, state = _carregar_cenario_teste()

    construir_instalacao(state, cidade, "deposito", "norte")
    saldo_apos_primeira = state.saldo

    # Construção duplicada bloqueada
    ok_dup, msg_dup = pode_construir(state, cidade, "deposito", "norte")
    assert not ok_dup and "já possui" in msg_dup
    with pytest.raises(ValueError, match="já possui"):
        construir_instalacao(state, cidade, "deposito", "norte")

    # Saldo insuficiente não altera arrays nem saldo
    state.saldo = 1000.0
    ok_saldo, msg_saldo = pode_construir(state, cidade, "posto", "sul")
    assert not ok_saldo and "Saldo insuficiente" in msg_saldo
    with pytest.raises(ValueError, match="Saldo insuficiente"):
        construir_instalacao(state, cidade, "posto", "sul")
    assert state.saldo == pytest.approx(1000.0)
    assert not bool(state.posto[1])

    # Tipo, região, índice booleano e limites inválidos
    for args in [
        ("hospital", "norte"),
        ("deposito", "leste"),
        ("deposito", True),
        ("deposito", 5),
        ("deposito", -1),
    ]:
        ok_inv, _ = pode_construir(state, cidade, *args)
        assert not ok_inv
        with pytest.raises(ValueError):
            construir_instalacao(state, cidade, *args)

    assert saldo_apos_primeira == pytest.approx(26000.0)
