"""Controles dos experimentos que isolam aprendizagem e modelo do planejador."""

import networkx as nx
import pytest

from src.agents.prefeito_nivel3 import PrefeitoNivel3
from src.environment.ambiente import Ambiente
from src.experiments.hipoteses_nivel3 import (
    RegressorCongelado,
    _executar,
    _prefeito_fixo,
    _variantes_mapa,
    testar_sensibilidade as medir_sensibilidade,
)
from tests.helpers import RAIZ, cidade_teste_real, params_reais


def test_controle_congelado_nao_atualiza_parametros_apos_observar():
    cidade = cidade_teste_real(RAIZ / "data" / "cidade_real.json")
    params = params_reais()
    regressor = RegressorCongelado(cidade, 0.2, 0.5, 0.1)
    agente = PrefeitoNivel3(cidade, params, regressor=regressor)
    copia = agente.clonar()

    assert copia.regressor is not regressor
    assert copia.regressor.parametros_estimados == regressor.parametros_estimados
    assert regressor.atualizar(S=None, I=None, pop=None, fome=None, novos=None, p_notif=None) is None
    assert regressor.parametros_estimados == (0.2, 0.5, 0.1)

    _, turnos = _executar(cidade, params, "fixo_inicial", 30)
    assert len(turnos) > 1
    assert all(linha["beta0_est"] == pytest.approx(0.2) for linha in turnos)


def test_sem_mudanca_de_beta_oraculos_escolhem_mesma_acao_no_mesmo_estado():
    cidade = cidade_teste_real(RAIZ / "data" / "cidade_real.json")
    params = params_reais()
    resultado = medir_sensibilidade(
        cidade, params, seeds=range(30, 31),
        choques=((3, params.beta0),), turnos_apos_choque=2,
    )

    assert len(resultado) == 2
    assert resultado.mesma_decisao.all()
    assert resultado.diferenca_verba_maxima.max() == pytest.approx(0)


def test_estimativa_diferente_altera_previsao_interna_do_planejador():
    cidade = cidade_teste_real(RAIZ / "data" / "cidade_real.json")
    params = params_reais()
    previsoes = []
    for agente in (
        PrefeitoNivel3(cidade, params),
        _prefeito_fixo(cidade, params, "fixo_inicial"),
    ):
        ambiente = Ambiente(cidade, params, agente, seed=30)
        ambiente.step()
        agente.decidir(ambiente.observar())
        previsoes.append(
            agente.ultimo_planejamento.melhor.trajetoria[0].infectados_totais
        )

    assert previsoes[0] > previsoes[1] + 100


def test_variantes_mapa_preservam_bairros_e_conectividade():
    cidade = cidade_teste_real(RAIZ / "data" / "cidade_real.json")
    mapas = _variantes_mapa(cidade)

    assert set(mapas) == {"real", "denso", "esparso"}
    assert mapas["denso"].grafo.number_of_edges() == cidade.grafo.number_of_edges() + 2
    assert mapas["esparso"].grafo.number_of_edges() == cidade.grafo.number_of_edges() - 2
    for mapa in mapas.values():
        assert mapa.ids == cidade.ids
        assert nx.is_connected(mapa.grafo)
