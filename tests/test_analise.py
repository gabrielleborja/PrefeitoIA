"""Contratos dos experimentos comparativos da T30."""

from dataclasses import replace
import json

import pandas as pd
import pytest

from src.agents.prefeito_base import ContextoTurnoPrefeito
from src.environment.ambiente import Ambiente
from src.experiments.analise import calcular_regret, comparar_buscas, main
from src.experiments.cenarios import PrefeitoOraculoFixo
from tests.helpers import RAIZ, cidade_teste_real, params_reais


def test_regret_usa_apenas_turnos_observados_por_ambos():
    turnos = pd.DataFrame([
        {"prefeito": "oraculo", "seed": 0, "turno": 0, "infectados_reais": 10},
        {"prefeito": "oraculo", "seed": 0, "turno": 1, "infectados_reais": 7},
        {"prefeito": "nivel3", "seed": 0, "turno": 0, "infectados_reais": 12},
        {"prefeito": "nivel3", "seed": 0, "turno": 1, "infectados_reais": 5},
        {"prefeito": "nivel3", "seed": 0, "turno": 2, "infectados_reais": 1},
    ])
    pares, resumo = calcular_regret(turnos)
    nivel3 = resumo.loc[resumo.prefeito == "nivel3"].iloc[0]

    assert nivel3["turnos_comparados"] == 2
    assert nivel3["regret_infectados"] == pytest.approx(0)
    assert not ((pares.prefeito == "nivel3") & (pares.turno == 2)).any()


def test_oraculo_fixo_nao_recebe_novo_beta_do_ambiente():
    cidade = cidade_teste_real()
    params = params_reais()
    prefeito = PrefeitoOraculoFixo(cidade, params)
    ambiente = Ambiente(cidade, params, prefeito, seed=0)
    ambiente.estado.params = replace(params, beta0=0.55)

    contexto: ContextoTurnoPrefeito = ambiente.observar()
    estado_planejado = prefeito._estado_real_planejamento(contexto)

    assert contexto.params_reais.beta0 == pytest.approx(0.55)
    assert ambiente.estado.params.beta0 == pytest.approx(0.55)
    assert estado_planejado.params.beta0 == pytest.approx(params.beta0)


def test_buscas_comparam_custo_real_no_mesmo_par():
    cidade = cidade_teste_real(RAIZ / "data" / "cidade_real.json")
    resultado = comparar_buscas(cidade)
    par = resultado.loc[(resultado.origem == "R2") & (resultado.destino == "V4")]
    custos = par.set_index("algoritmo").custo

    assert set(custos.index) == {"bfs", "ucs", "astar"}
    assert "P" not in set(resultado.origem) | set(resultado.destino)
    assert custos["bfs"] > custos["ucs"]
    assert custos["astar"] == pytest.approx(custos["ucs"])
    assert par.loc[par.algoritmo == "ucs", "excesso_custo_vs_ucs"].iloc[0] == 0


def test_buscas_sem_divergencia_preservam_cabecalho():
    resultado = comparar_buscas(cidade_teste_real())
    assert resultado.empty
    assert list(resultado.columns) == [
        "origem", "destino", "algoritmo", "caminho", "custo",
        "excesso_custo_vs_ucs", "nos_expandidos", "tempo_mediano_s",
    ]


def test_cli_gera_todas_as_tabelas(tmp_path):
    main([
        "--seeds", "1",
        "--cidade", "data/cidade_teste.json",
        "--c-valores", "0", "1.8",
        "--beta-turno", "3",
        "--saida", str(tmp_path),
    ])
    for nome in (
        "resumo_politicas.csv", "regret_seeds.csv", "fome_regioes.csv",
        "obras.csv", "erros_nivel3.csv", "acoplamento_resumo.csv",
        "mudanca_beta_resumo.csv", "buscas_pares.csv", "manifesto.json",
        "vitorias.html", "acoplamento.html", "mudanca_beta.html", "buscas.html",
    ):
        assert (tmp_path / nome).exists()
    assert len(pd.read_csv(tmp_path / "acoplamento_resumo.csv")) == 8
    assert set(pd.read_csv(tmp_path / "mudanca_beta_resumo.csv").politica) == {
        "oraculo_atualizado", "oraculo_fixo", "nivel3"
    }
    assert list(pd.read_csv(tmp_path / "buscas_pares.csv").columns)
    manifesto = json.loads((tmp_path / "manifesto.json").read_text(encoding="utf-8"))
    assert manifesto["nivel3_turnos_aquecimento"] == 1
    assert manifesto["nivel3_limiar_mudanca_regime"] == pytest.approx(2.5)
