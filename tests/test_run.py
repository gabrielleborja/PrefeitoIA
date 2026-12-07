"""Testes do script de experimentos (src/experiments/run.py)."""
import pandas as pd
import pytest

from src.experiments.run import main, rodar_episodio
from tests.helpers import RAIZ, cidade_teste_real, params_reais

CHAVES_RESUMO = {
    "prefeito", "seed", "fim", "venceu", "turnos", "infectados_acumulados",
    "infectados_finais", "fome_maxima", "saldo_final", "gasto_total", "obras",
    "tempo_s", "beta0_est", "acoplamento_fome_est", "contagio_vizinhos_est",
    "gasto_alimentacao", "gasto_saude", "custo_manutencao", "custo_obras",
    "desigualdade_fome_maxima", "distancia_rotas", "nos_expandidos_rotas",
    "tempo_rotas_s", "ordem_obras",
}


def test_rodar_episodio_devolve_resumo_e_turnos():
    resumo, turnos = rodar_episodio(cidade_teste_real(), params_reais(), "reativo", seed=0)

    assert set(resumo) == CHAVES_RESUMO
    assert resumo["turnos"] == len(turnos)
    assert all(t["prefeito"] == "reativo" and t["seed"] == 0 for t in turnos)


def test_nivel3_registra_as_estimativas():
    params = params_reais()
    resumo, turnos = rodar_episodio(cidade_teste_real(), params, "nivel3", seed=0)
    assert resumo["beta0_est"] is not None
    assert any(linha["erro_abs_beta0"] is not None for linha in turnos)
    for linha in turnos:
        assert linha["erro_abs_beta0"] == abs(linha["beta0_est"] - params.beta0)
        assert linha["erro_abs_acoplamento_fome"] == abs(
            linha["acoplamento_fome_est"] - params.acoplamento_fome
        )


def test_metricas_financeiras_e_regionais_batem_com_o_episodio():
    cidade = cidade_teste_real(RAIZ / "data" / "cidade_real.json")
    params = params_reais()
    resumo, turnos = rodar_episodio(cidade, params, "guloso", seed=8)

    assert resumo["obras"] > 0
    assert resumo["custo_obras"] > 0
    assert resumo["gasto_total"] == sum(t["gasto_total_turno"] for t in turnos)
    assert resumo["saldo_final"] == pytest.approx(
        params.saldo_inicial
        + sum(t["arrecadacao"] for t in turnos)
        - resumo["gasto_total"]
    )
    for linha in turnos:
        fomes = [linha[f"fome_{nome}"] for nome in cidade.regioes]
        populacoes = [cidade.pop[cidade.regiao == i].sum() for i in range(len(cidade.regioes))]
        fome_ponderada = sum(f * p for f, p in zip(fomes, populacoes)) / sum(populacoes)
        assert linha["fome_media"] == pytest.approx(fome_ponderada)
        assert linha["desigualdade_fome"] == pytest.approx(max(fomes) - min(fomes))


def test_main_gera_os_dois_csvs(tmp_path):
    main([
        "--seeds", "1", "--prefeitos", "reativo", "guloso",
        "--cidade", "data/cidade_teste.json", "--saida", str(tmp_path),
    ])

    episodios = pd.read_csv(tmp_path / "episodios.csv")
    turnos = pd.read_csv(tmp_path / "turnos.csv")
    assert len(episodios) == 2
    assert set(episodios["prefeito"]) == {"reativo", "guloso"}
    assert len(turnos) == episodios["turnos"].sum()
