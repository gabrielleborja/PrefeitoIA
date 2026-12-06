"""Testes do script de experimentos (src/experiments/run.py)."""
import pandas as pd

from src.experiments.run import main, rodar_episodio
from tests.helpers import cidade_teste_real, params_reais

CHAVES_RESUMO = {
    "prefeito", "seed", "fim", "venceu", "turnos", "infectados_acumulados",
    "infectados_finais", "fome_maxima", "saldo_final", "gasto_total", "obras",
    "tempo_s", "beta0_est", "acoplamento_fome_est", "contagio_vizinhos_est",
}


def test_rodar_episodio_devolve_resumo_e_turnos():
    resumo, turnos = rodar_episodio(cidade_teste_real(), params_reais(), "reativo", seed=0)

    assert set(resumo) == CHAVES_RESUMO
    assert resumo["turnos"] == len(turnos)
    assert all(t["prefeito"] == "reativo" and t["seed"] == 0 for t in turnos)


def test_nivel3_registra_as_estimativas():
    resumo, _ = rodar_episodio(cidade_teste_real(), params_reais(), "nivel3", seed=0)
    assert resumo["beta0_est"] is not None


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