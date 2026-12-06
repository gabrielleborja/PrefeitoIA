"""Testes do módulo de calibração e das flags de calibração em src/experiments/run.py."""

import pandas as pd
import pytest

from src.environment.params import carregar_params
from src.experiments.calibracao import (
    formatar_relatorio_calibracao,
    gerar_combinacoes_grade,
    interpretar_grade,
    interpretar_substituicoes,
    resumir_rodada_calibracao,
    salvar_params_yaml,
    verificar_economia_obras,
)
from src.experiments.run import main
from tests.helpers import cidade_teste_real, params_reais


def test_interpretar_substituicoes_converte_int_e_float_e_valida_erros():
    ov = interpretar_substituicoes(
        ["beta0=0.35", "duracao_imunidade=6", "arrecadacao_base=22000"]
    )
    assert ov == {
        "beta0": pytest.approx(0.35),
        "duracao_imunidade": 6,
        "arrecadacao_base": pytest.approx(22000.0),
    }
    assert isinstance(ov["duracao_imunidade"], int)
    assert interpretar_substituicoes(None) == {}

    with pytest.raises(ValueError, match="Formato inválido"):
        interpretar_substituicoes(["beta0_sem_igual"])
    with pytest.raises(ValueError, match="desconhecido"):
        interpretar_substituicoes(["parametro_inexistente=1.0"])
    with pytest.raises(ValueError, match="duracao_imunidade"):
        interpretar_substituicoes(["duracao_imunidade=3.5"])


def test_interpretar_grade_e_produto_cartesiano():
    grade = interpretar_grade(["beta0=0.30,0.35", "turnos_max=20,30"])
    assert grade == {"beta0": [0.30, 0.35], "turnos_max": [20, 30]}
    assert all(isinstance(v, int) for v in grade["turnos_max"])

    combinacoes = gerar_combinacoes_grade(grade)
    assert len(combinacoes) == 4
    assert {"beta0": 0.30, "turnos_max": 20} in combinacoes
    assert {"beta0": 0.35, "turnos_max": 30} in combinacoes
    assert gerar_combinacoes_grade({}) == [{}]

    with pytest.raises(ValueError, match="Formato inválido"):
        interpretar_grade(["beta0:0.30,0.35"])
    with pytest.raises(ValueError, match="Lista vazia"):
        interpretar_grade(["beta0= , "])


def test_resumir_rodada_calibracao_detecta_cenario_equilibrado_e_desequilibrado():
    cidade = cidade_teste_real()
    params = params_reais()

    # Cenário equilibrado: reativo vence às vezes (50%), nível 3 e oráculo vencem sempre (100%)
    episodios_ok = [
        {"prefeito": "reativo", "seed": 0, "fim": "vitoria", "venceu": True, "turnos": 20, "infectados_acumulados": 15000.0, "fome_maxima": 0.35, "saldo_final": 5000.0, "obras": 0},
        {"prefeito": "reativo", "seed": 1, "fim": "infectados", "venceu": False, "turnos": 25, "infectados_acumulados": 35000.0, "fome_maxima": 0.38, "saldo_final": 2000.0, "obras": 0},
        {"prefeito": "guloso", "seed": 0, "fim": "infectados", "venceu": False, "turnos": 10, "infectados_acumulados": 30000.0, "fome_maxima": 0.30, "saldo_final": 1000.0, "obras": 1},
        {"prefeito": "guloso", "seed": 1, "fim": "vitoria", "venceu": True, "turnos": 22, "infectados_acumulados": 18000.0, "fome_maxima": 0.32, "saldo_final": 4000.0, "obras": 1},
        {"prefeito": "nivel3", "seed": 0, "fim": "vitoria", "venceu": True, "turnos": 15, "infectados_acumulados": 6000.0, "fome_maxima": 0.22, "saldo_final": 12000.0, "obras": 0},
        {"prefeito": "nivel3", "seed": 1, "fim": "vitoria", "venceu": True, "turnos": 16, "infectados_acumulados": 7000.0, "fome_maxima": 0.24, "saldo_final": 11000.0, "obras": 0},
        {"prefeito": "oraculo", "seed": 0, "fim": "vitoria", "venceu": True, "turnos": 14, "infectados_acumulados": 5500.0, "fome_maxima": 0.18, "saldo_final": 14000.0, "obras": 0},
        {"prefeito": "oraculo", "seed": 1, "fim": "vitoria", "venceu": True, "turnos": 15, "infectados_acumulados": 6200.0, "fome_maxima": 0.19, "saldo_final": 13000.0, "obras": 0},
    ]
    diag_ok = resumir_rodada_calibracao(
        episodios_ok, cidade, params, substituicoes={"beta0": 0.35}
    )
    assert diag_ok["cenario_equilibrado"] is True
    assert diag_ok["param_beta0"] == pytest.approx(0.35)
    texto = formatar_relatorio_calibracao(diag_ok)
    assert "APROVADO (equilibrado)" in texto
    assert "beta0=0.35" in texto

    # Cenário trivial demais: reativo vence 100% -> fora da faixa de calibração
    episodios_triviais = [{**ep, "fim": "vitoria", "venceu": True} for ep in episodios_ok]
    diag_trivial = resumir_rodada_calibracao(episodios_triviais, cidade, params)
    assert diag_trivial["reativo_na_faixa"] is False
    assert diag_trivial["cenario_equilibrado"] is False
    assert diag_ok["score_calibracao"] > diag_trivial["score_calibracao"]

    eco = verificar_economia_obras(cidade, params)
    assert eco["nao_cabe_todas_no_inicio"] is True
    assert eco["obra_exige_poupar_turno"] is True


def test_run_com_flag_param_e_calibrar_por_rodada_e_grade(tmp_path):
    # 1) Rodada normal de run.py aceitando --param por linha de comando
    saida_param = tmp_path / "rodada_param"
    main([
        "--seeds", "1",
        "--prefeitos", "reativo",
        "--cidade", "data/cidade_teste.json",
        "--param", "beta0=0.25", "turnos_max=10",
        "--saida", str(saida_param),
    ])
    assert (saida_param / "episodios.csv").exists()
    assert not (saida_param / "calibracao.csv").exists()

    # 2) Modo --calibrar com grade e salvamento do melhor YAML
    saida_cal = tmp_path / "rodada_calibrar"
    yaml_melhor = tmp_path / "melhor_cenario.yaml"
    main([
        "--calibrar",
        "--seeds", "1",
        "--prefeitos", "reativo", "oraculo",
        "--cidade", "data/cidade_teste.json",
        "--param", "turnos_max=12",
        "--grade", "beta0=0.25,0.40",
        "--salvar-melhor", str(yaml_melhor),
        "--saida", str(saida_cal),
    ])

    df_cal = pd.read_csv(saida_cal / "calibracao.csv")
    df_ep = pd.read_csv(saida_cal / "episodios.csv")
    assert len(df_cal) == 2
    assert set(df_cal["param_beta0"]) == {0.25, 0.40}
    assert len(df_ep) == 2  # 2 prefeitos x 1 seed da melhor configuração
    assert yaml_melhor.exists()

    carregado = carregar_params(yaml_melhor)
    assert carregado.turnos_max == 12
    assert carregado.beta0 in (0.25, 0.40)


def test_salvar_params_yaml_roundtrip(tmp_path):
    original = params_reais(beta0=0.33, acoplamento_fome=1.6)
    destino = tmp_path / "custom.yaml"
    salvar_params_yaml(original, destino)
    lido = carregar_params(destino)
    assert lido == original
