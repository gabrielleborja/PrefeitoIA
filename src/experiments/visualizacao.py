"""Gráficos interativos das tabelas da T30."""

import argparse
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go


def gerar_graficos(saida: Path, turno_mudanca: int) -> None:
    """Lê os CSVs da análise e salva quatro gráficos HTML independentes."""
    resumo = pd.read_csv(saida / "resumo_politicas.csv")
    varredura = pd.read_csv(saida / "acoplamento_resumo.csv")
    beta = pd.read_csv(saida / "mudanca_beta_turnos.csv")
    buscas = pd.read_csv(saida / "buscas_pares.csv")

    figura = go.Figure()
    figura.add_bar(
        x=resumo.prefeito,
        y=100 * resumo.taxa_vitoria,
        error_y={
            "type": "data",
            "array": 100 * (resumo.ic95_vitoria_superior - resumo.taxa_vitoria),
            "arrayminus": 100 * (resumo.taxa_vitoria - resumo.ic95_vitoria_inferior),
        },
        marker_color=["#70A7F2", "#F4A64E", "#63C49A", "#EF6964"],
    )
    figura.update_layout(
        title=f"Vitórias em {int(resumo.episodios.iloc[0])} seeds (IC de Wilson 95%)",
        xaxis_title="Prefeito", yaxis_title="Vitórias (%)", yaxis_range=[0, 110],
    )
    figura.write_html(saida / "vitorias.html", include_plotlyjs=True)

    figura = go.Figure()
    for nome, grupo in varredura.groupby("prefeito"):
        figura.add_scatter(
            x=grupo.c,
            y=100 * grupo.regiao_critica_fracao_media,
            mode="lines+markers",
            name=nome,
        )
    figura.update_layout(
        title="Região crítica: fração média dos turnos observados",
        xaxis_title="Acoplamento c", yaxis_title="Turnos com região crítica (%)",
    )
    figura.write_html(saida / "acoplamento.html", include_plotlyjs=True)

    nivel3 = beta.loc[beta.politica == "nivel3"]
    serie = nivel3.groupby("turno", as_index=False).agg(
        beta_real=("beta0_real", "mean"),
        beta_est=("beta0_est", "mean"),
        episodios=("seed", "size"),
    )
    figura = go.Figure()
    figura.add_scatter(x=serie.turno + 1, y=serie.beta_real, name="β₀ real")
    figura.add_scatter(x=serie.turno + 1, y=serie.beta_est, name="β₀ estimado pelo Nível 3")
    figura.add_vline(x=turno_mudanca + 1, line_dash="dash", line_color="#EF6964")
    figura.update_layout(
        title="Mudança de β₀ e adaptação do Nível 3 (média dos episódios ativos)",
        xaxis_title="Turno", yaxis_title="β₀",
    )
    figura.write_html(saida / "mudanca_beta.html", include_plotlyjs=True)

    figura = go.Figure()
    if not buscas.empty:
        resumo_buscas = buscas.groupby("algoritmo", as_index=False).agg(
            custo_medio=("custo", "mean"),
        )
        figura.add_bar(
            x=resumo_buscas.algoritmo,
            y=resumo_buscas.custo_medio,
            name="Custo médio",
        )
    figura.update_layout(
        title="Custo dos caminhos nos pares com divergência",
        xaxis_title="Algoritmo", yaxis_title="Distância média",
    )
    figura.write_html(saida / "buscas.html", include_plotlyjs=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Gera gráficos HTML da T30")
    parser.add_argument("saida", type=Path)
    parser.add_argument("--beta-turno", type=int, default=6)
    args = parser.parse_args(argv)
    gerar_graficos(args.saida, args.beta_turno - 1)


if __name__ == "__main__":
    main()
