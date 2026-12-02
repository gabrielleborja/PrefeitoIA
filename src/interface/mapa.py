"""Mapa esquemático da cidade para a interface."""

from html import escape

import plotly.graph_objects as go

from src.environment.cidade import Cidade, ID_PREFEITURA


CORES_REGIOES = {
    "vermelha": "#EF6964",
    "laranja": "#F4A64E",
    "azul": "#70A7F2",
    "verde": "#63C49A",
}
ORDEM_REGIOES = ("vermelha", "laranja", "azul", "verde")


def formatar_inteiro(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


def criar_mapa_cidade(cidade: Cidade) -> go.Figure:
    """Desenha bairros, prefeitura e conexões a partir do grafo da cidade."""
    grafo = cidade.grafo
    figura = go.Figure()

    x_arestas: list[float | None] = []
    y_arestas: list[float | None] = []
    for origem, destino in grafo.edges:
        x_origem, y_origem = grafo.nodes[origem]["pos"]
        x_destino, y_destino = grafo.nodes[destino]["pos"]
        x_arestas.extend((x_origem, x_destino, None))
        y_arestas.extend((y_origem, y_destino, None))

    figura.add_trace(
        go.Scatter(
            x=x_arestas,
            y=y_arestas,
            mode="lines",
            line={"color": "#738092", "width": 2},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    for nome in ORDEM_REGIOES:
        bairros = [bairro for bairro in cidade.ids if grafo.nodes[bairro]["regiao"] == nome]
        figura.add_trace(
            go.Scatter(
                x=[grafo.nodes[bairro]["pos"][0] for bairro in bairros],
                y=[grafo.nodes[bairro]["pos"][1] for bairro in bairros],
                mode="markers+text",
                name=nome.capitalize(),
                text=bairros,
                textposition="middle center",
                textfont={"color": "#101319", "size": 12},
                marker={
                    "color": CORES_REGIOES[nome],
                    "size": 35,
                    "line": {"color": "#101319", "width": 2},
                },
                hovertext=[
                    f"<b>{escape(bairro)}</b><br>Região {nome}<br>"
                    f"{formatar_inteiro(grafo.nodes[bairro]['pop'])} habitantes"
                    for bairro in bairros
                ],
                hovertemplate="%{hovertext}<extra></extra>",
            )
        )

    x_prefeitura, y_prefeitura = grafo.nodes[ID_PREFEITURA]["pos"]
    figura.add_trace(
        go.Scatter(
            x=[x_prefeitura],
            y=[y_prefeitura],
            mode="markers+text",
            name="Prefeitura",
            text=["P"],
            textposition="middle center",
            textfont={"color": "#101319", "size": 13},
            marker={
                "color": "#F6C94C",
                "size": 40,
                "symbol": "square",
                "line": {"color": "#101319", "width": 2},
            },
            hovertemplate="<b>Prefeitura</b><br>Origem das rotas<extra></extra>",
        )
    )

    posicoes = [grafo.nodes[no]["pos"] for no in grafo.nodes]
    x_min = min(pos[0] for pos in posicoes)
    x_max = max(pos[0] for pos in posicoes)
    y_min = min(pos[1] for pos in posicoes)
    y_max = max(pos[1] for pos in posicoes)
    margem_x = max(40, (x_max - x_min) * 0.08)
    margem_y = max(40, (y_max - y_min) * 0.08)

    figura.update_layout(
        height=520,
        margin={"l": 12, "r": 12, "t": 14, "b": 38},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#171D26",
        font={"color": "#F4F1E9"},
        hoverlabel={"bgcolor": "#252D39", "font_color": "#F4F1E9"},
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.03, "yanchor": "top"},
        xaxis={"visible": False, "range": [x_min - margem_x, x_max + margem_x], "fixedrange": True},
        yaxis={"visible": False, "range": [y_max + margem_y, y_min - margem_y], "fixedrange": True},
    )
    return figura
