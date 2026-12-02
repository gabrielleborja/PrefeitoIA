"""Mapa esquemático da cidade para a interface."""

from html import escape

import plotly.graph_objects as go

from src.environment.cidade import Cidade, ID_PREFEITURA
from src.environment.state import CityState


CORES_REGIOES = {
    "vermelha": "#EF6964",
    "laranja": "#F4A64E",
    "azul": "#70A7F2",
    "verde": "#63C49A",
}
ORDEM_REGIOES = ("vermelha", "laranja", "azul", "verde")
FAIXAS_INTENSIDADE = (
    (0.05, "Abaixo de 5%", "#63C49A"),
    (0.10, "5% a 10%", "#D4C96C"),
    (0.20, "10% a 20%", "#F4A64E"),
    (float("inf"), "20% ou mais", "#EF6964"),
)


def formatar_inteiro(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


def criar_mapa_cidade(
    cidade: Cidade,
    estado: CityState | None = None,
    camada: str = "regioes",
) -> go.Figure:
    """Desenha o grafo com cores por região, fome ou proporção de infectados."""
    if camada not in {"regioes", "fome", "doenca"}:
        raise ValueError(f"Camada do mapa desconhecida: {camada}")
    if camada != "regioes" and estado is None:
        raise ValueError("A camada de fome ou doença exige um estado")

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

    if camada == "regioes":
        grupos = [
            (
                nome.capitalize(),
                CORES_REGIOES[nome],
                [
                    i for i, regiao in enumerate(cidade.regiao)
                    if cidade.regioes[regiao] == nome
                ],
            )
            for nome in ORDEM_REGIOES
        ]
    else:
        valores = estado.fome if camada == "fome" else estado.I / cidade.pop
        indices_por_faixa = [[] for _ in FAIXAS_INTENSIDADE]
        for i, valor in enumerate(valores):
            faixa = next(
                indice
                for indice, (limite, _, _) in enumerate(FAIXAS_INTENSIDADE)
                if valor < limite
            )
            indices_por_faixa[faixa].append(i)
        grupos = [
            (rotulo, cor, indices_por_faixa[i])
            for i, (_, rotulo, cor) in enumerate(FAIXAS_INTENSIDADE)
        ]

    for rotulo, cor, indices in grupos:
        if not indices:
            continue
        bairros = [cidade.ids[i] for i in indices]
        hovertext = []
        for i, bairro in zip(indices, bairros):
            regiao = cidade.regioes[cidade.regiao[i]]
            detalhes = (
                f"<b>{escape(bairro)}</b><br>Região {escape(regiao)}<br>"
                f"{formatar_inteiro(cidade.pop[i])} habitantes"
            )
            if estado is not None:
                fome = f"{estado.fome[i]:.1%}".replace(".", ",")
                infectados = f"{estado.I[i] / cidade.pop[i]:.1%}".replace(".", ",")
                detalhes += (
                    f"<br>Índice de fome: {fome}"
                    f"<br>Infectados reais: {formatar_inteiro(estado.I[i])} "
                    f"({infectados})"
                )
            hovertext.append(detalhes)

        figura.add_trace(
            go.Scatter(
                x=[grafo.nodes[bairro]["pos"][0] for bairro in bairros],
                y=[grafo.nodes[bairro]["pos"][1] for bairro in bairros],
                mode="markers+text",
                name=rotulo,
                text=bairros,
                textposition="middle center",
                textfont={"color": "#101319", "size": 12},
                marker={
                    "color": cor,
                    "size": 35,
                    "line": {"color": "#101319", "width": 2},
                },
                hovertext=hovertext,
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
