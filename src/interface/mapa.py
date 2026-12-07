"""Mapa esquemático da cidade para a interface."""

from collections.abc import Sequence
from html import escape

import plotly.graph_objects as go

from src.algorithms.rotas import ResultadoRota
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


def _marcar_instalacoes(figura: go.Figure, cidade: Cidade, estado: CityState) -> None:
    for indice in range(len(cidade.regioes)):
        bairro = cidade.ids[int(cidade.mediana[indice])]
        x, y = cidade.grafo.nodes[bairro]["pos"]
        for ativa, rotulo, cor, deslocamento in (
            (estado.deposito[indice], "DEP", "#F4A64E", 24),
            (estado.posto[indice], "POSTO", "#63C49A", -24),
        ):
            if ativa:
                figura.add_annotation(
                    x=x,
                    y=y,
                    xshift=40,
                    yshift=deslocamento,
                    text=f"<b>{rotulo}</b>",
                    showarrow=False,
                    bgcolor=cor,
                    bordercolor="#101319",
                    borderwidth=1,
                    borderpad=3,
                    font={"color": "#101319", "size": 11},
                )


def _desenhar_rotas(
    figura: go.Figure,
    cidade: Cidade,
    rotas: Sequence[ResultadoRota],
    *,
    nome: str,
    cor: str,
    traco: str,
) -> None:
    for rota in rotas:
        if len(rota.caminho) < 2:
            continue
        caminho = " → ".join(escape(bairro) for bairro in rota.caminho)
        figura.add_trace(
            go.Scatter(
                x=[cidade.grafo.nodes[bairro]["pos"][0] for bairro in rota.caminho],
                y=[cidade.grafo.nodes[bairro]["pos"][1] for bairro in rota.caminho],
                mode="lines",
                line={"color": cor, "width": 4, "dash": traco},
                hovertemplate=f"{nome}: {caminho}<extra></extra>",
                showlegend=False,
            )
        )


def criar_mapa_cidade(
    cidade: Cidade,
    estado: CityState | None = None,
    camada: str = "regioes",
    *,
    rotas_alimentacao: Sequence[ResultadoRota] = (),
    rotas_saude: Sequence[ResultadoRota] = (),
) -> go.Figure:
    """Desenha o grafo, as instalações e as rotas do último turno."""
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

    _desenhar_rotas(
        figura, cidade, rotas_alimentacao,
        nome="Alimentação", cor="#F6C94C", traco="dash",
    )
    _desenhar_rotas(
        figura, cidade, rotas_saude,
        nome="Saúde", cor="#70D7EA", traco="solid",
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
                if i == cidade.mediana[cidade.regiao[i]]:
                    if estado.deposito[cidade.regiao[i]]:
                        detalhes += "<br>Depósito construído"
                    if estado.posto[cidade.regiao[i]]:
                        detalhes += "<br>Posto de saúde construído"
            hovertext.append(detalhes)

        figura.add_trace(
            go.Scatter(
                x=[grafo.nodes[bairro]["pos"][0] for bairro in bairros],
                y=[grafo.nodes[bairro]["pos"][1] for bairro in bairros],
                mode="markers+text",
                name=rotulo,
                text=bairros,
                textposition="middle center",
                textfont={"color": "#F4F1E9" if camada == "regioes" else "#101319", "size": 12},
                marker={
                    "color": "#253140" if camada == "regioes" else cor,
                    "size": 40,
                    "line": {"color": cor if camada == "regioes" else "#101319", "width": 3},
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

    if estado is not None:
        _marcar_instalacoes(figura, cidade, estado)

    posicoes = [grafo.nodes[no]["pos"] for no in grafo.nodes]
    x_min = min(pos[0] for pos in posicoes)
    x_max = max(pos[0] for pos in posicoes)
    y_min = min(pos[1] for pos in posicoes)
    y_max = max(pos[1] for pos in posicoes)
    margem_x = max(40, (x_max - x_min) * 0.08)
    margem_y = max(40, (y_max - y_min) * 0.08)

    figura.update_layout(
        height=540,
        margin={"l": 12, "r": 12, "t": 14, "b": 12 if camada == "regioes" else 38},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#F4F1E9"},
        hoverlabel={"bgcolor": "#252D39", "font_color": "#F4F1E9"},
        showlegend=camada != "regioes",
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.03, "yanchor": "top"},
        xaxis={"visible": False, "range": [x_min - margem_x, x_max + margem_x], "fixedrange": True},
        yaxis={"visible": False, "range": [y_max + margem_y, y_min - margem_y], "fixedrange": True},
    )
    return figura
