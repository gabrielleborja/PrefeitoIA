"""Gráficos de evolução de um episódio na interface."""

import plotly.graph_objects as go

from src.environment.cidade import Cidade
from src.interface.mapa import CORES_REGIOES


def _estilizar(figura: go.Figure, turno_final: int, eixo_y: str) -> go.Figure:
    figura.update_layout(
        height=340,
        margin={"l": 12, "r": 12, "t": 68, "b": 32},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#F4F1E9"},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        xaxis={
            "title": "Turno",
            "range": [-0.2, max(1, turno_final) + 0.2],
            "dtick": max(1, turno_final // 10),
            "gridcolor": "#353C49",
        },
        yaxis={"title": eixo_y, "gridcolor": "#353C49", "rangemode": "tozero"},
    )
    return figura


def criar_grafico_infectados(historico: list[dict], limite: float) -> go.Figure:
    turnos = [registro["turno"] + 1 for registro in historico]
    figura = go.Figure()
    for nome, chave, cor in (
        ("Reais ao fim", "infectados_reais", "#EF6964"),
        ("Estimados no início", "infectados_estimados", "#70A7F2"),
    ):
        figura.add_trace(
            go.Scatter(
                x=turnos,
                y=[registro[chave] for registro in historico],
                mode="lines+markers",
                name=nome,
                line={"color": cor, "width": 3},
            )
        )
    figura.add_hline(
        y=limite,
        line_color="#F4A64E",
        line_dash="dot",
    )
    return _estilizar(figura, len(historico), "Pessoas")


def criar_grafico_saldo(historico: list[dict], saldo_inicial: float) -> go.Figure:
    turnos = [0] + [registro["turno"] + 1 for registro in historico]
    saldos = [saldo_inicial] + [registro["saldo"] for registro in historico]
    figura = go.Figure()
    figura.add_trace(
        go.Scatter(
            x=turnos,
            y=saldos,
            mode="lines+markers",
            name="Saldo",
            line={"color": "#F6C94C", "width": 3},
        )
    )
    obras = [registro for registro in historico if registro["obra"] is not None]
    if obras:
        figura.add_trace(
            go.Scatter(
                x=[registro["turno"] + 1 for registro in obras],
                y=[registro["saldo"] for registro in obras],
                mode="markers",
                name="Obra construída",
                marker={"color": "#63C49A", "size": 13, "symbol": "diamond"},
                text=[
                    f"{registro['obra'][0].capitalize()} na região "
                    f"{registro['obra'][1].capitalize()}"
                    for registro in obras
                ],
                hovertemplate="%{text}<br>Saldo: R$ %{y:,.0f}<extra></extra>",
            )
        )
    figura.add_hline(y=0, line_color="#EF6964", line_dash="dot")
    return _estilizar(figura, len(historico), "R$")


def criar_grafico_fome(
    historico: list[dict],
    cidade: Cidade,
    fome_regional: dict[int, tuple[float, ...]],
    limite: float,
) -> go.Figure:
    turnos = sorted(fome_regional)
    figura = go.Figure()
    for indice, nome in enumerate(cidade.regioes):
        figura.add_trace(
            go.Scatter(
                x=turnos,
                y=[fome_regional[turno][indice] for turno in turnos],
                mode="lines+markers",
                name=nome.capitalize(),
                line={"color": CORES_REGIOES[nome], "width": 2},
            )
        )
    populacao_regional = [
        float(cidade.pop[cidade.regiao == i].sum())
        for i in range(len(cidade.regioes))
    ]
    total = sum(populacao_regional)
    fome_inicial = sum(
        fome_regional[0][i] * populacao_regional[i]
        for i in range(len(cidade.regioes))
    ) / total
    figura.add_trace(
        go.Scatter(
            x=[0] + [registro["turno"] + 1 for registro in historico],
            y=[fome_inicial] + [registro["fome_media"] for registro in historico],
            mode="lines+markers",
            name="Cidade",
            line={"color": "#F4F1E9", "width": 3},
        )
    )
    figura.add_hline(
        y=limite,
        line_color="#EF6964",
        line_dash="dot",
    )
    figura = _estilizar(figura, len(historico), "Fome")
    maior_valor = max(limite, *(max(fome_regional[turno]) for turno in turnos))
    figura.update_yaxes(tickformat=".0%", range=[0, min(1.0, maior_valor * 1.2)])
    return figura
