"""Entrada da interface do Prefeito IA em Streamlit."""

from html import escape
from pathlib import Path

import streamlit as st

from src.environment.cidade import carregar_cidade
from src.environment.fome import fome_media
from src.environment.params import carregar_params
from src.environment.state import estado_inicial
from src.utils import criar_rng


CAMINHO_CIDADE = Path(__file__).resolve().parents[1] / "data" / "cidade_real.json"
CORES_REGIOES = {
    "vermelha": "#EF6964",
    "laranja": "#F4A64E",
    "verde": "#63C49A",
    "azul": "#70A7F2",
}
ORDEM_REGIOES = ("vermelha", "laranja", "azul", "verde")
PREFEITOS = {
    "reativo": "Reativo",
    "guloso": "Guloso",
    "oraculo": "Oráculo",
    "nivel3": "Nível 3",
}
ALGORITMOS = {"astar": "A*", "ucs": "UCS", "bfs": "BFS"}
PRIORIDADES = {
    "mais_proximos": "Mais próximos",
    "mais_infectados": "Mais infectados",
}

ESTILOS = """
<style>
.prefeito-lead {
    color: #C5CBD4;
    font-size: 1.08rem;
    line-height: 1.6;
    max-width: 43rem;
    margin: 0 0 1.2rem;
}
.prefeito-region {
    align-items: center;
    border-bottom: 1px solid #353C49;
    display: flex;
    gap: 0.85rem;
    padding: 0.9rem 0;
}
.prefeito-region:last-child { border-bottom: 0; }
.prefeito-region-dot {
    border-radius: 50%;
    flex: none;
    height: 0.7rem;
    width: 0.7rem;
}
.prefeito-region-name { flex: 1; font-weight: 650; }
.prefeito-region-count { color: #BEC5CF; font-size: 0.85rem; }
.prefeito-region-pop { font-variant-numeric: tabular-nums; font-weight: 650; }
</style>
"""


def _formatar_inteiro(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


def _mostrar_regioes(cidade) -> None:
    for nome in ORDEM_REGIOES:
        indice = cidade.regioes.index(nome)
        bairros = cidade.regiao == indice
        quantidade = int(bairros.sum())
        populacao = _formatar_inteiro(cidade.pop[bairros].sum())
        cor = CORES_REGIOES[nome]
        st.html(
            '<div class="prefeito-region">'
            f'<span class="prefeito-region-dot" style="background:{cor}"></span>'
            f'<span class="prefeito-region-name">{escape(nome.capitalize())}</span>'
            f'<span class="prefeito-region-count">{quantidade} bairros</span>'
            f'<span class="prefeito-region-pop">{populacao} hab.</span>'
            "</div>"
        )


st.set_page_config(page_title="Prefeito IA", layout="wide")
st.html(ESTILOS)

cidade = carregar_cidade(CAMINHO_CIDADE)
params = carregar_params()

st.title("Prefeito IA")
st.html(
    '<p class="prefeito-lead">Uma cidade em crise. Escolha a estratégia que vai '
    "guiar os próximos turnos e acompanhe o que acontece em cada bairro.</p>"
)

resumo = st.empty()
configuracao, panorama = st.columns([1, 1.1], gap="large")

with configuracao:
    st.subheader("Prepare o cenário")
    with st.form("configurar_cenario"):
        prefeito = st.selectbox(
            "Prefeito",
            options=list(PREFEITOS),
            format_func=PREFEITOS.__getitem__,
        )
        seed = st.number_input("Seed", min_value=0, value=0, step=1)
        algoritmo = st.selectbox(
            "Busca das rotas",
            options=list(ALGORITMOS),
            format_func=ALGORITMOS.__getitem__,
        )
        prioridade = st.selectbox(
            "Prioridade da Saúde",
            options=list(PRIORIDADES),
            format_func=PRIORIDADES.__getitem__,
        )
        preparar = st.form_submit_button("Preparar cenário", type="primary")

    if preparar:
        st.session_state["configuracao_cenario"] = {
            "prefeito": prefeito,
            "seed": int(seed),
            "algoritmo": algoritmo,
            "prioridade": prioridade,
        }

with panorama:
    st.subheader("A cidade")
    st.caption(
        f"{cidade.n} bairros · {len(cidade.regioes)} regiões · "
        f"{_formatar_inteiro(cidade.pop.sum())} habitantes"
    )
    _mostrar_regioes(cidade)

if "configuracao_cenario" in st.session_state:
    escolha = st.session_state["configuracao_cenario"]
    estado = estado_inicial(cidade, params, criar_rng(escolha["seed"]))

    with resumo.container():
        st.subheader("Cenário preparado")
        st.caption(
            f"{PREFEITOS[escolha['prefeito']]} · seed {escolha['seed']} · "
            f"busca {ALGORITMOS[escolha['algoritmo']]} · "
            f"Saúde: {PRIORIDADES[escolha['prioridade']].lower()}"
        )
        turno, saldo, fome = st.columns(3)
        turno.metric("Turno", f"{estado.turno} / {params.turnos_max}")
        saldo.metric("Saldo inicial", f"R$ {_formatar_inteiro(estado.saldo)}")
        fome.metric(
            "Fome média", f"{fome_media(estado, cidade):.1%}".replace(".", ",")
        )
        st.divider()
