"""Entrada da interface do Prefeito IA em Streamlit."""

from html import escape
from pathlib import Path

import streamlit as st

from src.environment.cidade import carregar_cidade
from src.environment.fome import fome_media
from src.environment.params import carregar_params
from src.environment.state import estado_inicial
from src.interface.mapa import CORES_REGIOES, ORDEM_REGIOES, criar_mapa_cidade, formatar_inteiro
from src.utils import criar_rng


CAMINHO_CIDADE = Path(__file__).resolve().parents[1] / "data" / "cidade_real.json"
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


def _mostrar_regioes(cidade) -> None:
    for nome in ORDEM_REGIOES:
        indice = cidade.regioes.index(nome)
        bairros = cidade.regiao == indice
        quantidade = int(bairros.sum())
        populacao = formatar_inteiro(cidade.pop[bairros].sum())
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
configuracao, panorama = st.columns([0.9, 1.5], gap="large")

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

    st.subheader("Regiões")
    st.caption(
        f"{cidade.n} bairros · {len(cidade.regioes)} regiões · "
        f"{formatar_inteiro(cidade.pop.sum())} habitantes"
    )
    _mostrar_regioes(cidade)

escolha = st.session_state.get("configuracao_cenario")
estado = estado_inicial(cidade, params, criar_rng(escolha["seed"])) if escolha is not None else None

with panorama:
    st.subheader("Mapa da cidade")
    if estado is None:
        camada = "regioes"
        st.caption("Prepare o cenário para visualizar fome e doença em cada bairro.")
    else:
        camada = st.segmented_control(
            "Visualizar",
            options=["regioes", "fome", "doenca"],
            default="regioes",
            required=True,
            format_func={
                "regioes": "Regiões",
                "fome": "Fome",
                "doenca": "Doença",
            }.__getitem__,
        )
        st.caption(
            "As cores mostram o índice de fome ou a porcentagem de infectados por bairro. "
            "Passe o cursor para ver os valores exatos."
            if camada != "regioes"
            else "Cada linha representa uma conexão entre bairros. "
            "Passe o cursor para ver os dados de cada bairro."
        )
    st.plotly_chart(
        criar_mapa_cidade(cidade, estado, camada),
        width="stretch",
        config={"displayModeBar": False},
        alt=f"Mapa da cidade com bairros coloridos por {camada}, prefeitura e conexões.",
    )

if estado is not None:
    with resumo.container():
        st.subheader("Cenário preparado")
        st.caption(
            f"{PREFEITOS[escolha['prefeito']]} · seed {escolha['seed']} · "
            f"busca {ALGORITMOS[escolha['algoritmo']]} · "
            f"Saúde: {PRIORIDADES[escolha['prioridade']].lower()}"
        )
        turno, saldo, fome = st.columns(3)
        turno.metric("Turno", f"{estado.turno} / {params.turnos_max}")
        saldo.metric("Saldo inicial", f"R$ {formatar_inteiro(estado.saldo)}")
        fome.metric(
            "Fome média", f"{fome_media(estado, cidade):.1%}".replace(".", ",")
        )
        st.divider()
