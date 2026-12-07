"""Entrada da interface do Prefeito IA em Streamlit."""

from html import escape
from pathlib import Path
from time import monotonic
from typing import Callable

import streamlit as st

from src.environment.ambiente import Ambiente
from src.environment.cidade import Cidade, carregar_cidade
from src.environment.fome import fome_media
from src.environment.instalacoes import (
    custo_construcao,
    custo_manutencao_turno,
    local_instalacao,
)
from src.environment.params import carregar_params
from src.environment.state import CityState
from src.interface.graficos import (
    criar_grafico_fome,
    criar_grafico_infectados,
    criar_grafico_saldo,
)
from src.interface.mapa import CORES_REGIOES, ORDEM_REGIOES, criar_mapa_cidade, formatar_inteiro
from src.interface.simulacao import avancar_comparacao, criar_ambiente, criar_comparacao


CAMINHO_CIDADE = Path(__file__).resolve().parents[1] / "data" / "cidade_real.json"
INTERVALOS_TURNO = {
    "Rápida (0,4 s)": 0.4,
    "Normal (0,8 s)": 0.8,
    "Lenta (1,5 s)": 1.5,
}
VELOCIDADE_PADRAO = "Rápida (0,4 s)"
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
MENSAGENS_FIM = {
    "fome": "A cidade perdeu: a fome média passou do limite.",
    "infectados": "A cidade perdeu: o total de infectados passou do limite.",
    "saldo": "A cidade perdeu: o saldo ficou negativo.",
    "tempo": "A cidade perdeu: o prazo terminou antes de erradicar a doença.",
    "vitoria": "Vitória: a doença foi erradicada da cidade.",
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
    display: grid;
    gap: 0.5rem;
    grid-template-columns: minmax(0, 1fr) 4.7rem 5.5rem;
    padding: 0.85rem 0;
}
.prefeito-region:last-child { border-bottom: 0; }
.prefeito-region-main { align-items: center; display: flex; gap: 0.7rem; min-width: 0; }
.prefeito-region-dot {
    border-radius: 50%;
    flex: none;
    height: 0.7rem;
    width: 0.7rem;
}
.prefeito-region-name { display: block; font-weight: 650; }
.prefeito-region-meta { color: #BEC5CF; display: block; font-size: 0.76rem; }
.prefeito-region-stat { font-variant-numeric: tabular-nums; text-align: right; }
.prefeito-region-stat strong { display: block; font-size: 0.98rem; }
.prefeito-region-stat span { color: #BEC5CF; display: block; font-size: 0.72rem; }
.prefeito-region-obra {
    border-radius: 0.3rem;
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 650;
    margin: 0.3rem 0.25rem 0 0;
    padding: 0.1rem 0.35rem;
}
.prefeito-region-obra--deposito { background: #55412C; color: #FFD19B; }
.prefeito-region-obra--posto { background: #25473C; color: #A5E7C8; }
</style>
"""


def _mostrar_regioes(cidade: Cidade, estado: CityState | None) -> None:
    linhas = []
    for nome in ORDEM_REGIOES:
        indice = cidade.regioes.index(nome)
        bairros = cidade.regiao == indice
        quantidade = int(bairros.sum())
        populacao = float(cidade.pop[bairros].sum())
        cor = CORES_REGIOES[nome]
        fome = "—"
        infectados = "—"
        obras = ""
        if estado is not None:
            fome = f"{cidade.pop[bairros] @ estado.fome[bairros] / populacao:.1%}".replace(".", ",")
            infectados = f"{estado.I[bairros].sum() / populacao:.1%}".replace(".", ",")
            if estado.deposito[indice]:
                obras += (
                    '<span class="prefeito-region-obra '
                    'prefeito-region-obra--deposito">Depósito</span>'
                )
            if estado.posto[indice]:
                obras += (
                    '<span class="prefeito-region-obra '
                    'prefeito-region-obra--posto">Posto</span>'
                )
        linhas.append(
            '<div class="prefeito-region">'
            '<div class="prefeito-region-main">'
            f'<span class="prefeito-region-dot" style="background:{cor}"></span>'
            '<div>'
            f'<span class="prefeito-region-name">{escape(nome.capitalize())}</span>'
            f'<span class="prefeito-region-meta">{quantidade} bairros · '
            f'{formatar_inteiro(populacao)} hab.</span>'
            f'{obras}'
            '</div></div>'
            f'<div class="prefeito-region-stat"><strong>{fome}</strong><span>Fome</span></div>'
            f'<div class="prefeito-region-stat"><strong>{infectados}</strong>'
            '<span>Infectados</span></div>'
            "</div>"
        )
    st.html('<div class="prefeito-regions">' + "".join(linhas) + "</div>")


def _fome_por_regiao(cidade: Cidade, estado: CityState) -> tuple[float, ...]:
    medias = []
    for indice in range(len(cidade.regioes)):
        bairros = cidade.regiao == indice
        medias.append(float(cidade.pop[bairros] @ estado.fome[bairros] / cidade.pop[bairros].sum()))
    return tuple(medias)


def _avancar_turno(ambiente: Ambiente) -> None:
    ambiente.step()
    st.session_state["fome_regional"][ambiente.estado.turno] = _fome_por_regiao(
        ambiente.cidade, ambiente.estado
    )


def _reagendar_turno() -> None:
    if st.session_state.get("execucao_automatica"):
        velocidade = st.session_state["velocidade_turnos"]
        st.session_state["proximo_turno_em"] = monotonic() + INTERVALOS_TURNO[velocidade]


def _controles_reproducao(
    avancar: Callable[[], None], terminou: Callable[[], bool], intervalo_turno: float
) -> None:
    em_execucao = st.session_state.get("execucao_automatica", False)
    manual, automatico, _ = st.columns([1, 1, 3], gap="small")
    with manual:
        if st.button(
            "Avançar turno", type="primary", disabled=terminou() or em_execucao
        ):
            avancar()
            st.rerun(scope="fragment")
    with automatico:
        if st.button(
            "Pausar" if em_execucao else "Reproduzir turnos",
            disabled=terminou(),
            help="Avança o primeiro turno imediatamente e segue na velocidade escolhida.",
        ):
            st.session_state["execucao_automatica"] = not em_execucao
            if not em_execucao:
                st.session_state["proximo_turno_em"] = monotonic()
            st.rerun()

    if em_execucao and monotonic() >= st.session_state.get("proximo_turno_em", 0):
        avancar()
        st.session_state["proximo_turno_em"] = monotonic() + intervalo_turno
        if terminou():
            st.session_state["execucao_automatica"] = False
            st.rerun()


def _mostrar_agente_comparacao(
    nome: str, ambiente: Ambiente, camada: str, mostrar_rotas: bool
) -> None:
    estado = ambiente.estado
    with st.container(border=True):
        st.markdown(f"### {PREFEITOS[nome]}")
        if ambiente.fim == "vitoria":
            st.success(f"Vitória no turno {estado.turno}")
        elif ambiente.fim is not None:
            st.error(f"Derrota por {ambiente.fim} no turno {estado.turno}")
        else:
            st.caption("Em andamento")

        turno, infectados = st.columns(2)
        turno.metric("Turno", f"{estado.turno} / {estado.params.turnos_max}")
        infectados.metric("Infectados", formatar_inteiro(estado.I.sum()))
        fome, saldo = st.columns(2)
        fome.metric("Fome", f"{fome_media(estado, ambiente.cidade):.1%}".replace(".", ","))
        saldo.metric("Saldo", f"R$ {formatar_inteiro(estado.saldo)}")

        rotas_alim = []
        rotas_saude = []
        if mostrar_rotas and ambiente.historico:
            rotas_alim = ambiente.sec_alim.ultimo_resultado.rotas
            rotas_saude = ambiente.sec_saude.ultimo_resultado.rotas
        figura = criar_mapa_cidade(
            ambiente.cidade, estado, camada,
            rotas_alimentacao=rotas_alim, rotas_saude=rotas_saude,
        )
        figura.update_layout(height=330, margin={"l": 4, "r": 4, "t": 4, "b": 34})
        st.plotly_chart(
            figura, key=f"mapa_comparacao_{nome}", width="stretch",
            config={"displayModeBar": False},
            alt=f"Mapa do prefeito {PREFEITOS[nome]} no turno {estado.turno}.",
        )

        if ambiente.historico:
            registro = ambiente.historico[-1]
            st.caption(
                f"Último turno: alimentação R$ {formatar_inteiro(registro['verba_alimentacao'])}"
                f" · saúde R$ {formatar_inteiro(registro['verba_saude'])}"
            )
            ultima_obra = next(
                (linha for linha in reversed(ambiente.historico) if linha["obra"]), None
            )
            if ultima_obra is not None:
                tipo, regiao = ultima_obra["obra"]
                instalacao = "depósito" if tipo == "deposito" else "posto de saúde"
                st.caption(
                    f"Última obra: {instalacao} na região {regiao.capitalize()} "
                    f"(turno {ultima_obra['turno'] + 1})"
                )


def _mostrar_comparacao(
    ambientes: dict[str, Ambiente], escolha: dict, intervalo_turno: float
) -> None:
    with st.container(border=True):
        st.subheader("Comparação dos quatro prefeitos")
        st.caption(
            f"Mesma seed {escolha['seed']} e mesmas configurações. "
            "Cada agente joga em uma cópia independente da mesma cidade; "
            "episódios encerrados ficam congelados."
        )
        _controles_reproducao(
            lambda: avancar_comparacao(ambientes),
            lambda: all(ambiente.fim is not None for ambiente in ambientes.values()),
            intervalo_turno,
        )
        st.divider()
        camada = st.segmented_control(
            "Camada dos mapas",
            options=["regioes", "fome", "doenca"],
            default="regioes", required=True,
            format_func={
                "regioes": "Regiões", "fome": "Fome", "doenca": "Doença"
            }.__getitem__,
        )
        mostrar_rotas = st.toggle("Mostrar rotas do último turno", value=False)
        if mostrar_rotas:
            st.caption("Amarelo tracejado: alimentação · azul: saúde.")
        for nomes in (("reativo", "guloso"), ("oraculo", "nivel3")):
            colunas = st.columns(2, gap="medium")
            for coluna, nome in zip(colunas, nomes):
                with coluna:
                    _mostrar_agente_comparacao(
                        nome, ambientes[nome], camada, mostrar_rotas
                    )


def _mostrar_turno(ambiente: Ambiente) -> None:
    if not ambiente.historico:
        st.caption("Avance um turno para ver as propostas, decisões e ações dos agentes.")
        return

    cidade = ambiente.cidade
    registro = ambiente.historico[-1]
    proposta_alim = ambiente.sec_alim.ultima_proposta
    proposta_saude = ambiente.sec_saude.ultima_proposta
    exec_alim = ambiente.sec_alim.ultimo_resultado
    exec_saude = ambiente.sec_saude.ultimo_resultado
    curas_efetivas = ambiente.doses_anteriores

    st.subheader(f"O que aconteceu no turno {ambiente.estado.turno}")
    alimentacao, saude = st.columns(2, gap="large")
    with alimentacao.container(border=True):
        st.markdown("**Alimentação**")
        st.metric("Cestas entregues", formatar_inteiro(exec_alim.cestas.sum()))
        st.caption(
            f"Proposta: {formatar_inteiro(proposta_alim.cestas_previstas.sum())} cestas, "
            f"R$ {formatar_inteiro(proposta_alim.custo_minimo)} · "
            f"Verba: R$ {formatar_inteiro(exec_alim.verba_recebida)} · "
            f"Gasto: R$ {formatar_inteiro(exec_alim.gasto_total)}"
        )
    with saude.container(border=True):
        st.markdown("**Saúde**")
        st.metric("Doses aplicadas", formatar_inteiro(exec_saude.doses.sum()))
        st.caption(
            f"Pedido: R$ {formatar_inteiro(proposta_saude.pedido_total)} · "
            f"Verba: R$ {formatar_inteiro(exec_saude.verba_recebida)} · "
            f"Gasto: R$ {formatar_inteiro(exec_saude.gasto_total)} · "
            f"Curas efetivas: {formatar_inteiro(curas_efetivas.sum())}"
        )

    caos = f"{registro['caos']:.1%}".replace(".", ",")
    st.caption(
        f"Arrecadação: R$ {formatar_inteiro(registro['arrecadacao'])} · "
        f"Manutenção: R$ {formatar_inteiro(custo_manutencao_turno(ambiente.estado, cidade))} · "
        f"Caos: {caos}"
    )
    if registro["obra"] is not None:
        tipo, regiao = registro["obra"]
        instalacao = "depósito" if tipo == "deposito" else "posto de saúde"
        custo_obra = custo_construcao(cidade, ambiente.estado.params, tipo, regiao)
        st.caption(
            f"Obra: {instalacao} na região {regiao.capitalize()} · "
            f"Custo: R$ {formatar_inteiro(custo_obra)}"
        )
    st.markdown("**Alocação e execução por região**")
    linhas = []
    for indice, nome in enumerate(cidade.regioes):
        bairros = cidade.regiao == indice
        linhas.append(
            {
                "Região": nome.capitalize(),
                "Infectados estimados": formatar_inteiro(
                    proposta_saude.infectados_est_reg[indice]
                ),
                "Pedido saúde": f"R$ {formatar_inteiro(proposta_saude.pedido[indice])}",
                "Verba saúde": (
                    f"R$ {formatar_inteiro(exec_saude.por_regiao[indice].verba_recebida)}"
                ),
                "Doses aplicadas": formatar_inteiro(exec_saude.doses[bairros].sum()),
                "Curas efetivas": formatar_inteiro(curas_efetivas[bairros].sum()),
                "Cestas previstas": formatar_inteiro(
                    proposta_alim.cestas_previstas[bairros].sum()
                ),
                "Cestas entregues": formatar_inteiro(exec_alim.cestas[bairros].sum()),
            }
        )
    st.dataframe(linhas, hide_index=True, width="stretch")

    rotas = [("Alimentação", rota) for rota in exec_alim.rotas]
    rotas += [("Saúde", rota) for rota in exec_saude.rotas]
    with st.expander("Rotas executadas e métricas da busca"):
        if rotas:
            distancia = sum(rota.distancia_total for _, rota in rotas)
            expandidos = sum(rota.nos_expandidos for _, rota in rotas)
            tempo_ms = sum(rota.tempo_s for _, rota in rotas) * 1000
            tempo = f"{tempo_ms:.1f}".replace(".", ",")
            st.caption(
                f"{len(rotas)} rotas · distância {formatar_inteiro(distancia)} · "
                f"{expandidos} nós expandidos · {tempo} ms de busca"
            )
            st.dataframe(
                [
                    {
                        "Agente": agente,
                        "Origem": rota.origem,
                        "Caminho": " → ".join(rota.caminho),
                        "Distância": formatar_inteiro(rota.distancia_total),
                        "Nós expandidos": rota.nos_expandidos,
                        "Tempo (ms)": round(rota.tempo_s * 1000, 2),
                    }
                    for agente, rota in rotas
                ],
                hide_index=True,
                width="stretch",
            )
        else:
            st.caption("Nenhuma rota foi executada neste turno.")

    erros = getattr(ambiente.prefeito, "historico_erros", ())
    if erros:
        estimativa = erros[-1]
        st.markdown("**Parâmetros estimados pelo Nível 3**")
        st.caption(f"Fase: {estimativa.fase} · amostras válidas: {estimativa.amostras_validas}")
        beta, acoplamento, vizinhos = st.columns(3)
        beta.metric("β₀ estimado", f"{estimativa.beta0_est:.3f}")
        acoplamento.metric("c estimado", f"{estimativa.acoplamento_fome_est:.3f}")
        vizinhos.metric("α estimado", f"{estimativa.contagio_vizinhos_est:.3f}")


def _mostrar_cidade(cidade: Cidade, estado: CityState | None, ambiente: Ambiente | None) -> None:
    mapa, regioes = st.columns([1.7, 1], gap="large")
    with mapa:
        st.subheader("Mapa da cidade")
        camada = "regioes"
        if estado is not None:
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
        rotas_alim = []
        rotas_saude = []
        if ambiente is not None and ambiente.historico:
            if st.toggle("Mostrar rotas do último turno", value=True):
                rotas_alim = ambiente.sec_alim.ultimo_resultado.rotas
                rotas_saude = ambiente.sec_saude.ultimo_resultado.rotas
                if not rotas_alim and not rotas_saude:
                    st.caption("Nenhuma rota foi executada neste turno.")
        st.plotly_chart(
            criar_mapa_cidade(
                cidade,
                estado,
                camada,
                rotas_alimentacao=rotas_alim,
                rotas_saude=rotas_saude,
            ),
            width="stretch",
            config={"displayModeBar": False},
            alt=(
                f"Mapa da cidade com bairros coloridos por {camada}, prefeitura, "
                "conexões, instalações construídas e rotas do turno."
            ),
        )
        st.caption(
            "Passe o cursor sobre um bairro para ver os valores individuais. "
            "DEP = depósito · POSTO = posto de saúde."
        )
        if rotas_alim or rotas_saude:
            st.caption("Rotas executadas: amarelo tracejado = alimentação · azul = saúde.")
    with regioes:
        st.subheader("Indicadores por região")
        st.caption(
            f"{cidade.n} bairros · {len(cidade.regioes)} regiões · "
            f"{formatar_inteiro(cidade.pop.sum())} habitantes"
        )
        _mostrar_regioes(cidade, estado)


def _mostrar_evolucao(ambiente: Ambiente) -> None:
    if not ambiente.historico:
        st.caption("Avance um turno para acompanhar a evolução do cenário.")
        return

    historico = ambiente.historico
    params = ambiente.estado.params
    st.subheader("Infectados reais e estimados")
    st.caption(
        "A estimativa é a informação disponível ao agente no início de cada turno. "
        f"Linha pontilhada: limite de derrota ({formatar_inteiro(params.infectados_max)})."
    )
    st.plotly_chart(
        criar_grafico_infectados(historico, params.infectados_max),
        width="stretch",
        config={"displayModeBar": False},
    )
    fome, saldo = st.columns(2, gap="large")
    with fome:
        st.subheader("Fome por região")
        limite_fome = f"{params.fome_max:.0%}".replace(".", ",")
        st.caption(
            "A linha pontilhada marca o limite de derrota da média da cidade "
            f"({limite_fome})."
        )
        st.plotly_chart(
            criar_grafico_fome(
                historico,
                ambiente.cidade,
                st.session_state["fome_regional"],
                params.fome_max,
            ),
            width="stretch",
            config={"displayModeBar": False},
        )
    with saldo:
        st.subheader("Saldo e obras")
        st.caption("Os losangos marcam turnos com construção.")
        st.plotly_chart(
            criar_grafico_saldo(historico, params.saldo_inicial),
            width="stretch",
            config={"displayModeBar": False},
        )


st.set_page_config(page_title="Prefeito IA", layout="wide")
st.html(ESTILOS)

cidade_padrao = carregar_cidade(CAMINHO_CIDADE)
params = carregar_params()
ambiente = st.session_state.get("ambiente")
comparacao = st.session_state.get("ambientes_comparacao")
cidade = ambiente.cidade if ambiente is not None else cidade_padrao

st.title("Prefeito IA")
st.html(
    '<p class="prefeito-lead">Uma cidade em crise. Escolha a estratégia que vai '
    "guiar os próximos turnos e acompanhe o que acontece em cada bairro.</p>"
)

with st.expander("Configurar cenário", expanded=ambiente is None and comparacao is None):
    modo = st.segmented_control(
        "Visualização", options=["individual", "comparacao"],
        default="individual", required=True,
        format_func={
            "individual": "Um prefeito", "comparacao": "Comparar os quatro"
        }.__getitem__,
    )
    with st.form("configurar_cenario", border=False):
        esquerda, direita = st.columns(2, gap="large")
        with esquerda:
            if modo == "individual":
                prefeito = st.selectbox(
                    "Prefeito",
                    options=list(PREFEITOS),
                    format_func=PREFEITOS.__getitem__,
                )
            seed = st.number_input("Seed", min_value=0, value=0, step=1)
        with direita:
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
        preparar = st.form_submit_button(
            "Reiniciar cenário" if ambiente is not None or comparacao is not None
            else "Preparar cenário",
            type="secondary" if ambiente is not None or comparacao is not None
            else "primary",
        )

if preparar:
    escolha = {
        "modo": modo,
        "seed": int(seed),
        "algoritmo": algoritmo,
        "prioridade": prioridade,
    }
    if modo == "comparacao":
        st.session_state["ambientes_comparacao"] = criar_comparacao(
            cidade_padrao, params, seed=int(seed),
            algoritmo=algoritmo, prioridade=prioridade,
        )
        st.session_state["ambiente"] = None
        st.session_state["fome_regional"] = {}
    else:
        escolha["prefeito"] = prefeito
        novo_ambiente = criar_ambiente(
            cidade_padrao, params, prefeito=prefeito, seed=int(seed),
            algoritmo=algoritmo, prioridade=prioridade,
        )
        st.session_state["ambiente"] = novo_ambiente
        st.session_state["ambientes_comparacao"] = None
        st.session_state["fome_regional"] = {
            0: _fome_por_regiao(novo_ambiente.cidade, novo_ambiente.estado)
        }
    st.session_state["configuracao_cenario"] = escolha
    st.session_state["execucao_automatica"] = False
    st.rerun()

escolha = st.session_state.get("configuracao_cenario")

if ambiente is not None or comparacao is not None:
    controle_velocidade, _ = st.columns([1, 4])
    with controle_velocidade:
        st.selectbox(
            "Velocidade automática",
            options=list(INTERVALOS_TURNO),
            key="velocidade_turnos",
            on_change=_reagendar_turno,
        )

intervalo_turno = INTERVALOS_TURNO[
    st.session_state.get("velocidade_turnos", VELOCIDADE_PADRAO)
]


@st.fragment(
    run_every=intervalo_turno if st.session_state.get("execucao_automatica") else None,
    key="panorama_cidade",
)
def _mostrar_panorama() -> None:
    if comparacao is not None:
        _mostrar_comparacao(comparacao, escolha, intervalo_turno)
        return

    with st.container(border=True):
        st.subheader("Panorama da cidade")
        if ambiente is not None:
            st.caption(
                f"{PREFEITOS[escolha['prefeito']]} · seed {escolha['seed']} · "
                f"busca {ALGORITMOS[escolha['algoritmo']]} · "
                f"Saúde: {PRIORIDADES[escolha['prioridade']].lower()}"
            )
            _controles_reproducao(
                lambda: _avancar_turno(ambiente),
                lambda: ambiente.fim is not None,
                intervalo_turno,
            )

            estado = ambiente.estado
            turno, saldo, fome, infectados = st.columns(4)
            turno.metric("Turno", f"{estado.turno} / {estado.params.turnos_max}")
            saldo.metric("Saldo", f"R$ {formatar_inteiro(estado.saldo)}")
            fome.metric(
                "Fome média", f"{fome_media(estado, cidade):.1%}".replace(".", ",")
            )
            infectados.metric("Infectados reais", formatar_inteiro(estado.I.sum()))
            ultima_obra = next(
                (registro for registro in reversed(ambiente.historico) if registro["obra"]),
                None,
            )
            if ultima_obra is not None:
                tipo, regiao = ultima_obra["obra"]
                instalacao = "depósito" if tipo == "deposito" else "posto de saúde"
                bairro = local_instalacao(cidade, regiao)
                mensagem = (
                    f"Turno {ultima_obra['turno'] + 1}: {instalacao} construído "
                    f"na região {regiao.capitalize()} (bairro {bairro})."
                )
                if ultima_obra["turno"] + 1 == estado.turno:
                    st.success(mensagem)
                else:
                    st.caption(f"Última obra — {mensagem}")
            if ambiente.fim == "vitoria":
                st.success(MENSAGENS_FIM[ambiente.fim])
            elif ambiente.fim is not None:
                st.error(MENSAGENS_FIM[ambiente.fim])
        else:
            estado = None
            st.caption("Prepare um cenário para acompanhar os indicadores e avançar os turnos.")

        st.divider()
        secao = st.segmented_control(
            "Painel",
            options=["cidade", "turno", "evolucao"],
            default="cidade",
            required=True,
            format_func={
                "cidade": "Cidade",
                "turno": "Turno",
                "evolucao": "Evolução",
            }.__getitem__,
        )
        if secao == "cidade":
            _mostrar_cidade(cidade, estado, ambiente)
        elif secao == "turno" and ambiente is not None:
            _mostrar_turno(ambiente)
        elif secao == "evolucao" and ambiente is not None:
            _mostrar_evolucao(ambiente)
        else:
            st.caption("Prepare um cenário para visualizar esta seção.")


_mostrar_panorama()
