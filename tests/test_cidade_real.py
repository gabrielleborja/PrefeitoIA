from collections import Counter
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from src.algorithms.busca import astar, bfs, ucs
from src.environment.cidade import carregar_cidade


CAMINHO_CIDADE_REAL = Path(__file__).resolve().parents[1] / "data" / "cidade_real.json"


def test_cidade_real_tem_bairros_regioes_e_prefeitura():
    cidade = carregar_cidade(CAMINHO_CIDADE_REAL)
    contagem = Counter(cidade.grafo.nodes[ident]["regiao"] for ident in cidade.ids)
    arestas = {frozenset(aresta) for aresta in cidade.grafo.edges}
    esperadas = {
        frozenset(aresta)
        for aresta in (
            ("R1", "R2"), ("R1", "A1"), ("R2", "P"),
            ("L1", "L2"), ("L2", "P"), ("L2", "L3"), ("L3", "V3"),
            ("A1", "A2"), ("A2", "P"), ("A2", "V4"),
            ("P", "V1"), ("V1", "V2"), ("V1", "V4"),
            ("V2", "V3"), ("V3", "V6"), ("V6", "V5"), ("V5", "V4"),
        )
    }

    assert cidade.n == 13
    assert contagem == {"vermelha": 2, "laranja": 3, "azul": 2, "verde": 6}
    media_populacional = {
        nome: cidade.pop[cidade.regiao == indice].mean()
        for indice, nome in enumerate(cidade.regioes)
    }
    assert all(
        media_populacional[nome] > media_populacional["verde"]
        for nome in ("vermelha", "laranja", "azul")
    )
    assert cidade.grafo.number_of_nodes() == 14
    assert arestas == esperadas
    assert cidade.grafo.nodes["P"]["pop"] == 0
    assert cidade.grafo.nodes["P"]["regiao"] is None
    assert np.all(cidade.pop > 0)
    assert nx.is_connected(cidade.grafo)
    assert cidade.A.shape == (13, 13)
    assert cidade.D.shape == (14, 14)
    assert np.isfinite(cidade.D).all()
    assert np.allclose(cidade.D, cidade.D.T)


def test_cidade_real_alinha_arrays_com_ids_e_vizinhanca():
    cidade = carregar_cidade(CAMINHO_CIDADE_REAL)

    for indice, bairro in enumerate(cidade.ids):
        dados = cidade.grafo.nodes[bairro]
        assert cidade.pop[indice] == dados["pop"]
        assert cidade.regioes[cidade.regiao[indice]] == dados["regiao"]

        for outro_indice, outro_bairro in enumerate(cidade.ids):
            assert cidade.A[indice, outro_indice] == int(
                cidade.grafo.has_edge(bairro, outro_bairro)
            )


def test_cidade_real_calcula_pesos_e_medianas_das_regioes():
    cidade = carregar_cidade(CAMINHO_CIDADE_REAL)

    for origem, destino, dados in cidade.grafo.edges(data=True):
        pos_origem = cidade.grafo.nodes[origem]["pos"]
        pos_destino = cidade.grafo.nodes[destino]["pos"]
        assert dados["weight"] == pytest.approx(math.dist(pos_origem, pos_destino))

    for indice_regiao in range(len(cidade.regioes)):
        membros = np.flatnonzero(cidade.regiao == indice_regiao)
        mediana = cidade.mediana[indice_regiao]
        somas = cidade.D[np.ix_(membros, membros)].sum(axis=1)
        assert mediana in membros
        assert somas[np.flatnonzero(membros == mediana)[0]] == pytest.approx(somas.min())

    # Em caso de empate, montar_cidade escolhe o primeiro bairro listado no JSON.
    assert {
        nome: cidade.ids[int(cidade.mediana[indice])]
        for indice, nome in enumerate(cidade.regioes)
    } == {"azul": "A2", "laranja": "L2", "verde": "V4", "vermelha": "R2"}


def test_cidade_real_tem_rota_mais_curta_com_astar_que_com_bfs():
    cidade = carregar_cidade(CAMINHO_CIDADE_REAL)

    rota_bfs = bfs(cidade.grafo, "R1", "V4")
    rota_ucs = ucs(cidade.grafo, "R1", "V4")
    rota_astar = astar(cidade.grafo, "R1", "V4")

    assert cidade.grafo.nodes["R1"]["pop"] < cidade.grafo.nodes["R2"]["pop"]
    assert cidade.grafo.nodes["V4"]["pop"] == max(
        cidade.grafo.nodes[bairro]["pop"]
        for bairro in cidade.ids
        if cidade.grafo.nodes[bairro]["regiao"] == "verde"
    )
    assert rota_bfs.caminho == ["R1", "A1", "A2", "V4"]
    assert rota_astar.caminho == ["R1", "R2", "P", "V1", "V4"]
    assert rota_bfs.custo > rota_astar.custo
    assert rota_astar.custo == pytest.approx(rota_ucs.custo)
    assert cidade.D[cidade.ids.index("R1"), cidade.ids.index("V4")] == pytest.approx(
        rota_astar.custo
    )
