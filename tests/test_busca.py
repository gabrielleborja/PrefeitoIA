import math

import networkx as nx
import pytest

from src.algorithms.busca import (
    astar,
    bfs,
    buscar,
    comparar_buscas,
    comparar_pares,
    ucs,
)


def _montar_grafo_teste() -> nx.Graph:
    """Grafo com posições euclidianas onde:
    - VM1 -> VD2 tem 2 saltos via AZ1 (mais longo) e 3 saltos via VM2 -> P (mais curto),
      reproduzindo a divergência entre BFS e UCS/A* descrita na especificação.
    - Há um ramo lateral (L1, L2) na direção oposta ao destino para testar poda do A*.
    """
    posicoes = {
        "P": (0.0, 0.0),
        "VM1": (-300.0, 100.0),
        "VM2": (-150.0, 50.0),
        "AZ1": (-100.0, -350.0),
        "VD2": (200.0, -100.0),
        "L1": (-320.0, 260.0),
        "L2": (-450.0, 320.0),
    }
    arestas = [
        ("VM1", "AZ1"),  # salto longo para a região azul
        ("AZ1", "VD2"),  # fecha caminho de 2 saltos (~767)
        ("VM1", "VM2"),
        ("VM2", "P"),
        ("P", "VD2"),    # caminho de 3 saltos mais curto (~540)
        ("VM1", "L1"),   # ramo na direção oposta ao destino
        ("L1", "L2"),
    ]

    g = nx.Graph()
    for no, pos in posicoes.items():
        g.add_node(no, pos=pos)
    for u, v in arestas:
        xa, ya = posicoes[u]
        xb, yb = posicoes[v]
        g.add_edge(u, v, weight=math.hypot(xa - xb, ya - yb))
    return g


def test_bfs_escolhe_menos_saltos_enquanto_ucs_e_astar_minimizam_distancia():
    g = _montar_grafo_teste()

    res_bfs = bfs(g, "VM1", "VD2")
    res_ucs = ucs(g, "VM1", "VD2")
    res_astar = astar(g, "VM1", "VD2")

    assert res_bfs.caminho == ["VM1", "AZ1", "VD2"]
    assert res_bfs.saltos == 2

    assert res_ucs.caminho == ["VM1", "VM2", "P", "VD2"]
    assert res_astar.caminho == ["VM1", "VM2", "P", "VD2"]
    assert math.isclose(res_ucs.custo, res_astar.custo)
    assert res_bfs.custo > res_astar.custo


def test_ucs_e_astar_batem_com_dijkstra_em_todos_os_pares():
    g = _montar_grafo_teste()
    dijkstra = dict(nx.all_pairs_dijkstra_path_length(g, weight="weight"))

    for u in g.nodes:
        for v in g.nodes:
            res_ucs = ucs(g, u, v)
            res_astar = astar(g, u, v)
            assert math.isclose(res_ucs.custo, dijkstra[u][v])
            assert math.isclose(res_astar.custo, dijkstra[u][v])


def test_astar_expande_menos_ou_igual_nos_que_ucs():
    g = _montar_grafo_teste()

    res_ucs = ucs(g, "VM1", "VD2")
    res_astar = astar(g, "VM1", "VD2")

    # UCS expande o ramo oposto L1; A* direciona para VM2 -> P -> VD2
    assert res_astar.nos_expandidos < res_ucs.nos_expandidos


def test_origem_igual_destino():
    g = _montar_grafo_teste()
    for alg in ("bfs", "ucs", "astar"):
        res = buscar(g, "P", "P", algoritmo=alg)
        assert res.encontrou
        assert res.caminho == ["P"]
        assert res.custo == 0.0
        assert res.saltos == 0
        assert res.nos_expandidos == 0


def test_grafo_desconexo_retorna_sem_caminho():
    g = _montar_grafo_teste()
    g.add_node("ILHA", pos=(900.0, 900.0))

    for alg in ("bfs", "ucs", "astar"):
        res = buscar(g, "P", "ILHA", algoritmo=alg)
        assert not res.encontrou
        assert res.caminho == []
        assert math.isinf(res.custo)


def test_astar_com_heuristica_zero_equivale_a_ucs():
    g = _montar_grafo_teste()
    res_ucs = ucs(g, "VM1", "VD2")
    res_astar_zero = astar(g, "VM1", "VD2", heuristica=lambda _g, _u, _v: 0.0)

    assert res_astar_zero.caminho == res_ucs.caminho
    assert math.isclose(res_astar_zero.custo, res_ucs.custo)
    assert res_astar_zero.nos_expandidos == res_ucs.nos_expandidos


def test_comparar_buscas_e_pares_divergentes():
    g = _montar_grafo_teste()

    res = comparar_buscas(g, "VM1", "VD2")
    assert set(res.keys()) == {"bfs", "ucs", "astar"}
    assert all(r.tempo_s >= 0.0 for r in res.values())

    divergentes = comparar_pares(g, nos=["VM1", "VD2", "P"], apenas_divergentes=True)
    pares = {(u, v) for u, v, _ in divergentes}
    assert ("VM1", "VD2") in pares
    assert ("P", "VD2") not in pares


def test_validacoes_de_entrada():
    g = _montar_grafo_teste()

    with pytest.raises(ValueError):
        buscar(g, "INEXISTENTE", "P", algoritmo="bfs")

    with pytest.raises(ValueError):
        buscar(g, "P", "VD2", algoritmo="dfs")

    g_neg = nx.Graph()
    g_neg.add_node("A", pos=(0.0, 0.0))
    g_neg.add_node("B", pos=(1.0, 0.0))
    g_neg.add_edge("A", "B", weight=-5.0)
    with pytest.raises(ValueError):
        ucs(g_neg, "A", "B")