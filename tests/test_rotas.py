import math

import networkx as nx
import pytest

from src.algorithms.rotas import (
    calcular_t_min,
    rota_limitada_por_orcamento,
    rota_vizinho_mais_proximo,
)


def _montar_grafo_rotas() -> nx.Graph:
    """Grafo linear/ramificado com distâncias exatas para validar custos e prioridades:
    - P --(10)-- B1 --(15)-- B2 --(75)-- LONGE
    - P --(40)-- B3
    """
    posicoes = {
        "P": (0.0, 0.0),
        "B1": (10.0, 0.0),
        "B2": (25.0, 0.0),
        "B3": (0.0, 40.0),
        "LONGE": (100.0, 0.0),
    }
    arestas = [
        ("P", "B1"),
        ("B1", "B2"),
        ("B2", "LONGE"),
        ("P", "B3"),
    ]

    g = nx.Graph()
    for no, pos in posicoes.items():
        g.add_node(no, pos=pos)
    for u, v in arestas:
        xa, ya = posicoes[u]
        xb, yb = posicoes[v]
        g.add_edge(u, v, weight=math.hypot(xa - xb, ya - yb))
    return g


def _montar_grafo_divergencia_bfs() -> nx.Graph:
    """Grafo onde VM1 -> VD2 tem 2 saltos mais longos (via AZ1) e 3 saltos mais curtos (via VM2 -> P)."""
    posicoes = {
        "P": (0.0, 0.0),
        "VM1": (-300.0, 100.0),
        "VM2": (-150.0, 50.0),
        "AZ1": (-100.0, -350.0),
        "VD2": (200.0, -100.0),
    }
    arestas = [
        ("VM1", "AZ1"),
        ("AZ1", "VD2"),
        ("VM1", "VM2"),
        ("VM2", "P"),
        ("P", "VD2"),
    ]

    g = nx.Graph()
    for no, pos in posicoes.items():
        g.add_node(no, pos=pos)
    for u, v in arestas:
        xa, ya = posicoes[u]
        xb, yb = posicoes[v]
        g.add_edge(u, v, weight=math.hypot(xa - xb, ya - yb))
    return g


def test_vizinho_mais_proximo_visita_na_ordem_mais_curta():
    g = _montar_grafo_rotas()

    rota = rota_vizinho_mais_proximo(g, "P", ["B3", "B2", "B1"], custo_km=2.0, algoritmo="astar")

    assert rota.completa
    assert rota.alvos_visitados == ["B1", "B2", "B3"]
    assert rota.alvos_nao_visitados == []
    assert rota.caminho == ["P", "B1", "B2", "B1", "P", "B3"]
    # 10 (P->B1) + 15 (B1->B2) + 65 (B2->B1->P->B3) = 90
    assert math.isclose(rota.distancia_total, 90.0)
    assert math.isclose(rota.custo_transporte, 180.0)
    assert rota.nos_expandidos > 0
    assert rota.tempo_s >= 0.0


def test_vizinho_mais_proximo_e_t_min_refletem_diferenca_entre_bfs_e_astar():
    g = _montar_grafo_divergencia_bfs()

    rota_bfs = rota_vizinho_mais_proximo(g, "VM1", ["VD2"], custo_km=1.5, algoritmo="bfs")
    rota_astar = rota_vizinho_mais_proximo(g, "VM1", ["VD2"], custo_km=1.5, algoritmo="astar")

    assert rota_bfs.caminho == ["VM1", "AZ1", "VD2"]
    assert rota_astar.caminho == ["VM1", "VM2", "P", "VD2"]
    assert rota_bfs.custo_transporte > rota_astar.custo_transporte

    tmin_bfs = calcular_t_min(g, "VM1", ["VD2"], custo_km=1.5, algoritmo="bfs")
    tmin_astar = calcular_t_min(g, "VM1", ["VD2"], custo_km=1.5, algoritmo="astar")
    assert tmin_bfs.custo > tmin_astar.custo


def test_calcular_t_min_retorna_menor_custo_de_transporte():
    g = _montar_grafo_rotas()

    t_min = calcular_t_min(g, "P", ["LONGE", "B3", "B1"], custo_km=2.5, algoritmo="ucs")

    assert t_min.encontrou
    assert t_min.bairro == "B1"
    assert math.isclose(t_min.distancia, 10.0)
    assert math.isclose(t_min.custo, 25.0)
    assert t_min.resultado_busca is not None
    assert t_min.resultado_busca.caminho == ["P", "B1"]


def test_rota_limitada_com_t_min_pula_alvo_longe_e_atende_mais_proximo():
    g = _montar_grafo_rotas()
    prioridade = ["LONGE", "B3", "B1"]  # ex.: mais infectados primeiro

    t_min = calcular_t_min(g, "P", prioridade, custo_km=2.0, algoritmo="astar")
    rota = rota_limitada_por_orcamento(
        g,
        origem="P",
        alvos_ordenados=prioridade,
        orcamento_transporte=t_min.custo,
        custo_km=2.0,
        algoritmo="astar",
    )

    assert not rota.completa
    assert rota.alvos_visitados == ["B1"]
    assert rota.alvos_nao_visitados == ["LONGE", "B3"]
    assert rota.caminho == ["P", "B1"]
    assert math.isclose(rota.custo_transporte, t_min.custo)


def test_rota_limitada_pula_alvo_intermediario_e_continua_na_fila():
    g = _montar_grafo_rotas()

    # Orçamento 50 com custo_km=2:
    # P -> B1 custa 20 (cabe), B1 -> LONGE custa 180 (pula), B1 -> B2 custa 30 (total 50, cabe)
    rota = rota_limitada_por_orcamento(
        g,
        origem="P",
        alvos_ordenados=["B1", "LONGE", "B2"],
        orcamento_transporte=50.0,
        custo_km=2.0,
        algoritmo="astar",
    )

    assert rota.alvos_visitados == ["B1", "B2"]
    assert rota.alvos_nao_visitados == ["LONGE"]
    assert rota.caminho == ["P", "B1", "B2"]
    assert math.isclose(rota.distancia_total, 25.0)
    assert math.isclose(rota.custo_transporte, 50.0)


def test_rota_limitada_respeita_ordem_de_prioridade_quando_ha_orcamento():
    g = _montar_grafo_rotas()

    rota = rota_limitada_por_orcamento(
        g,
        origem="P",
        alvos_ordenados=["B3", "B1"],
        orcamento_transporte=200.0,
        custo_km=2.0,
        algoritmo="astar",
    )

    assert rota.completa
    assert rota.alvos_visitados == ["B3", "B1"]
    assert rota.caminho == ["P", "B3", "P", "B1"]
    assert math.isclose(rota.distancia_total, 90.0)
    assert math.isclose(rota.custo_transporte, 180.0)


def test_alvos_vazios_duplicados_e_origem_nos_alvos():
    g = _montar_grafo_rotas()

    rota_vazia = rota_vizinho_mais_proximo(g, "P", [], custo_km=2.0)
    assert rota_vazia.completa
    assert rota_vazia.alvos_visitados == []
    assert rota_vazia.caminho == ["P"]
    assert rota_vazia.custo_transporte == 0.0

    t_min_vazio = calcular_t_min(g, "P", [], custo_km=2.0)
    assert not t_min_vazio.encontrou
    assert t_min_vazio.custo == 0.0

    # Origem incluída na fila (ex.: depósito/posto no próprio bairro) e duplicata
    rota_dup = rota_limitada_por_orcamento(
        g,
        origem="B1",
        alvos_ordenados=["B1", "B2", "B1"],
        orcamento_transporte=30.0,
        custo_km=2.0,
    )
    assert rota_dup.alvos_visitados == ["B1", "B2"]
    assert rota_dup.caminho == ["B1", "B2"]
    assert math.isclose(rota_dup.custo_transporte, 30.0)


def test_grafo_desconexo_separa_alvos_nao_visitados():
    g = _montar_grafo_rotas()
    g.add_node("ILHA", pos=(500.0, 500.0))

    rota_nn = rota_vizinho_mais_proximo(g, "P", ["ILHA", "B1"], custo_km=1.0)
    assert not rota_nn.completa
    assert rota_nn.alvos_visitados == ["B1"]
    assert rota_nn.alvos_nao_visitados == ["ILHA"]

    rota_orc = rota_limitada_por_orcamento(
        g, "P", ["ILHA", "B1"], orcamento_transporte=100.0, custo_km=1.0
    )
    assert rota_orc.alvos_visitados == ["B1"]
    assert rota_orc.alvos_nao_visitados == ["ILHA"]

    t_min_ilha = calcular_t_min(g, "P", ["ILHA"], custo_km=1.0)
    assert not t_min_ilha.encontrou
    assert math.isinf(t_min_ilha.custo)


def test_validacoes_de_entrada():
    g = _montar_grafo_rotas()

    with pytest.raises(ValueError):
        rota_vizinho_mais_proximo(g, "P", ["B1"], custo_km=-1.0)

    with pytest.raises(ValueError):
        rota_limitada_por_orcamento(g, "P", ["B1"], orcamento_transporte=-10.0)

    with pytest.raises(ValueError):
        calcular_t_min(g, "INEXISTENTE", ["B1"])

    with pytest.raises(ValueError):
        rota_vizinho_mais_proximo(g, "P", [], algoritmo="dfs")