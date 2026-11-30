# algoritmos de busca de caminhos no grafo da cidade: BFS, UCS e A*
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
import heapq
import math
import time

import networkx as nx


@dataclass(frozen=True)
class ResultadoBusca:
    algoritmo: str
    caminho: list[str]
    custo: float
    nos_expandidos: int
    tempo_s: float

    @property
    def encontrou(self) -> bool:
        return len(self.caminho) > 0

    @property
    def saltos(self) -> int:
        return max(0, len(self.caminho) - 1)


def _validar_nos(grafo: nx.Graph, origem: str, destino: str) -> None:
    if origem not in grafo:
        raise ValueError(f"Nó de origem '{origem}' não existe no grafo")
    if destino not in grafo:
        raise ValueError(f"Nó de destino '{destino}' não existe no grafo")


def _peso_aresta(dados: dict) -> float:
    peso = float(dados.get("weight", 1.0))
    if peso < 0.0:
        raise ValueError(f"Peso de aresta negativo não é suportado: {peso}")
    return peso


def _reconstruir_caminho(pai: dict[str, str | None], destino: str) -> list[str]:
    caminho: list[str] = []
    atual: str | None = destino
    while atual is not None:
        caminho.append(atual)
        atual = pai[atual]
    caminho.reverse()
    return caminho


def _custo_caminho(grafo: nx.Graph, caminho: list[str]) -> float:
    return sum(_peso_aresta(grafo[u][v]) for u, v in zip(caminho, caminho[1:]))


def heuristica_euclidiana(grafo: nx.Graph, no: str, destino: str) -> float:
    """Distância euclidiana entre as posições (x, y) de dois nós do grafo."""
    pos_a = grafo.nodes[no].get("pos")
    pos_b = grafo.nodes[destino].get("pos")
    if pos_a is None or pos_b is None:
        raise ValueError(
            f"Nós '{no}' e '{destino}' precisam do atributo 'pos' para a heurística euclidiana"
        )
    return math.hypot(pos_a[0] - pos_b[0], pos_a[1] - pos_b[1])


def bfs(grafo: nx.Graph, origem: str, destino: str) -> ResultadoBusca:
    """Busca em largura: minimiza saltos (arestas) e retorna o custo real do caminho."""
    inicio = time.perf_counter()
    _validar_nos(grafo, origem, destino)

    if origem == destino:
        return ResultadoBusca("bfs", [origem], 0.0, 0, time.perf_counter() - inicio)

    fila: deque[str] = deque([origem])
    visitados: set[str] = {origem}
    pai: dict[str, str | None] = {origem: None}
    nos_expandidos = 0

    while fila:
        atual = fila.popleft()
        if atual == destino:
            caminho = _reconstruir_caminho(pai, destino)
            custo = _custo_caminho(grafo, caminho)
            return ResultadoBusca(
                "bfs", caminho, custo, nos_expandidos, time.perf_counter() - inicio
            )

        nos_expandidos += 1
        for vizinho in grafo.neighbors(atual):
            if vizinho not in visitados:
                visitados.add(vizinho)
                pai[vizinho] = atual
                fila.append(vizinho)

    return ResultadoBusca("bfs", [], math.inf, nos_expandidos, time.perf_counter() - inicio)


def ucs(grafo: nx.Graph, origem: str, destino: str) -> ResultadoBusca:
    """Busca de custo uniforme (Dijkstra): minimiza a distância total."""
    inicio = time.perf_counter()
    _validar_nos(grafo, origem, destino)

    if origem == destino:
        return ResultadoBusca("ucs", [origem], 0.0, 0, time.perf_counter() - inicio)

    contador = 0
    fronteira: list[tuple[float, int, str]] = [(0.0, contador, origem)]
    melhor_g: dict[str, float] = {origem: 0.0}
    pai: dict[str, str | None] = {origem: None}
    nos_expandidos = 0

    while fronteira:
        g_atual, _, atual = heapq.heappop(fronteira)
        if g_atual > melhor_g[atual]:
            continue
        if atual == destino:
            caminho = _reconstruir_caminho(pai, destino)
            return ResultadoBusca(
                "ucs", caminho, g_atual, nos_expandidos, time.perf_counter() - inicio
            )

        nos_expandidos += 1
        for vizinho, dados in grafo[atual].items():
            novo_g = g_atual + _peso_aresta(dados)
            if novo_g < melhor_g.get(vizinho, math.inf):
                melhor_g[vizinho] = novo_g
                pai[vizinho] = atual
                contador += 1
                heapq.heappush(fronteira, (novo_g, contador, vizinho))

    return ResultadoBusca("ucs", [], math.inf, nos_expandidos, time.perf_counter() - inicio)


def astar(
    grafo: nx.Graph,
    origem: str,
    destino: str,
    heuristica: Callable[[nx.Graph, str, str], float] = heuristica_euclidiana,
) -> ResultadoBusca:
    """Busca A*: minimiza f(n) = g(n) + h(n) usando distância euclidiana por padrão."""
    inicio = time.perf_counter()
    _validar_nos(grafo, origem, destino)

    if origem == destino:
        return ResultadoBusca("astar", [origem], 0.0, 0, time.perf_counter() - inicio)

    h0 = float(heuristica(grafo, origem, destino))
    contador = 0
    # Em empate de f, prefere menor h (nó mais próximo do destino)
    fronteira: list[tuple[float, float, int, float, str]] = [(h0, h0, contador, 0.0, origem)]
    melhor_g: dict[str, float] = {origem: 0.0}
    pai: dict[str, str | None] = {origem: None}
    nos_expandidos = 0

    while fronteira:
        _, _, _, g_atual, atual = heapq.heappop(fronteira)
        if g_atual > melhor_g[atual]:
            continue
        if atual == destino:
            caminho = _reconstruir_caminho(pai, destino)
            return ResultadoBusca(
                "astar", caminho, g_atual, nos_expandidos, time.perf_counter() - inicio
            )

        nos_expandidos += 1
        for vizinho, dados in grafo[atual].items():
            novo_g = g_atual + _peso_aresta(dados)
            if novo_g < melhor_g.get(vizinho, math.inf):
                melhor_g[vizinho] = novo_g
                pai[vizinho] = atual
                h = float(heuristica(grafo, vizinho, destino))
                contador += 1
                heapq.heappush(fronteira, (novo_g + h, h, contador, novo_g, vizinho))

    return ResultadoBusca("astar", [], math.inf, nos_expandidos, time.perf_counter() - inicio)


ALGORITMOS: dict[str, Callable[[nx.Graph, str, str], ResultadoBusca]] = {
    "bfs": bfs,
    "ucs": ucs,
    "astar": astar,
}


def buscar(
    grafo: nx.Graph,
    origem: str,
    destino: str,
    algoritmo: str = "astar",
) -> ResultadoBusca:
    """Interface única para os agentes e para a UI trocarem o algoritmo por nome."""
    chave = algoritmo.lower()
    if chave not in ALGORITMOS:
        opcoes = ", ".join(sorted(ALGORITMOS))
        raise ValueError(f"Algoritmo '{algoritmo}' desconhecido. Use um de: {opcoes}")
    return ALGORITMOS[chave](grafo, origem, destino)


def comparar_buscas(
    grafo: nx.Graph,
    origem: str,
    destino: str,
    algoritmos: Iterable[str] = ("bfs", "ucs", "astar"),
) -> dict[str, ResultadoBusca]:
    """Executa os algoritmos escolhidos no mesmo par (origem, destino)."""
    return {alg: buscar(grafo, origem, destino, algoritmo=alg) for alg in algoritmos}


def comparar_pares(
    grafo: nx.Graph,
    nos: Iterable[str] | None = None,
    apenas_divergentes: bool = False,
) -> list[tuple[str, str, dict[str, ResultadoBusca]]]:
    """Compara BFS, UCS e A* em todos os pares não ordenados de nós.

    Se `apenas_divergentes=True`, retorna apenas pares em que o custo do BFS
    é estritamente maior que o custo ótimo (UCS/A*).
    """
    lista_nos = list(grafo.nodes) if nos is None else list(nos)
    comparacoes: list[tuple[str, str, dict[str, ResultadoBusca]]] = []

    for i, u in enumerate(lista_nos):
        for v in lista_nos[i + 1 :]:
            res = comparar_buscas(grafo, u, v)
            if not apenas_divergentes or not math.isclose(res["bfs"].custo, res["ucs"].custo):
                comparacoes.append((u, v, res))

    return comparacoes