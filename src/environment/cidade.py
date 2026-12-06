# cidade: bairros, regiões, vizinhança e distâncias
import json
import math
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np

ID_PREFEITURA = "P"


@dataclass(frozen=True)
class Cidade:
    ids: list           # ids dos bairros(sem a prefeitura)
    regioes: list       # nomes das regiões
    regiao: np.ndarray  # índice da região de cada bairro
    pop: np.ndarray     # população de cada bairro
    A: np.ndarray       # (n, n) 1 se dois bairros são vizinhos (a prefeitura não conta)
    D: np.ndarray       # (n+1, n+1) menor distância entre nós; o último índice é a prefeitura
    mediana: np.ndarray # (n_regioes,) índice do bairro onde ficam as instalações de cada região
    grafo: nx.Graph

    @property
    def n(self) -> int:
        """Número de bairros"""
        return len(self.ids)

    @property
    def prefeitura(self) -> int:
        """Índice da prefeitura na matriz D"""
        return len(self.ids)


def montar_cidade(grafo: nx.Graph) -> Cidade:
    """Monta a Cidade a partir do grafo, com nó da prefeitura, dos bairros com os
    atributos 'regiao' e 'pop', e arestas com o atributo 'weight' (distância)
    """
    # A ordem dos bairros vale para todos os arrays
    ids = [no for no in grafo.nodes if no != ID_PREFEITURA]
    indice = {bairro: i for i, bairro in enumerate(ids)}
    n = len(ids)

    regioes = sorted({grafo.nodes[b]["regiao"] for b in ids})
    regiao = np.array([regioes.index(grafo.nodes[b]["regiao"]) for b in ids])
    pop = np.array([float(grafo.nodes[b]["pop"]) for b in ids])

    # dois bairros ligados apenas pela prefeitura não são vizinhos
    A = np.zeros((n, n))
    for u, v in grafo.edges:
        if u in indice and v in indice:
            A[indice[u], indice[v]] = 1.0
            A[indice[v], indice[u]] = 1.0

    # Menores distâncias entre todos os nós; a prefeitura fica no último índice
    ordem = ids + [ID_PREFEITURA]
    distancias = dict(nx.all_pairs_dijkstra_path_length(grafo, weight="weight"))
    D = np.array([[distancias[a][b] for b in ordem] for a in ordem])
    if not np.isfinite(D).all():
        raise ValueError("As distâncias entre os nós da cidade devem ser finitas")

    # Mediana de cada região: o bairro com a menor soma de distâncias aos outros da região
    mediana = np.empty(len(regioes), dtype=int)
    for r in range(len(regioes)):
        membros = np.flatnonzero(regiao == r)
        with np.errstate(over="ignore"):
            somas = D[np.ix_(membros, membros)].sum(axis=1)
        if not np.isfinite(somas).all():
            raise ValueError("A soma das distâncias da região deve ser finita")
        # Empate = fica o bairro mais populoso
        empatados = membros[np.isclose(somas, somas.min())]
        mediana[r] = empatados[np.argmax(pop[empatados])]

    return Cidade(ids, regioes, regiao, pop, A, D, mediana, grafo)


def _numero_finito(valor: object) -> bool:
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        return False
    try:
        return math.isfinite(valor)
    except OverflowError:
        return False


def _validar_nos(nos: object) -> None:
    if not isinstance(nos, list) or not nos:
        raise ValueError("O JSON da cidade precisa de uma lista de nós")

    ids = set()
    pop_total = 0.0
    for no in nos:
        if not isinstance(no, dict):
            raise ValueError("Cada nó da cidade deve ser um objeto")

        faltando = {"id", "regiao", "pop", "pos"} - no.keys()
        if faltando:
            raise ValueError(f"Nó com campos faltando: {sorted(faltando)}")

        ident = no["id"]
        if not isinstance(ident, str) or not ident.strip():
            raise ValueError(f"ID de nó inválido: {ident!r}")
        if ident in ids:
            raise ValueError(f"ID de nó duplicado: {ident!r}")
        ids.add(ident)

        pop = no["pop"]
        if not _numero_finito(pop):
            raise ValueError(f"População inválida no nó {ident!r}: {pop!r}")
        if ident == ID_PREFEITURA:
            if no["regiao"] is not None or pop != 0:
                raise ValueError("A prefeitura deve ter região nula e população zero")
        else:
            regiao = no["regiao"]
            if not isinstance(regiao, str) or not regiao.strip():
                raise ValueError(f"Região inválida no bairro {ident!r}: {regiao!r}")
            if pop <= 0:
                raise ValueError(f"População inválida no bairro {ident!r}: {pop!r}")
            pop_total += float(pop)

        pos = no["pos"]
        if (
            not isinstance(pos, list)
            or len(pos) != 2
            or any(not _numero_finito(coord) for coord in pos)
        ):
            raise ValueError(f"Posição inválida no nó {ident!r}: {pos!r}")

    if ID_PREFEITURA not in ids:
        raise ValueError("O JSON da cidade precisa do nó da prefeitura 'P'")
    if len(ids) == 1:
        raise ValueError("O JSON da cidade precisa de pelo menos um bairro")
    if not math.isfinite(pop_total):
        raise ValueError("A população total da cidade deve ser finita")


def grafo_de_json(caminho: str | Path) -> nx.Graph:
    """Lê o grafo da cidade a partir de um JSON.

    Cada nó guarda região, população e posição; o peso de cada aresta é a
    distância euclidiana entre as posições dos dois nós.
    """
    with open(caminho, encoding="utf-8") as arquivo:
        dados = json.load(arquivo)

    if not isinstance(dados, dict):
        raise ValueError("O JSON da cidade deve ser um objeto")
    _validar_nos(dados.get("nos"))

    grafo = nx.Graph()
    for no in dados["nos"]:
        grafo.add_node(no["id"], regiao=no["regiao"], pop=no["pop"], pos=tuple(no["pos"]))

    arestas = dados.get("arestas")
    if not isinstance(arestas, list):
        raise ValueError("O JSON da cidade precisa de uma lista de arestas")

    for aresta in arestas:
        if not isinstance(aresta, dict) or "de" not in aresta or "para" not in aresta:
            raise ValueError(f"Aresta inválida: {aresta!r}")
        u, v = aresta["de"], aresta["para"]
        if not isinstance(u, str) or not isinstance(v, str) or u not in grafo or v not in grafo:
            raise ValueError(f"Aresta com nó desconhecido: {u!r} - {v!r}")
        if u == v:
            raise ValueError(f"Aresta liga o nó {u!r} a si mesmo")
        if grafo.has_edge(u, v):
            raise ValueError(f"Aresta duplicada: {u!r} - {v!r}")
        distancia = math.dist(grafo.nodes[u]["pos"], grafo.nodes[v]["pos"])
        if not math.isfinite(distancia) or distancia <= 0:
            raise ValueError(f"Aresta com distância inválida: {u!r} - {v!r}")
        grafo.add_edge(u, v, weight=distancia)

    if not nx.is_connected(grafo):
        raise ValueError("Grafo da cidade desconectado")

    return grafo


def carregar_cidade(caminho_json: str | Path) -> Cidade:
    """Carrega um JSON e monta os arrays e distâncias usados pela simulação."""
    return montar_cidade(grafo_de_json(caminho_json))
