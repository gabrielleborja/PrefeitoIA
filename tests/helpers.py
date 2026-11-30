import json
import math
from pathlib import Path

import networkx as nx
import numpy as np

from src.environment import cidade as cidade_mod
from src.environment.cidade import Cidade, montar_cidade
from src.environment.params import CAMINHO_PADRAO, Params, carregar_params
from src.environment.state import CityState

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_CIDADE_TESTE = RAIZ / "data" / "cidade_teste.json"


def params_reais(**substituicoes) -> Params:
    """Carrega os parâmetros reais via carregar_params() (tolerando o nome
    config/defaut.yaml até a correção na main para config/default.yaml).
    """
    caminho = (
        CAMINHO_PADRAO
        if CAMINHO_PADRAO.exists()
        else CAMINHO_PADRAO.with_name("defaut.yaml")
    )
    return carregar_params(caminho=caminho, **substituicoes)


def cidade_teste_real(caminho: Path = CAMINHO_CIDADE_TESTE) -> Cidade:
    """Monta a Cidade real a partir de data/cidade_teste.json."""
    if hasattr(cidade_mod, "grafo_de_json"):
        grafo = cidade_mod.grafo_de_json(caminho)
    else:
        with open(caminho, encoding="utf-8") as arquivo:
            dados = json.load(arquivo)
        grafo = nx.Graph()
        for no in dados["nos"]:
            grafo.add_node(
                no["id"],
                regiao=no["regiao"],
                pop=no["pop"],
                pos=tuple(no["pos"]),
            )
        for aresta in dados["arestas"]:
            u, v = aresta["de"], aresta["para"]
            xu, yu = grafo.nodes[u]["pos"]
            xv, yv = grafo.nodes[v]["pos"]
            grafo.add_edge(u, v, weight=math.hypot(xu - xv, yu - yv))
    return montar_cidade(grafo)


def p_notif_real(estado: CityState, cidade: Cidade) -> np.ndarray:
    """Calcula p_notif com a fórmula da especificação (e^(-L * d)) para testes."""
    p = estado.params
    origens = [cidade.prefeitura] + [
        int(cidade.mediana[r]) for r in np.flatnonzero(estado.posto)
    ]
    dist_min = cidade.D[: cidade.n, origens].min(axis=1)
    p_dist = p.p_notif_min + (p.p_notif_max - p.p_notif_min) * np.exp(
        -p.decaimento_notif * dist_min
    )
    return np.where(estado.posto[cidade.regiao], p.p_notif_max, p_dist)
