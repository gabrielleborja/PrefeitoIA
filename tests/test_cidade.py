import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from src.environment.cidade import carregar_cidade, montar_cidade

CAMINHO_CIDADE_TESTE = Path(__file__).resolve().parents[1] / "data" / "cidade_teste.json"


def _dados_cidade_teste():
    return json.loads(CAMINHO_CIDADE_TESTE.read_text(encoding="utf-8"))


def _carregar_dados(tmp_path, dados):
    caminho = tmp_path / "cidade.json"
    caminho.write_text(json.dumps(dados), encoding="utf-8")
    return carregar_cidade(caminho)


@pytest.mark.parametrize(
    "caso, mensagem",
    [("ausente", "prefeitura"), ("duplicada", "duplicado")],
)
def test_prefeitura_deve_existir_uma_vez(tmp_path, caso, mensagem):
    dados = _dados_cidade_teste()
    if caso == "ausente":
        dados["nos"].pop(0)
    else:
        dados["nos"].append(dados["nos"][0].copy())

    with pytest.raises(ValueError, match=mensagem):
        _carregar_dados(tmp_path, dados)


@pytest.mark.parametrize(
    "campo, valor, mensagem",
    [
        ("id", "", "ID"),
        ("regiao", None, "Região"),
        ("pop", 0, "População"),
        ("pop", -1, "População"),
        ("pop", True, "População"),
        ("pop", "5000", "População"),
        ("pop", 10**400, "População"),
        ("pos", [0], "Posição"),
        ("pos", [True, 0], "Posição"),
        ("pos", [0, "x"], "Posição"),
        ("pos", [10**400, 0], "Posição"),
    ],
)
def test_rejeita_dados_invalidos_de_bairro(tmp_path, campo, valor, mensagem):
    dados = _dados_cidade_teste()
    dados["nos"][1][campo] = valor

    with pytest.raises(ValueError, match=mensagem):
        _carregar_dados(tmp_path, dados)


@pytest.mark.parametrize(
    "campo, valor",
    [("regiao", "norte"), ("pop", 1)],
)
def test_prefeitura_nao_tem_regiao_nem_populacao(tmp_path, campo, valor):
    dados = _dados_cidade_teste()
    dados["nos"][0][campo] = valor

    with pytest.raises(ValueError, match="prefeitura"):
        _carregar_dados(tmp_path, dados)


def test_rejeita_no_sem_campo_obrigatorio(tmp_path):
    dados = _dados_cidade_teste()
    del dados["nos"][1]["pos"]

    with pytest.raises(ValueError, match="campos faltando"):
        _carregar_dados(tmp_path, dados)


def test_rejeita_id_duplicado_de_bairro(tmp_path):
    dados = _dados_cidade_teste()
    dados["nos"][2]["id"] = "N1"

    with pytest.raises(ValueError, match="duplicado"):
        _carregar_dados(tmp_path, dados)


def test_rejeita_lista_de_nos_invalida(tmp_path):
    dados = _dados_cidade_teste()
    dados["nos"] = {}

    with pytest.raises(ValueError, match="lista de nós"):
        _carregar_dados(tmp_path, dados)


def test_rejeita_json_sem_objeto_principal(tmp_path):
    with pytest.raises(ValueError, match="deve ser um objeto"):
        _carregar_dados(tmp_path, [])


def test_cidade_precisa_de_ao_menos_um_bairro(tmp_path):
    dados = _dados_cidade_teste()
    dados["nos"] = dados["nos"][:1]

    with pytest.raises(ValueError, match="pelo menos um bairro"):
        _carregar_dados(tmp_path, dados)


@pytest.mark.parametrize(
    "arestas, mensagem",
    [
        (None, "lista de arestas"),
        ([{"de": "P"}], "Aresta inválida"),
        ([{"de": "P", "para": "X"}], "nó desconhecido"),
        ([{"de": "P", "para": "P"}], "si mesmo"),
        ([{"de": "P", "para": "N1"}, {"de": "N1", "para": "P"}], "duplicada"),
        ([{"de": "P", "para": "N1"}], "desconectado"),
    ],
)
def test_rejeita_conexoes_invalidas(tmp_path, arestas, mensagem):
    dados = _dados_cidade_teste()
    dados["arestas"] = arestas

    with pytest.raises(ValueError, match=mensagem):
        _carregar_dados(tmp_path, dados)


def test_rejeita_aresta_entre_posicoes_iguais(tmp_path):
    dados = _dados_cidade_teste()
    dados["nos"][1]["pos"] = dados["nos"][0]["pos"]

    with pytest.raises(ValueError, match="distância inválida"):
        _carregar_dados(tmp_path, dados)


def test_rejeita_aresta_com_distancia_infinita(tmp_path):
    dados = _dados_cidade_teste()
    dados["nos"][0]["pos"] = [1e308, 0]
    dados["nos"][1]["pos"] = [-1e308, 0]

    with pytest.raises(ValueError, match="distância inválida"):
        _carregar_dados(tmp_path, dados)


def test_rejeita_populacao_total_infinita(tmp_path):
    dados = _dados_cidade_teste()
    for no in dados["nos"][1:]:
        no["pop"] = 1e308

    with pytest.raises(ValueError, match="população total"):
        _carregar_dados(tmp_path, dados)


def test_rejeita_distancia_infinita_entre_bairros(tmp_path):
    dados = _dados_cidade_teste()
    dados["nos"] = dados["nos"][:3]
    dados["nos"][1]["pos"] = [1e308, 0]
    dados["nos"][2]["pos"] = [-1e308, 0]
    dados["arestas"] = [{"de": "P", "para": "N1"}, {"de": "P", "para": "N2"}]

    with pytest.raises(ValueError, match="distâncias entre os nós"):
        _carregar_dados(tmp_path, dados)


def test_rejeita_soma_infinita_de_distancias_regionais(tmp_path):
    dados = {
        "nos": [
            {"id": "P", "regiao": None, "pop": 0, "pos": [0, -1]},
            {"id": "N1", "regiao": "norte", "pop": 1, "pos": [0, 0]},
            {"id": "N2", "regiao": "norte", "pop": 1, "pos": [1e308, 0]},
            {"id": "N3", "regiao": "norte", "pop": 1, "pos": [5e307, 8.6e307]},
        ],
        "arestas": [
            {"de": "P", "para": "N1"},
            {"de": "N1", "para": "N2"},
            {"de": "N1", "para": "N3"},
            {"de": "N2", "para": "N3"},
        ],
    }

    with pytest.raises(ValueError, match="soma das distâncias"):
        _carregar_dados(tmp_path, dados)


def test_carrega_grafo_conectado_com_distancias_finitas():
    cidade = carregar_cidade(CAMINHO_CIDADE_TESTE)

    assert cidade.n == 3
    assert cidade.grafo.has_edge("N2", "S1")
    assert np.isfinite(cidade.D).all()

def test_empate_na_mediana_fica_com_o_bairro_mais_populoso():
    grafo = nx.Graph()
    grafo.add_node("P", regiao=None, pop=0, pos=(0.0, 0.0))
    grafo.add_node("B1", regiao="r", pop=1000, pos=(0.0, 100.0))  # menor, listado primeiro
    grafo.add_node("B2", regiao="r", pop=5000, pos=(100.0, 100.0))
    grafo.add_edge("P", "B1", weight=100.0)
    grafo.add_edge("B1", "B2", weight=100.0)

    cidade = montar_cidade(grafo)

    assert cidade.ids[cidade.mediana[0]] == "B2"