# roteamento sobre o grafo da cidade: vizinho mais próximo, T_min e rota limitada por orçamento
from collections.abc import Iterable
from dataclasses import dataclass
import math
import time

import networkx as nx

from src.algorithms.busca import ALGORITMOS, ResultadoBusca, buscar

_EPSILON = 1e-9


@dataclass(frozen=True)
class ResultadoRota:
    algoritmo: str
    origem: str
    alvos_visitados: list[str]
    alvos_nao_visitados: list[str]
    caminho: list[str]
    trechos: list[ResultadoBusca]
    distancia_total: float
    custo_transporte: float
    nos_expandidos: int
    tempo_s: float

    @property
    def completa(self) -> bool:
        return len(self.alvos_nao_visitados) == 0


@dataclass(frozen=True)
class ResultadoTMin:
    algoritmo: str
    origem: str
    bairro: str | None
    distancia: float
    custo: float
    resultado_busca: ResultadoBusca | None
    nos_expandidos: int
    tempo_s: float

    @property
    def encontrou(self) -> bool:
        return self.bairro is not None


def _deduplicar(alvos: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(alvos))


def _validar_parametros(
    grafo: nx.Graph,
    origem: str,
    alvos: list[str],
    custo_km: float,
    algoritmo: str,
) -> str:
    chave = algoritmo.lower()
    if chave not in ALGORITMOS:
        opcoes = ", ".join(sorted(ALGORITMOS))
        raise ValueError(f"Algoritmo '{algoritmo}' desconhecido. Use um de: {opcoes}")
    if custo_km < 0.0:
        raise ValueError(f"custo_km não pode ser negativo: {custo_km}")
    if origem not in grafo:
        raise ValueError(f"Nó de origem '{origem}' não existe no grafo")
    for alvo in alvos:
        if alvo not in grafo:
            raise ValueError(f"Nó alvo '{alvo}' não existe no grafo")
    return chave


def _estender_caminho(caminho: list[str], trecho: list[str]) -> None:
    if not trecho:
        return
    if caminho and caminho[-1] == trecho[0]:
        caminho.extend(trecho[1:])
    else:
        caminho.extend(trecho)


def rota_vizinho_mais_proximo(
    grafo: nx.Graph,
    origem: str,
    alvos: Iterable[str],
    custo_km: float = 1.0,
    algoritmo: str = "astar",
) -> ResultadoRota:
    """Monta rota gulosa visitando sempre o alvo pendente de menor distância a partir da posição atual."""
    inicio = time.perf_counter()
    pendentes = _deduplicar(alvos)
    chave = _validar_parametros(grafo, origem, pendentes, custo_km, algoritmo)

    atual = origem
    caminho = [origem]
    alvos_visitados: list[str] = []
    trechos: list[ResultadoBusca] = []
    distancia_total = 0.0
    nos_expandidos = 0

    while pendentes:
        melhor_alvo: str | None = None
        melhor_res: ResultadoBusca | None = None

        for candidato in pendentes:
            res = buscar(grafo, atual, candidato, algoritmo=chave)
            nos_expandidos += res.nos_expandidos
            if res.encontrou and (melhor_res is None or res.custo < melhor_res.custo):
                melhor_alvo = candidato
                melhor_res = res

        if melhor_alvo is None or melhor_res is None:
            break

        alvos_visitados.append(melhor_alvo)
        trechos.append(melhor_res)
        _estender_caminho(caminho, melhor_res.caminho)
        distancia_total += melhor_res.custo
        atual = melhor_alvo
        pendentes.remove(melhor_alvo)

    return ResultadoRota(
        algoritmo=chave,
        origem=origem,
        alvos_visitados=alvos_visitados,
        alvos_nao_visitados=pendentes,
        caminho=caminho,
        trechos=trechos,
        distancia_total=distancia_total,
        custo_transporte=custo_km * distancia_total,
        nos_expandidos=nos_expandidos,
        tempo_s=time.perf_counter() - inicio,
    )


def calcular_t_min(
    grafo: nx.Graph,
    origem: str,
    alvos: Iterable[str],
    custo_km: float = 1.0,
    algoritmo: str = "astar",
) -> ResultadoTMin:
    """Calcula T_min = custo_km * min(dist(origem, b)) para b em alvos."""
    inicio = time.perf_counter()
    lista_alvos = _deduplicar(alvos)
    chave = _validar_parametros(grafo, origem, lista_alvos, custo_km, algoritmo)

    if not lista_alvos:
        return ResultadoTMin(
            algoritmo=chave,
            origem=origem,
            bairro=None,
            distancia=0.0,
            custo=0.0,
            resultado_busca=None,
            nos_expandidos=0,
            tempo_s=time.perf_counter() - inicio,
        )

    melhor_alvo: str | None = None
    melhor_res: ResultadoBusca | None = None
    nos_expandidos = 0

    for alvo in lista_alvos:
        res = buscar(grafo, origem, alvo, algoritmo=chave)
        nos_expandidos += res.nos_expandidos
        if res.encontrou and (melhor_res is None or res.custo < melhor_res.custo):
            melhor_alvo = alvo
            melhor_res = res

    if melhor_alvo is None or melhor_res is None:
        return ResultadoTMin(
            algoritmo=chave,
            origem=origem,
            bairro=None,
            distancia=math.inf,
            custo=math.inf,
            resultado_busca=None,
            nos_expandidos=nos_expandidos,
            tempo_s=time.perf_counter() - inicio,
        )

    return ResultadoTMin(
        algoritmo=chave,
        origem=origem,
        bairro=melhor_alvo,
        distancia=melhor_res.custo,
        custo=custo_km * melhor_res.custo,
        resultado_busca=melhor_res,
        nos_expandidos=nos_expandidos,
        tempo_s=time.perf_counter() - inicio,
    )


def rota_limitada_por_orcamento(
    grafo: nx.Graph,
    origem: str,
    alvos_ordenados: Iterable[str],
    orcamento_transporte: float,
    custo_km: float = 1.0,
    algoritmo: str = "astar",
) -> ResultadoRota:
    """Encadeia trechos na ordem de prioridade recebida sem ultrapassar orcamento_transporte.

    Caso um alvo estoure o orçamento restante, ele é ignorado e a busca tenta
    o próximo alvo da fila que caiba no orçamento disponível.
    """
    inicio = time.perf_counter()
    lista_alvos = _deduplicar(alvos_ordenados)
    chave = _validar_parametros(grafo, origem, lista_alvos, custo_km, algoritmo)
    if orcamento_transporte < 0.0:
        raise ValueError(
            f"orcamento_transporte não pode ser negativo: {orcamento_transporte}"
        )

    atual = origem
    caminho = [origem]
    alvos_visitados: list[str] = []
    alvos_nao_visitados: list[str] = []
    trechos: list[ResultadoBusca] = []
    distancia_total = 0.0
    nos_expandidos = 0

    for alvo in lista_alvos:
        res = buscar(grafo, atual, alvo, algoritmo=chave)
        nos_expandidos += res.nos_expandidos

        if not res.encontrou:
            alvos_nao_visitados.append(alvo)
            continue

        nova_distancia = distancia_total + res.custo
        novo_custo = custo_km * nova_distancia

        if novo_custo <= orcamento_transporte + _EPSILON:
            alvos_visitados.append(alvo)
            trechos.append(res)
            _estender_caminho(caminho, res.caminho)
            distancia_total = nova_distancia
            atual = alvo
        else:
            alvos_nao_visitados.append(alvo)

    return ResultadoRota(
        algoritmo=chave,
        origem=origem,
        alvos_visitados=alvos_visitados,
        alvos_nao_visitados=alvos_nao_visitados,
        caminho=caminho,
        trechos=trechos,
        distancia_total=distancia_total,
        custo_transporte=custo_km * distancia_total,
        nos_expandidos=nos_expandidos,
        tempo_s=time.perf_counter() - inicio,
    )