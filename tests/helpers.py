from pathlib import Path

import numpy as np

from src.environment.cidade import Cidade, grafo_de_json, montar_cidade
from src.environment.params import Params, carregar_params
from src.environment.state import CityState

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_CIDADE_TESTE = RAIZ / "data" / "cidade_teste.json"


def params_reais(**substituicoes) -> Params:
    """Carrega os parâmetros reais de config/default.yaml."""
    return carregar_params(**substituicoes)


def cidade_teste_real(caminho: Path = CAMINHO_CIDADE_TESTE) -> Cidade:
    """Monta a Cidade real a partir de data/cidade_teste.json."""
    return montar_cidade(grafo_de_json(caminho))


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
