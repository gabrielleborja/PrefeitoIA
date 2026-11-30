from pathlib import Path

import numpy as np

from src.environment.cidade import Cidade, grafo_de_json, montar_cidade
from src.environment.params import Params, carregar_params
from src.environment.state import CityState
from src.environment.notificacao import calcular_p_notif

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_CIDADE_TESTE = RAIZ / "data" / "cidade_teste.json"


def params_reais(**substituicoes) -> Params:
    """Carrega os parâmetros reais de config/default.yaml."""
    return carregar_params(**substituicoes)


def cidade_teste_real(caminho: Path = CAMINHO_CIDADE_TESTE) -> Cidade:
    """Monta a Cidade real a partir de data/cidade_teste.json."""
    return montar_cidade(grafo_de_json(caminho))


def p_notif_real(estado: CityState, cidade: Cidade) -> np.ndarray:
    """Taxa de notificação real do ambiente (src/environment/notificacao.py)."""
    return calcular_p_notif(estado, cidade)