import numpy as np

from .cidade import Cidade
from .state import CityState
from src.agents.propostas import ObservacaoSaude


def calcular_p_notif(
    estado: CityState,
    cidade: Cidade
) -> np.ndarray:

        p = estado.params
        #origens: pega a prefeitura e os postos cmo "pontos de partida" no calculo das distancias
        origens = [cidade.prefeitura] + [int(cidade.mediana[r]) for r in np.flatnonzero(estado.posto)]
        d = cidade.D[:cidade.n, origens].min(axis=1) #distância de cada bairro até o posto mais próximo
        p_dist  = p.p_notif_min + (p.p_notif_max - p.p_notif_min) * np.exp(-p.decaimento_notif * d) #taxa notificacao por bairro
        p_notif = np.where(estado.posto[cidade.regiao], p.p_notif_max, p_dist)  #coloca notificacao max se a regiao tem posto
        return p_notif

def notificar(
    estado: CityState,
    cidade: Cidade,
    novos: np.ndarray
) -> None:
        estado.notificados = calcular_p_notif(estado, cidade) * novos

def observacao_saude(
    estado: CityState,
    cidade: Cidade,
    doses_anteriores: np.ndarray | None = None
) -> ObservacaoSaude:
    """Monta o que o secretário da Saúde vê: só notificados, taxas, postos e as próprias doses.

    Nunca expõe I, S ou imunes reais. Os arrays são copiados para o agente não alterar o estado.
    """
    return ObservacaoSaude(
        turno=estado.turno,
        notificados=estado.notificados.copy(),
        p_notif=calcular_p_notif(estado, cidade),
        posto=estado.posto.copy(),
        doses_aplicadas_anterior=None if doses_anteriores is None else np.asarray(doses_anteriores, dtype=float).copy(),
    )