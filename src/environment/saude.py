import numpy as np

from .cidade import Cidade
from .state import CityState

def passo_saude(
        estado: CityState, 
        cidade: Cidade, 
        doses: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]: 
        """
        Aplica um n ovo turno da doença no estado da cidade.
        Devolve os novos casos da doença e a quantidade de curados por bairro
        """

        p = estado.params
        if doses is None:
                doses = np.zeros(cidade.n)
        doses = np.asarray(doses, dtype=float)
        beta =  p.beta0 * (1 + p.acoplamento_fome * estado.fome) # calculo da transmissao no turno
        I_ef = estado.I + p.contagio_vizinhos * (cidade.A @ estado.I) #contagio por vizinhos
        novos = np.minimum(estado.S, beta * estado.S * I_ef / cidade.pop)
        doses_ef = np.clip(doses, 0, estado.I) # excesso é desperdiçado
        vencidos = estado.imunes[:, 0].copy()

        estado.I += novos
        estado.I -= doses_ef
        estado.imunes = np.roll(estado.imunes, -1, axis=1) #fila de imunizacao (5 turnos) anda pra esqueda
        estado.imunes[:, -1] = doses_ef #curados pela medicacao 
        estado.S = np.maximum(estado.S - novos + vencidos, 0) #qntd de suscetiveis

        return novos, doses_ef
