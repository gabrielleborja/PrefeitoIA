# dinâmica da fome: entregas de cestas, segurança alimentar, retorno, crescimento e fome média
import numpy as np

from .cidade import Cidade
from .state import CityState

_TOL = 1e-9


def seguranca_vigente(estado: CityState, cidade: Cidade) -> np.ndarray:
    """Retorna T_seg_r para cada bairro: duracao_seguranca_dep se a região tem
    depósito construído, ou duracao_seguranca caso contrário.
    """
    p = estado.params
    return np.where(
        estado.deposito[cidade.regiao],
        p.duracao_seguranca_dep,
        p.duracao_seguranca,
    )


def aplicar_entregas(
    estado: CityState,
    cidade: Cidade,
    cestas: np.ndarray,
) -> np.ndarray:
    """Aplica as entregas de cestas: reduz a fome na proporção da cobertura
    min(1, k * cestas / N), renova a segurança apenas com cobertura total
    (cestas >= N / k) e devolve as cestas desperdiçadas por bairro.
    """
    cestas = np.asarray(cestas, dtype=float)
    if cestas.shape != (cidade.n,):
        raise ValueError(f"cestas deve ter shape ({cidade.n},), recebeu {cestas.shape}")
    if np.any(cestas < 0.0):
        raise ValueError("cestas não pode conter valores negativos")

    p = estado.params
    necessarias = cidade.pop / p.pessoas_por_cesta
    cobertura = np.minimum(1.0, p.pessoas_por_cesta * cestas / cidade.pop)

    estado.fome[:] = np.maximum(0.0, estado.fome * (1.0 - cobertura))

    cobertura_total = cestas >= necessarias - _TOL
    if np.any(cobertura_total):
        estado.seguranca[cobertura_total] = seguranca_vigente(estado, cidade)[
            cobertura_total
        ]

    return np.maximum(0.0, cestas - necessarias)


def passo_fome(estado: CityState, cidade: Cidade) -> None:
    """Dinâmica de um turno da fome.

    Roda depois de aplicar_entregas no mesmo turno:
    1. Onde seguranca == 0: se a fome é 0, reaparece em fome_retorno; depois cresce
       logisticamente.
    2. Decrementa seguranca em todos os bairros (mínimo 0).
    """
    del cidade  # assinatura alinhada com passo_saude(estado, cidade)
    p = estado.params

    sem_seg = estado.seguranca == 0
    if np.any(sem_seg):
        zerados = sem_seg & (estado.fome == 0.0)
        estado.fome[zerados] = p.fome_retorno

        f = estado.fome[sem_seg]
        estado.fome[sem_seg] = np.clip(f + p.cresc_fome * f * (1.0 - f), 0.0, 1.0)

    estado.seguranca[:] = np.maximum(0, estado.seguranca - 1)


def fome_media(estado: CityState | np.ndarray, cidade: Cidade) -> float:
    """Fome média da cidade ponderada pela população: F = sum(N_i * f_i) / sum(N_i)."""
    fome = estado.fome if isinstance(estado, CityState) else np.asarray(estado, dtype=float)
    return float(cidade.pop @ fome / cidade.pop.sum())
