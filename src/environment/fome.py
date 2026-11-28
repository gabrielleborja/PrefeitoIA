# dinâmica da fome: entregas de cestas, segurança alimentar, retorno, crescimento e fome média
import numpy as np

from .cidade import Cidade
from .state import CityState


def seguranca_vigente(state: CityState, cidade: Cidade) -> np.ndarray:
    """Retorna T_seg_r para cada bairro: duracao_seguranca_dep se a região tem
    depósito construído, ou duracao_seguranca caso contrário.
    """
    p = state.params
    return np.where(
        state.deposito[cidade.regiao],
        p.duracao_seguranca_dep,
        p.duracao_seguranca,
    )


def aplicar_entregas(
    state: CityState,
    cidade: Cidade,
    cestas: np.ndarray,
) -> np.ndarray:
    # Aplica a lógica da entrega renovar a segurança e calcula o excedente para diminuir a fome
    cestas = np.asarray(cestas, dtype=float)
    if cestas.shape != (cidade.n,):
        raise ValueError(f"cestas deve ter shape ({cidade.n},), recebeu {cestas.shape}")
    if np.any(cestas < 0):
        raise ValueError("cestas não pode conter valores negativos")

    p = state.params
    q = getattr(p, "cestas_por_hab", 0.0)
    minimo = q * cidade.pop

    renovou = (cestas > 0.0) & (cestas >= minimo)
    if np.any(renovou):
        excedente = cestas[renovou] - minimo[renovou]
        reducao = p.pessoas_por_cesta * (excedente / cidade.pop[renovou])
        state.fome[renovou] = np.maximum(0.0, state.fome[renovou] - reducao)
        state.seguranca[renovou] = seguranca_vigente(state, cidade)[renovou]

    return renovou


def dinamica_fome(
    state: CityState,
    renovou: np.ndarray | None = None,
) -> None:
    # Decrementa a segurança se não tiver recebido uma cesta da funcao aplicar_entregas
    p = state.params

    if renovou is None:
        sem_entrega = np.ones(state.fome.shape, dtype=bool)
    else:
        sem_entrega = ~np.asarray(renovou, dtype=bool)

    # Sem entrega: contador de segurança cai 1 turno (mínimo 0)
    state.seguranca[sem_entrega] = np.maximum(0, state.seguranca[sem_entrega] - 1)

    # Onde a segurança acabou (seg_i == 0), a fome reaparece (se 0) e cresce logisticamente
    sem_seg = state.seguranca == 0
    if np.any(sem_seg):
        zerados = sem_seg & (state.fome == 0.0)
        state.fome[zerados] = p.fome_retorno

        f = state.fome[sem_seg]
        state.fome[sem_seg] = np.clip(f + p.cresc_fome * f * (1.0 - f), 0.0, 1.0)


def fome_media(state: CityState, cidade: Cidade) -> float:
    """Fome média da cidade ponderada pela população: F = sum(N_i * f_i) / sum(N_i)."""
    return float(np.dot(cidade.pop, state.fome) / cidade.pop.sum())