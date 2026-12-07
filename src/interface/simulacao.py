"""Configuração do ambiente a partir das escolhas da interface."""

from src.agents.prefeito_guloso import PrefeitoGuloso
from src.agents.prefeito_nivel3 import PrefeitoNivel3
from src.agents.prefeito_oraculo import PrefeitoOraculo
from src.agents.prefeito_reativo import PrefeitoReativo
from src.environment.ambiente import Ambiente
from src.environment.cidade import Cidade
from src.environment.params import Params


CLASSES_PREFEITO = {
    "reativo": PrefeitoReativo,
    "guloso": PrefeitoGuloso,
    "oraculo": PrefeitoOraculo,
    "nivel3": PrefeitoNivel3,
}


def criar_comparacao(
    cidade: Cidade,
    params: Params,
    *,
    seed: int,
    algoritmo: str,
    prioridade: str,
) -> dict[str, Ambiente]:
    """Inicia os quatro prefeitos em estados independentes da mesma seed."""
    return {
        nome: criar_ambiente(
            cidade, params,
            prefeito=nome, seed=seed, algoritmo=algoritmo, prioridade=prioridade,
        )
        for nome in CLASSES_PREFEITO
    }


def avancar_comparacao(ambientes: dict[str, Ambiente]) -> None:
    """Avança um turno de cada episódio ainda em andamento."""
    for ambiente in ambientes.values():
        if ambiente.fim is None:
            ambiente.step()


def criar_ambiente(
    cidade: Cidade,
    params: Params,
    *,
    prefeito: str,
    seed: int,
    algoritmo: str,
    prioridade: str,
) -> Ambiente:
    """Inicia o episódio e configura a busca e a prioridade dos secretários."""
    agente = CLASSES_PREFEITO[prefeito](cidade, params)
    ambiente = Ambiente(cidade, params, agente, seed=seed)
    ambiente.sec_alim.definir_algoritmo_busca(algoritmo)
    ambiente.sec_saude.definir_algoritmo_busca(algoritmo)
    ambiente.sec_saude.definir_criterio_prioridade(prioridade)
    return ambiente
