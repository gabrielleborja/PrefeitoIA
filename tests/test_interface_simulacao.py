import numpy as np
import pytest

from src.agents.prefeito_guloso import PrefeitoGuloso
from src.agents.prefeito_nivel3 import PrefeitoNivel3
from src.agents.prefeito_oraculo import PrefeitoOraculo
from src.agents.prefeito_reativo import PrefeitoReativo
from src.environment.state import estado_inicial
from src.interface.simulacao import criar_ambiente
from src.utils import criar_rng
from tests.helpers import cidade_teste_real, params_reais


@pytest.mark.parametrize(
    ("nome", "classe"),
    [
        ("reativo", PrefeitoReativo),
        ("guloso", PrefeitoGuloso),
        ("oraculo", PrefeitoOraculo),
        ("nivel3", PrefeitoNivel3),
    ],
)
def test_escolhas_da_interface_configuram_o_ambiente(nome, classe):
    cidade = cidade_teste_real()
    params = params_reais()
    ambiente = criar_ambiente(
        cidade,
        params,
        prefeito=nome,
        seed=7,
        algoritmo="ucs",
        prioridade="mais_infectados",
    )

    esperado = estado_inicial(cidade, params, criar_rng(7))
    assert isinstance(ambiente.prefeito, classe)
    assert ambiente.sec_alim.algoritmo_busca == "ucs"
    assert ambiente.sec_saude.algoritmo_busca == "ucs"
    assert ambiente.sec_saude.criterio_prioridade == "mais_infectados"
    assert np.array_equal(ambiente.estado.I, esperado.I)
    assert np.array_equal(ambiente.estado.fome, esperado.fome)

    ambiente.step()
    assert ambiente.estado.turno == 1
    assert len(ambiente.historico) == 1
