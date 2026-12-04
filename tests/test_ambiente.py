"""Testes do loop do turno (src/environment/ambiente.py) com a cidade de teste."""
import numpy as np
import pytest

from src.agents.prefeito_reativo import PrefeitoReativo
from src.environment.ambiente import Ambiente
from tests.helpers import cidade_teste_real, params_reais

FINS_POSSIVEIS = {"fome", "infectados", "saldo", "vitoria", "tempo"}


def _ambiente(seed=42, **substituicoes):
    cidade = cidade_teste_real()
    params = params_reais(**substituicoes)
    return Ambiente(cidade, params, PrefeitoReativo(cidade, params), seed=seed)


def test_episodio_com_reativo_termina_com_um_fim_valido():
    amb = _ambiente()
    historico = amb.rodar()
    assert amb.fim in FINS_POSSIVEIS
    assert historico[-1]["fim"] == amb.fim
    assert all(h["fim"] is None for h in historico[:-1])


def test_mesma_seed_gera_o_mesmo_historico():
    assert _ambiente(seed=7).rodar() == _ambiente(seed=7).rodar()


def test_populacao_se_conserva_a_cada_turno():
    amb = _ambiente()
    while amb.fim is None:
        amb.step()
        e = amb.estado
        assert e.S + e.I + e.imunes.sum(axis=1) == pytest.approx(amb.cidade.pop)


def test_step_depois_do_fim_levanta_erro():
    amb = _ambiente()
    amb.rodar()
    with pytest.raises(RuntimeError):
        amb.step()


def test_episodio_acaba_por_tempo_no_turno_maximo():
    amb = _ambiente(turnos_max=3, infectados_max=1e9, fome_max=1.0)
    historico = amb.rodar()
    assert amb.fim == "tempo"
    assert len(historico) == 3
    assert amb.estado.turno == 3