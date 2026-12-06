import numpy as np
import pytest

from src.agents.prefeito_guloso import PrefeitoGuloso
from src.agents.prefeito_nivel3 import PrefeitoNivel3
from src.agents.prefeito_oraculo import PrefeitoOraculo
from src.agents.prefeito_reativo import PrefeitoReativo
from src.agents.prefeito_base import EscolhaObra
from src.environment.ambiente import Ambiente, aplicar_turno
from src.environment.cidade import carregar_cidade
from src.environment.instalacoes import custo_construcao, custo_manutencao_turno
from src.environment.state import estado_inicial
from src.utils import criar_rng
from tests.helpers import RAIZ, cidade_teste_real, params_reais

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

def _zerar_infectados(amb):
    amb.estado.I[:] = 0.0
    amb.estado.S = amb.cidade.pop.copy()


def test_vitoria_quando_a_doenca_e_erradicada():
    amb = _ambiente()
    _zerar_infectados(amb)
    amb.step()
    assert amb.fim == "vitoria"


def test_derrota_por_infectados():
    amb = _ambiente(infectados_max=1.0)
    amb.rodar()
    assert amb.fim == "infectados"


def test_derrota_por_fome_sem_dinheiro_para_comida():
    amb = _ambiente(saldo_inicial=0.0, arrecadacao_base=0.0, infectados_max=1e9)
    amb.rodar()
    assert amb.fim == "fome"


def test_derrota_por_saldo_com_manutencao_sem_arrecadacao():
    amb = _ambiente(
        saldo_inicial=0.0, arrecadacao_base=0.0, base_manut=1000.0,
        fome_max=1.0, infectados_max=1e9,
    )
    amb.estado.deposito[0] = True
    amb.rodar()
    assert amb.fim == "saldo"
    assert amb.estado.saldo < 0


def test_derrota_tem_prioridade_sobre_vitoria():
    amb = _ambiente(
        saldo_inicial=0.0, arrecadacao_base=0.0, base_manut=1000.0,
        fome_max=1.0, infectados_max=1e9,
    )
    amb.estado.deposito[0] = True
    _zerar_infectados(amb)
    amb.step()
    assert amb.estado.I.sum() == 0.0
    assert amb.fim == "saldo"

def _turno_vazio(estado, cidade, obra=None):
    """Aplica um turno sem cestas, sem doses e sem gastos."""
    zeros = np.zeros(cidade.n)
    return aplicar_turno(
        estado, cidade, obra=obra, cestas=zeros, doses=zeros,
        gasto_alimentacao=0.0, gasto_saude=0.0,
    )


def _estado(seed=42, **substituicoes):
    cidade = cidade_teste_real()
    estado = estado_inicial(cidade, params_reais(**substituicoes), criar_rng(seed))
    return estado, cidade


def test_aplicar_turno_constroi_e_debita_a_obra():
    estado, cidade = _estado(arrecadacao_base=0.0)
    saldo_antes = estado.saldo
    custo = custo_construcao(cidade, estado.params, "deposito", "norte")

    _turno_vazio(estado, cidade, obra=EscolhaObra("deposito", "norte"))

    assert estado.deposito[cidade.regioes.index("norte")]
    assert estado.saldo == pytest.approx(saldo_antes - custo - custo_manutencao_turno(estado, cidade))


def test_aplicar_turno_num_clone_nao_altera_o_original():
    estado, cidade = _estado()
    antes = estado.clone()

    copia = estado.clone()
    _turno_vazio(copia, cidade, obra=EscolhaObra("posto", "sul"))

    assert copia.turno == antes.turno + 1
    assert estado.turno == antes.turno
    assert estado.saldo == antes.saldo
    assert np.array_equal(estado.I, antes.I)
    assert np.array_equal(estado.fome, antes.fome)
    assert not estado.posto.any()


def test_aplicar_turno_avanca_um_turno_por_chamada():
    estado, cidade = _estado()
    for esperado in (1, 2, 3):
        _turno_vazio(estado, cidade)
        assert estado.turno == esperado

def test_historico_tem_uma_entrada_por_turno_em_ordem():
    amb = _ambiente()
    historico = amb.rodar()

    assert len(historico) == amb.estado.turno
    assert [h["turno"] for h in historico] == list(range(len(historico)))


def test_historico_tem_as_mesmas_chaves_em_todos_os_turnos():
    historico = _ambiente().rodar()
    chaves = set(historico[0])
    assert all(set(h) == chaves for h in historico)


def test_historico_termina_com_o_estado_final():
    amb = _ambiente()
    historico = amb.rodar()
    ultimo = historico[-1]

    assert ultimo["saldo"] == pytest.approx(amb.estado.saldo)
    assert ultimo["infectados_reais"] == pytest.approx(amb.estado.I.sum())
    assert ultimo["fim"] == amb.fim

@pytest.mark.parametrize(
    "classe_prefeito",
    [PrefeitoReativo, PrefeitoGuloso, PrefeitoOraculo, PrefeitoNivel3],
)
def test_todos_os_prefeitos_jogam_um_episodio_inteiro(classe_prefeito):
    cidade = cidade_teste_real()
    params = params_reais()
    amb = Ambiente(cidade, params, classe_prefeito(cidade, params), seed=42)

    historico = amb.rodar()

    assert amb.fim in FINS_POSSIVEIS
    assert len(historico) >= 1


@pytest.mark.parametrize(
    ("classe_prefeito", "ve_estado_real"),
    [(PrefeitoReativo, False), (PrefeitoNivel3, False), (PrefeitoOraculo, True)],
)
def test_so_o_oraculo_ve_o_estado_real(classe_prefeito, ve_estado_real):
    cidade = cidade_teste_real()
    params = params_reais()
    amb = Ambiente(cidade, params, classe_prefeito(cidade, params), seed=42)

    contexto = amb.observar()

    assert (contexto.estado_real is not None) == ve_estado_real


def test_doses_do_turno_passam_para_o_proximo():
    amb = _ambiente()
    assert amb.doses_anteriores is None

    resultado = amb.step()

    assert np.array_equal(amb.doses_anteriores, resultado.doses_efetivas)

def test_reativo_joga_um_episodio_inteiro_na_cidade_real():
    cidade = carregar_cidade(RAIZ / "data" / "cidade_real.json")
    params = params_reais()
    amb = Ambiente(cidade, params, PrefeitoReativo(cidade, params), seed=42)

    historico = amb.rodar()

    assert amb.fim in FINS_POSSIVEIS
    assert len(historico) == amb.estado.turno
    e = amb.estado
    assert e.S + e.I + e.imunes.sum(axis=1) == pytest.approx(cidade.pop)