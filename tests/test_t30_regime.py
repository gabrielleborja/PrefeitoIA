"""Regressões para a mudança precoce de β₀ na cidade calibrada."""

from dataclasses import replace

import pytest

from src.agents.planejador import PlanejadorAlocacao
from src.agents.prefeito_nivel3 import PrefeitoNivel3
from src.environment.ambiente import Ambiente
from src.experiments.ajuste_nivel3 import comparar_aquecimentos
from src.experiments.cenarios import mudar_beta0
from src.experiments.run import rodar_episodio
from tests.helpers import RAIZ, cidade_teste_real, params_reais


def _cenario_real():
    return cidade_teste_real(RAIZ / "data" / "cidade_real.json"), params_reais()


def _rodar_nivel3_com_limiar(limiar: float | None, *, mudar_beta: bool):
    cidade, params = _cenario_real()
    opcoes = {} if limiar is None else {"limiar_mudanca_regime": limiar}
    agente = PrefeitoNivel3(cidade, params, **opcoes)
    ambiente = Ambiente(cidade, params, agente, seed=0)
    while ambiente.fim is None:
        if mudar_beta and ambiente.estado.turno == 5:
            mudar_beta0(ambiente.estado, 0.55)
        ambiente.step()
    return agente.historico_erros


def test_mudanca_precoce_altera_o_ambiente_antes_do_turno_6():
    cidade, params = _cenario_real()
    _, turnos = rodar_episodio(
        cidade, params, "nivel3", seed=0, mudanca_beta0=(5, 0.55)
    )

    assert turnos[4]["beta0_real"] == pytest.approx(0.35)
    assert turnos[5]["beta0_real"] == pytest.approx(0.55)
    # A decisão do turno 6 ainda usa notificações produzidas antes da troca.
    assert turnos[5]["beta0_est"] == pytest.approx(0.35, abs=0.02)
    assert turnos[6]["erro_abs_beta0"] > 0.15


def test_aquecimento_padrao_planeja_no_segundo_turno_e_salva_seed_0():
    cidade, params = _cenario_real()
    resumo, turnos = rodar_episodio(
        cidade, params, "nivel3", seed=0, mudanca_beta0=(5, 0.55)
    )

    assert turnos[0]["fase_nivel3"] == "aquecimento"
    assert turnos[1]["fase_nivel3"] == "planejamento"
    assert resumo["venceu"]


def test_comparacao_de_aquecimento_repete_seed_e_choque():
    cidade, params = _cenario_real()
    comparacao = comparar_aquecimentos(
        cidade, params, inicio=0, seeds=1, aquecimentos=[3, 1],
        beta_turno=6, beta_novo=0.55,
    )
    resultados = comparacao.set_index(["aquecimento", "cenario"])

    assert len(resultados) == 4
    assert not resultados.loc[(3, "mudanca_beta0"), "venceu"]
    assert resultados.loc[(1, "mudanca_beta0"), "venceu"]
    assert resultados.loc[(1, "mudanca_beta0"), "mudanca_observada"]
    assert not resultados.loc[(1, "estavel"), "mudanca_observada"]
    assert set(resultados.beta_turno) == {6}
    assert set(resultados.beta_novo) == {0.55}


@pytest.mark.xfail(
    strict=True,
    reason="O detector atual não reconhece a troca precoce de β₀ na cidade calibrada",
)
def test_nivel3_detecta_a_mudanca_ate_o_turno_9():
    historico = _rodar_nivel3_com_limiar(None, mudar_beta=True)

    assert any(reg.mudanca_regime for reg in historico[6:9])


@pytest.mark.xfail(
    strict=True,
    reason="Sem detectar a troca, a estimativa de β₀ permanece longe do valor real",
)
def test_nivel3_reestima_beta0_ate_o_turno_9():
    historico = _rodar_nivel3_com_limiar(None, mudar_beta=True)

    assert abs(historico[8].beta0_est - 0.55) < 0.05


def test_limiar_menor_distingue_troca_de_cenario_estavel():
    estavel = _rodar_nivel3_com_limiar(2.0, mudar_beta=False)
    alterado = _rodar_nivel3_com_limiar(2.0, mudar_beta=True)

    assert not any(reg.mudanca_regime for reg in estavel)
    assert any(reg.mudanca_regime for reg in alterado[6:9])
    assert abs(alterado[8].beta0_est - 0.55) < 0.05


def test_beta0_altera_projecao_e_pontuacao_dos_perfis_do_planejador():
    cidade, params = _cenario_real()
    ambiente = Ambiente(cidade, params, PrefeitoNivel3(cidade, params), seed=0)
    contexto = ambiente.observar()
    planejador = PlanejadorAlocacao(cidade)
    def projetar(beta0: float):
        estado = ambiente.estado.clone(params=replace(params, beta0=beta0))
        return planejador.planejar_alocacao(estado, contexto)

    baixo, alto = projetar(0.35), projetar(0.55)
    avaliacoes_baixas = {av.perfil.nome: av for av in baixo.avaliacoes}
    avaliacoes_altas = {av.perfil.nome: av for av in alto.avaliacoes}
    assert avaliacoes_baixas.keys() == avaliacoes_altas.keys()
    assert any(
        avaliacoes_altas[nome].resultado.infectados_totais
        > av.resultado.infectados_totais
        and avaliacoes_altas[nome].custo_objetivo > av.custo_objetivo
        for nome, av in avaliacoes_baixas.items()
    )
