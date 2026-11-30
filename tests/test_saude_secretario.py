import math

import networkx as nx
import numpy as np
import pytest

from src.agents import AlocacaoSaude, ObservacaoSaude, SecretarioSaude
from src.environment.cidade import Cidade, montar_cidade
from src.environment.state import estado_inicial
from src.utils import criar_rng
from tests.helpers import cidade_teste_real, p_notif_real, params_reais


def _cidade_linear() -> Cidade:
    """
    Cidade real (montar_cidade) com grafo linear de distâncias exatas:
      P (0,0) --(10)-- A1 (10,0) --(15)-- A2 (25,0) --(35)-- A3 (60,0)
      P (0,0) --(50)-- V1 (0,50)
    ids=['A1', 'A2', 'A3', 'V1'], regioes=['azul', 'verde'], mediana=[1 (A2), 3 (V1)].
    """
    pos = {
        "P": (0.0, 0.0),
        "A1": (10.0, 0.0),
        "A2": (25.0, 0.0),
        "A3": (60.0, 0.0),
        "V1": (0.0, 50.0),
    }
    grafo = nx.Graph()
    grafo.add_node("P", regiao=None, pop=0, pos=pos["P"])
    grafo.add_node("A1", regiao="azul", pop=1000, pos=pos["A1"])
    grafo.add_node("A2", regiao="azul", pop=1000, pos=pos["A2"])
    grafo.add_node("A3", regiao="azul", pop=1000, pos=pos["A3"])
    grafo.add_node("V1", regiao="verde", pop=1000, pos=pos["V1"])
    for u, v in [("P", "A1"), ("A1", "A2"), ("A2", "A3"), ("P", "V1")]:
        grafo.add_edge(
            u, v, weight=math.hypot(pos[u][0] - pos[v][0], pos[u][1] - pos[v][1])
        )
    return montar_cidade(grafo)


def _obs_linear(
    cidade: Cidade,
    turno: int = 1,
    infectados: list[float] | None = None,
    posto: list[bool] | None = None,
) -> ObservacaoSaude:
    p_fixo = np.full(cidade.n, 0.5)
    inf = (
        np.asarray(infectados, dtype=float)
        if infectados is not None
        else np.zeros(cidade.n, dtype=float)
    )
    posto_arr = (
        np.asarray(posto, dtype=bool)
        if posto is not None
        else np.zeros(len(cidade.regioes), dtype=bool)
    )
    return ObservacaoSaude(
        turno=turno,
        notificados=inf * p_fixo,
        p_notif=p_fixo,
        posto=posto_arr,
    )


def test_turno_completo_com_cidade_e_params_reais():
    cidade = cidade_teste_real()
    params = params_reais()
    estado = estado_inicial(cidade, params, criar_rng(42))
    p_notif = p_notif_real(estado, cidade)
    estado.notificados = np.maximum(1.0, estado.I * 0.2) * p_notif

    sec = SecretarioSaude(cidade, params)
    obs = ObservacaoSaude(
        turno=estado.turno,
        notificados=estado.notificados.copy(),
        p_notif=p_notif,
        posto=estado.posto.copy(),
    )
    sec.observar(obs)
    prop = sec.propor()

    assert prop.pedido.shape == (len(cidade.regioes),)
    assert prop.custo_total > 0.0

    aloc = AlocacaoSaude(verba_saude=prop.pedido)
    res = sec.executar(aloc)

    assert res.doses.shape == (cidade.n,)
    assert np.all(res.doses >= 0.0)
    assert res.gasto_total == pytest.approx(prop.custo_total)
    assert res.sobra_devolvida == pytest.approx(0.0)


def test_execucao_com_verba_integral_atende_todos_sem_sobra():
    cidade = _cidade_linear()
    params = params_reais(preco_med=1.0, custo_km=1.0, duracao_imunidade=3)
    sec = SecretarioSaude(cidade, params)
    sec.observar(_obs_linear(cidade, infectados=[40.0, 20.0, 10.0, 0.0]))
    prop = sec.propor()

    # M_r = 70, dist P->A1->A2->A3 = 60 -> T_r = 60 -> P_r = 130
    assert prop.pedido[0] == pytest.approx(130.0)

    res = sec.executar(AlocacaoSaude(verba_saude=np.array([130.0, 0.0])))
    reg = res.por_regiao[0]

    assert reg.razao == pytest.approx(1.0)
    assert reg.gasto_transporte == pytest.approx(60.0)
    assert reg.gasto_med == pytest.approx(70.0)
    assert np.allclose(res.doses, np.array([40.0, 20.0, 10.0, 0.0]))
    assert res.sobra_devolvida == pytest.approx(0.0)


def test_divisao_proporcional_sem_ativar_piso_t_min():
    cidade = _cidade_linear()
    params = params_reais(preco_med=1.0, custo_km=0.2, duracao_imunidade=3)
    sec = SecretarioSaude(cidade, params)
    sec.observar(_obs_linear(cidade, infectados=[40.0, 48.0, 0.0, 0.0]))
    prop = sec.propor()
    # T_r = 25 * 0.2 = 5.0; M_r = 88.0; P_r = 93.0; T_min = 10 * 0.2 = 2.0
    assert prop.pedido[0] == pytest.approx(93.0)

    # v_r = 46.5 (rho = 0.5): T' = 2.5 >= T_min (2.0), M' = 44.0
    res = sec.executar(AlocacaoSaude(verba_saude=np.array([46.5, 0.0])))
    reg = res.por_regiao[0]

    assert reg.razao == pytest.approx(0.5)
    assert reg.transp_exec == pytest.approx(2.5)
    assert reg.med_exec == pytest.approx(44.0)
    # Com T'=2.5, só alcança A1 (custo 2.0). A1 tem Î=40 -> aplica 40 e devolve 4 + 0.5
    assert np.allclose(reg.doses, np.array([40.0, 0.0, 0.0, 0.0]))
    assert reg.gasto_med == pytest.approx(40.0)
    assert reg.gasto_transporte == pytest.approx(2.0)
    assert reg.sobra_med == pytest.approx(4.0)
    assert reg.sobra_transporte == pytest.approx(0.5)
    assert res.sobra_devolvida == pytest.approx(4.5)


def test_piso_t_min_remaneja_remedio_para_transporte():
    cidade = _cidade_linear()
    params = params_reais(preco_med=1.0, custo_km=1.0, duracao_imunidade=3)
    sec = SecretarioSaude(cidade, params)
    # A1 (dist=10, Î=50) e A3 (dist=60, Î=50) -> M_r = 100, T_r = 60, P_r = 160, T_min = 10
    sec.observar(_obs_linear(cidade, infectados=[50.0, 0.0, 50.0, 0.0]))

    # Recebe v_r = 16 -> rho = 0.1 -> T' = 6 < T_min (10), mas v_r (16) >= T_min (10)
    res = sec.executar(AlocacaoSaude(verba_saude=np.array([16.0, 0.0])))
    reg = res.por_regiao[0]

    assert reg.transp_exec == pytest.approx(10.0)
    assert reg.med_exec == pytest.approx(6.0)
    assert reg.gasto_transporte == pytest.approx(10.0)
    assert reg.gasto_med == pytest.approx(6.0)
    assert np.allclose(reg.doses, np.array([6.0, 0.0, 0.0, 0.0]))
    assert res.sobra_devolvida == pytest.approx(0.0)


def test_verba_abaixo_de_t_min_cancela_execucao_e_devolve_tudo():
    cidade = _cidade_linear()
    params = params_reais(preco_med=1.0, custo_km=1.0, duracao_imunidade=3)
    sec = SecretarioSaude(cidade, params)
    sec.observar(_obs_linear(cidade, infectados=[50.0, 50.0, 0.0, 0.0]))

    res = sec.executar(AlocacaoSaude(verba_saude=np.array([9.99, 0.0])))
    reg = res.por_regiao[0]

    assert np.allclose(reg.doses, 0.0)
    assert reg.gasto_med == pytest.approx(0.0)
    assert reg.gasto_transporte == pytest.approx(0.0)
    assert reg.sobra_total == pytest.approx(9.99)
    assert np.allclose(res.doses, 0.0)
    assert res.gasto_total == pytest.approx(0.0)
    assert res.sobra_devolvida == pytest.approx(9.99)


def test_criterio_prioridade_mais_proximos_vs_mais_infectados():
    cidade = _cidade_linear()
    params = params_reais(preco_med=1.0, custo_km=1.0, duracao_imunidade=3)
    obs = _obs_linear(cidade, infectados=[10.0, 20.0, 100.0, 0.0])

    # Com v_r = 95 (rho = 0.5): T' = 30, M' = 65
    # 1) Mais próximos primeiro: alcança A1 (10) + A2 (15) = 25 <= 30; A3 fica fora.
    sec_prox = SecretarioSaude(cidade, params, criterio_prioridade="mais_proximos")
    sec_prox.observar(obs)
    res_prox = sec_prox.executar(AlocacaoSaude(verba_saude=np.array([95.0, 0.0])))

    assert res_prox.por_regiao[0].gasto_transporte == pytest.approx(25.0)
    assert np.allclose(res_prox.doses, np.array([10.0, 20.0, 0.0, 0.0]))

    # 2) Mais infectados primeiro: pula A3 (60 > 30), visita A2 (25 <= 30), pula A1 (40 > 30)
    sec_inf = SecretarioSaude(cidade, params, criterio_prioridade="mais_infectados")
    sec_inf.observar(obs)
    res_inf = sec_inf.executar(AlocacaoSaude(verba_saude=np.array([95.0, 0.0])))

    assert res_inf.por_regiao[0].gasto_transporte == pytest.approx(25.0)
    assert np.allclose(res_inf.doses, np.array([0.0, 20.0, 0.0, 0.0]))


def test_posto_muda_origem_da_rota_na_execucao():
    cidade = _cidade_linear()
    params = params_reais(preco_med=1.0, custo_km=1.0, duracao_imunidade=3)
    # Mediana de azul é A2 (x=25). De A2 até A3 custa 35 (sem posto custava 60 desde P).
    obs = _obs_linear(cidade, infectados=[0.0, 0.0, 50.0, 0.0], posto=[True, False])

    sec = SecretarioSaude(cidade, params)
    sec.observar(obs)
    prop = sec.propor()
    assert prop.transp_min[0] == pytest.approx(35.0)

    res = sec.executar(AlocacaoSaude(verba_saude=np.array([85.0, 0.0])))
    assert res.por_regiao[0].gasto_transporte == pytest.approx(35.0)
    assert np.allclose(res.doses, np.array([0.0, 0.0, 50.0, 0.0]))
    assert res.sobra_devolvida == pytest.approx(0.0)


def test_ciclo_dois_turnos_atualiza_estimativa_com_doses_executadas():
    cidade = _cidade_linear()
    params = params_reais(preco_med=1.0, custo_km=1.0, duracao_imunidade=3)
    sec = SecretarioSaude(cidade, params)

    # Turno 1: 40 infectados em A1 -> aplica 30 doses (transporte 10 + 30 remédio)
    sec.observar(_obs_linear(cidade, turno=1, infectados=[40.0, 0.0, 0.0, 0.0]))
    res1 = sec.executar(AlocacaoSaude(verba_saude=np.array([40.0, 0.0])))
    assert res1.doses[0] == pytest.approx(30.0)

    # Turno 2: 0 novos casos -> Î_A1 cai de 40 para 10 automaticamente
    sec.observar(_obs_linear(cidade, turno=2, infectados=[0.0, 0.0, 0.0, 0.0]))
    assert sec.infectados_est[0] == pytest.approx(10.0)
    assert sec.imunes_est_total[0] == pytest.approx(30.0)


def test_verba_em_regiao_sem_casos_retorna_integralmente_ao_saldo():
    cidade = _cidade_linear()
    params = params_reais(preco_med=1.0, custo_km=1.0, duracao_imunidade=3)
    sec = SecretarioSaude(cidade, params)
    sec.observar(_obs_linear(cidade, infectados=[20.0, 0.0, 0.0, 0.0]))

    res = sec.executar(AlocacaoSaude(verba_saude=np.array([30.0, 100.0])))
    assert res.por_regiao[1].gasto_total == pytest.approx(0.0)
    assert res.por_regiao[1].sobra_total == pytest.approx(100.0)
    assert res.sobra_devolvida == pytest.approx(100.0)


def test_clonar_saude_executar_no_clone_nao_altera_original():
    cidade = cidade_teste_real()
    params = params_reais()
    sec = SecretarioSaude(cidade, params)
    p_notif = np.full(cidade.n, 0.5)
    posto = np.zeros(len(cidade.regioes), dtype=bool)

    sec.observar(
        ObservacaoSaude(
            turno=1,
            notificados=np.array([20.0, 10.0, 30.0]),
            p_notif=p_notif,
            posto=posto,
        )
    )
    prop_orig = sec.propor()
    i_orig = sec.infectados_est.copy()
    imunes_orig = sec.imunes_est_total.copy()

    clone = sec.clonar()
    res_clone = clone.executar(AlocacaoSaude(verba_saude=prop_orig.pedido))
    clone.observar(
        ObservacaoSaude(
            turno=2,
            notificados=np.zeros(cidade.n),
            p_notif=p_notif,
            posto=posto,
        )
    )

    assert res_clone.doses.sum() > 0.0
    assert np.allclose(clone.infectados_est, 0.0)
    # Original permanece exatamente igual antes e depois da execução no clone
    assert np.allclose(sec.infectados_est, i_orig)
    assert np.allclose(sec.imunes_est_total, imunes_orig)
    assert sec.ultimo_resultado is None
