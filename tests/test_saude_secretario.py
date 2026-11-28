import math
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from src.agents import (
    AlocacaoSaude,
    ObservacaoSaude,
    SecretarioSaude,
)


def criar_cidade_com_grafo():
    """
    Grafo linear com distâncias exatas:
      P (0,0) --(10)-- A1 (10,0) --(15)-- A2 (25,0) --(35)-- A3 (60,0)
      P (0,0) --(50)-- V1 (0,50)
    """
    ids = ["P", "A1", "A2", "A3", "V1"]
    pos = {
        "P": (0.0, 0.0),
        "A1": (10.0, 0.0),
        "A2": (25.0, 0.0),
        "A3": (60.0, 0.0),
        "V1": (0.0, 50.0),
    }
    arestas = [
        ("P", "A1"),
        ("A1", "A2"),
        ("A2", "A3"),
        ("P", "V1"),
    ]

    grafo = nx.Graph()
    for nid, coord in pos.items():
        grafo.add_node(nid, pos=coord)
    for u, v in arestas:
        grafo.add_edge(u, v, weight=math.hypot(pos[u][0] - pos[v][0], pos[u][1] - pos[v][1]))

    return SimpleNamespace(
        ids=ids,
        regioes=("azul", "verde"),
        regiao=np.array([-1, 0, 0, 0, 1], dtype=int),
        pop=np.array([0, 1000, 1000, 1000, 1000], dtype=float),
        mediana=np.array([2, 4], dtype=int),  # A2 e V1
        grafo=grafo,
    )


def criar_params(**overrides):
    base = {
        "p_notif_min": 0.2,
        "p_notif_max": 0.9,
        "escala_dist": 100.0,
        "duracao_imunidade": 3,
        "preco_med": 1.0,
        "custo_km": 1.0,
    }
    base.update(overrides)
    return base


def _obs_padrao(turno=1, infectados=None, regioes_com_posto=frozenset()):
    p_fixo = {"A1": 0.5, "A2": 0.5, "A3": 0.5, "V1": 0.5}
    inf = infectados or {}
    notificados = {b: inf.get(b, 0.0) * 0.5 for b in p_fixo}
    return ObservacaoSaude(
        turno=turno,
        notificados=notificados,
        p_notif=p_fixo,
        regioes_com_posto=regioes_com_posto,
    )


def test_execucao_com_verba_integral_atende_todos_sem_sobra():
    sec = SecretarioSaude(criar_cidade_com_grafo(), criar_params())
    sec.observar(_obs_padrao(infectados={"A1": 40.0, "A2": 20.0, "A3": 10.0}))
    prop = sec.propor()

    # M_r = 70, dist P->A1->A2->A3 = 60 -> T_r = 60 -> P_r = 130
    assert prop.pedido["azul"] == pytest.approx(130.0)

    res = sec.executar(AlocacaoSaude(verba_saude={"azul": 130.0}))
    reg = res.por_regiao["azul"]

    assert reg.razao == pytest.approx(1.0)
    assert reg.gasto_transporte == pytest.approx(60.0)
    assert reg.gasto_med == pytest.approx(70.0)
    assert res.doses == {
        "A1": pytest.approx(40.0),
        "A2": pytest.approx(20.0),
        "A3": pytest.approx(10.0),
    }
    assert res.sobra_devolvida == pytest.approx(0.0)


def test_divisao_proporcional_sem_ativar_piso_t_min():
    # Exemplo inspirado na especificação: M_r = 80, T_r = 20 -> P_r = 100
    # Recebe v_r = 20 -> rho = 0.2 -> M' = 16, T' = 4 (como T_min = 2 <= 4, não aciona piso)
    sec = SecretarioSaude(
        criar_cidade_com_grafo(),
        criar_params(preco_med=1.0, custo_km=0.2),
    )
    # Rota P->A1 (10) -> A2 (25) -> A3 (60) => dist = 60 * 0.2 = 12; só A1 (10*0.2 = 2)
    sec.observar(_obs_padrao(infectados={"A1": 88.0}))
    prop = sec.propor()
    assert prop.med_previsto["azul"] == pytest.approx(88.0)
    assert prop.transp_previsto["azul"] == pytest.approx(2.0)
    assert prop.pedido["azul"] == pytest.approx(90.0)

    # Recebe 45 (metade): rho = 0.5 -> M' = 44, T' = 1 < T_min=2 -> aciona piso
    # Agora com A1=40 e A2=48 (dist=25 -> T_r = 5, M_r = 88 -> P_r = 93)
    sec2 = SecretarioSaude(
        criar_cidade_com_grafo(),
        criar_params(preco_med=1.0, custo_km=0.2),
    )
    sec2.observar(_obs_padrao(infectados={"A1": 40.0, "A2": 48.0}))
    prop2 = sec2.propor()
    # T_r = 25 * 0.2 = 5.0; M_r = 88.0; P_r = 93.0; T_min = 10 * 0.2 = 2.0
    # Se v_r = 46.5 (rho = 0.5): T' = 2.5 >= T_min (2.0), M' = 44.0
    res = sec2.executar(AlocacaoSaude(verba_saude={"azul": 46.5}))
    reg = res.por_regiao["azul"]

    assert reg.razao == pytest.approx(0.5)
    assert reg.transp_exec == pytest.approx(2.5)
    assert reg.med_exec == pytest.approx(44.0)
    # Com T'=2.5, só alcança A1 (custo 2.0); A2 custaria 5.0.
    # Doses = 44 / 1 = 44, mas A1 tem Î=40 -> aplica 40 em A1 e devolve sobra de 4 de remédio + 0.5 de transp!
    assert reg.doses == {"A1": pytest.approx(40.0)}
    assert reg.gasto_med == pytest.approx(40.0)
    assert reg.gasto_transporte == pytest.approx(2.0)
    assert reg.sobra_med == pytest.approx(4.0)
    assert reg.sobra_transporte == pytest.approx(0.5)
    assert res.sobra_devolvida == pytest.approx(4.5)


def test_piso_t_min_remaneja_remedio_para_transporte():
    sec = SecretarioSaude(criar_cidade_com_grafo(), criar_params())
    # A1 (dist=10, Î=50) e A3 (dist=60, Î=50) -> M_r = 100, T_r = 60, P_r = 160, T_min = 10
    sec.observar(_obs_padrao(infectados={"A1": 50.0, "A3": 50.0}))

    # Recebe v_r = 16 -> rho = 0.1 -> T' = 6 < T_min (10), mas v_r (16) >= T_min (10)
    # Remédio cede verba ao transporte: T' = 10, M' = 6
    res = sec.executar(AlocacaoSaude(verba_saude={"azul": 16.0}))
    reg = res.por_regiao["azul"]

    assert reg.transp_exec == pytest.approx(10.0)
    assert reg.med_exec == pytest.approx(6.0)
    assert reg.gasto_transporte == pytest.approx(10.0)
    assert reg.gasto_med == pytest.approx(6.0)
    assert reg.doses == {"A1": pytest.approx(6.0)}
    assert res.sobra_devolvida == pytest.approx(0.0)


def test_verba_abaixo_de_t_min_cancela_execucao_e_devolve_tudo():
    sec = SecretarioSaude(criar_cidade_com_grafo(), criar_params())
    sec.observar(_obs_padrao(infectados={"A1": 50.0, "A2": 50.0}))

    # T_min = 10; envia v_r = 9.99 < 10
    res = sec.executar(AlocacaoSaude(verba_saude={"azul": 9.99}))
    reg = res.por_regiao["azul"]

    assert reg.doses == {}
    assert reg.gasto_med == pytest.approx(0.0)
    assert reg.gasto_transporte == pytest.approx(0.0)
    assert reg.sobra_total == pytest.approx(9.99)
    assert res.doses == {}
    assert res.gasto_total == pytest.approx(0.0)
    assert res.sobra_devolvida == pytest.approx(9.99)


def test_criterio_prioridade_mais_proximos_vs_mais_infectados():
    cidade = criar_cidade_com_grafo()
    params = criar_params(preco_med=1.0, custo_km=1.0)
    # A1 (dist=10, Î=10), A2 (dist=25, Î=20), A3 (dist=60, Î=100)
    # M_r = 130, T_r = 60, P_r = 190
    obs = _obs_padrao(infectados={"A1": 10.0, "A2": 20.0, "A3": 100.0})

    # Com v_r = 95 (rho = 0.5): T' = 30, M' = 65
    # 1) Mais próximos primeiro: alcança A1 (10) + A2 (15) = 25 <= 30; A3 (+35 = 60 > 30) fica fora.
    sec_prox = SecretarioSaude(cidade, params, criterio_prioridade="mais_proximos")
    sec_prox.observar(obs)
    res_prox = sec_prox.executar(AlocacaoSaude(verba_saude={"azul": 95.0}))

    assert set(res_prox.doses.keys()) == {"A1", "A2"}
    assert res_prox.por_regiao["azul"].gasto_transporte == pytest.approx(25.0)
    # Doses = 65 distribuídas proporcionalmente entre A1 (10) e A2 (20), limitadas a Î_i -> 10 e 20
    assert res_prox.doses["A1"] == pytest.approx(10.0)
    assert res_prox.doses["A2"] == pytest.approx(20.0)

    # 2) Mais infectados primeiro: tenta A3 primeiro (dist=60 > T'=30, pula),
    # depois A2 (dist=25 <= 30, entra!), depois A1 (25 + 15 = 40 > 30, pula).
    sec_inf = SecretarioSaude(cidade, params, criterio_prioridade="mais_infectados")
    sec_inf.observar(obs)
    res_inf = sec_inf.executar(AlocacaoSaude(verba_saude={"azul": 95.0}))

    assert set(res_inf.doses.keys()) == {"A2"}
    assert res_inf.por_regiao["azul"].gasto_transporte == pytest.approx(25.0)
    assert res_inf.doses["A2"] == pytest.approx(20.0)


def test_posto_muda_origem_da_rota_na_execucao():
    cidade = criar_cidade_com_grafo()
    params = criar_params(preco_med=1.0, custo_km=1.0)
    # Mediana de azul é A2 (x=25). De A2 até A3 custa 35 (sem posto custava 60 desde P).
    obs = _obs_padrao(
        infectados={"A3": 50.0},
        regioes_com_posto=frozenset({"azul"}),
    )

    sec = SecretarioSaude(cidade, params)
    sec.observar(obs)
    prop = sec.propor()
    assert prop.transp_min["azul"] == pytest.approx(35.0)

    res = sec.executar(AlocacaoSaude(verba_saude={"azul": 85.0}))
    assert res.por_regiao["azul"].gasto_transporte == pytest.approx(35.0)
    assert res.doses == {"A3": pytest.approx(50.0)}
    assert res.sobra_devolvida == pytest.approx(0.0)


def test_ciclo_dois_turnos_atualiza_estimativa_com_doses_executadas():
    sec = SecretarioSaude(criar_cidade_com_grafo(), criar_params())

    # Turno 1: 40 infectados em A1 -> aplica 30 doses
    sec.observar(_obs_padrao(turno=1, infectados={"A1": 40.0}))
    res1 = sec.executar(AlocacaoSaude(verba_saude={"azul": 40.0}))
    assert res1.doses["A1"] == pytest.approx(30.0)

    # Turno 2: 0 novos casos -> Î_A1 deve cair de 40 para 10 automaticamente
    sec.observar(_obs_padrao(turno=2, infectados={}))
    assert sec.infectados_est["A1"] == pytest.approx(10.0)
    assert sec.imunes_est_total["A1"] == pytest.approx(30.0)


def test_verba_em_regiao_sem_casos_retorna_integralmente_ao_saldo():
    sec = SecretarioSaude(criar_cidade_com_grafo(), criar_params())
    sec.observar(_obs_padrao(infectados={"A1": 20.0}))

    res = sec.executar(AlocacaoSaude(verba_saude={"azul": 30.0, "verde": 100.0}))
    assert res.por_regiao["verde"].gasto_total == pytest.approx(0.0)
    assert res.por_regiao["verde"].sobra_total == pytest.approx(100.0)
    assert res.sobra_devolvida == pytest.approx(100.0)