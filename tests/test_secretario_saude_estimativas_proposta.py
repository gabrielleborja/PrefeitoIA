from dataclasses import dataclass
import math
from types import SimpleNamespace

import numpy as np
import pytest

import src.agents as agents_pkg
from src.agents import ObservacaoSaude, PropostaSaudeRegiao, SecretarioSaude


@dataclass(frozen=True)
class RotaFake:
    origem: str
    destinos: tuple[str, ...]
    distancia: float


def criar_cidade_teste():
    return SimpleNamespace(
        ids=["P", "A1", "A2", "V1", "V2"],
        regioes=("azul", "verde"),
        regiao=np.array([-1, 0, 0, 1, 1], dtype=int),
        pop=np.array([0, 1000, 1000, 1500, 500], dtype=float),
        pos=np.array(
            [
                [0.0, 0.0],
                [50.0, 0.0],
                [80.0, 0.0],
                [200.0, 0.0],
                [220.0, 0.0],
            ]
        ),
        mediana=np.array([1, 3], dtype=int),  # A1 e V1
    )


def calculador_rota_euclidiano(cidade, origem, destinos, algoritmo):
    idx_por_id = {nid: i for i, nid in enumerate(cidade.ids)}
    atual = origem
    restantes = set(destinos)
    ordem = []
    dist_total = 0.0

    while restantes:
        pos_atual = cidade.pos[idx_por_id[atual]]
        prox = min(
            sorted(restantes),
            key=lambda b: float(np.linalg.norm(cidade.pos[idx_por_id[b]] - pos_atual)),
        )
        dist_total += float(np.linalg.norm(cidade.pos[idx_por_id[prox]] - pos_atual))
        ordem.append(prox)
        restantes.remove(prox)
        atual = prox

    return RotaFake(origem=origem, destinos=tuple(ordem), distancia=dist_total)


def criar_params(**overrides):
    base = {
        "p_notif_min": 0.2,
        "p_notif_max": 0.9,
        "escala_dist": 100.0,
        "duracao_imunidade": 3,
        "preco_med": 5.0,
        "custo_km": 2.0,
    }
    base.update(overrides)
    return base


def test_exports_de_agents_estao_completos():
    for nome in agents_pkg.__all__:
        assert hasattr(agents_pkg, nome)


def test_p_notif_com_e_sem_posto_e_estimativas_iniciais():
    sec = SecretarioSaude(
        criar_cidade_teste(),
        criar_params(),
        calculador_rota=calculador_rota_euclidiano,
    )

    p_a1_esperado = 0.2 + 0.7 * math.exp(-50.0 / 100.0)
    p_v1_esperado = 0.2 + 0.7 * math.exp(-200.0 / 100.0)

    obs = ObservacaoSaude(
        turno=1,
        notificados={
            "A1": 100.0 * p_a1_esperado,
            "A2": 0.0,
            "V1": 200.0 * p_v1_esperado,
            "V2": 0.0,
        },
    )
    sec.observar(obs)

    assert sec.p_notif_atual["A1"] == pytest.approx(p_a1_esperado)
    assert sec.p_notif_atual["V1"] == pytest.approx(p_v1_esperado)
    assert sec.novos_est["A1"] == pytest.approx(100.0)
    assert sec.novos_est["V1"] == pytest.approx(200.0)
    assert sec.infectados_est["A1"] == pytest.approx(100.0)
    assert sec.infectados_est["V1"] == pytest.approx(200.0)
    assert sec.suscetiveis_est["A1"] == pytest.approx(900.0)
    assert sec.suscetiveis_est["V1"] == pytest.approx(1300.0)


def test_posto_eleva_p_notif_para_p_max():
    sec = SecretarioSaude(
        criar_cidade_teste(),
        criar_params(),
        calculador_rota=calculador_rota_euclidiano,
    )
    obs = ObservacaoSaude(
        turno=1,
        notificados={"A1": 0.0, "A2": 0.0, "V1": 90.0, "V2": 45.0},
        regioes_com_posto=frozenset({"verde"}),
    )
    sec.observar(obs)

    assert sec.p_notif_atual["V1"] == pytest.approx(0.9)
    assert sec.p_notif_atual["V2"] == pytest.approx(0.9)
    assert sec.novos_est["V1"] == pytest.approx(100.0)
    assert sec.novos_est["V2"] == pytest.approx(50.0)


def test_proposta_pr_por_regiao_transp_min_e_dist_rota_posto():
    sec = SecretarioSaude(
        criar_cidade_teste(),
        criar_params(preco_med=5.0, custo_km=2.0),
        calculador_rota=calculador_rota_euclidiano,
    )
    p_v1 = 0.2 + 0.7 * math.exp(-200.0 / 100.0)
    p_v2 = 0.2 + 0.7 * math.exp(-220.0 / 100.0)

    obs = ObservacaoSaude(
        turno=1,
        notificados={
            "A1": 0.0,
            "A2": 0.0,
            "V1": 100.0 * p_v1,
            "V2": 50.0 * p_v2,
        },
    )
    sec.observar(obs)
    prop = sec.propor()

    assert prop.infectados_est_reg["azul"] == pytest.approx(0.0)
    assert prop.pedido["azul"] == pytest.approx(0.0)
    assert prop.transp_min["azul"] == pytest.approx(0.0)

    assert prop.infectados_est_reg["verde"] == pytest.approx(150.0)
    assert prop.med_previsto["verde"] == pytest.approx(750.0)
    assert prop.dist_rota["verde"] == pytest.approx(220.0)
    assert prop.transp_previsto["verde"] == pytest.approx(440.0)
    assert prop.pedido["verde"] == pytest.approx(1190.0)
    assert prop.transp_min["verde"] == pytest.approx(400.0)  # P -> V1 (200 * 2)
    assert prop.dist_rota_posto["verde"] == pytest.approx(20.0)  # V1 -> V2


def test_evolucao_multiturno_doses_e_fila_de_imunidade():
    sec = SecretarioSaude(
        criar_cidade_teste(),
        criar_params(duracao_imunidade=3),
        calculador_rota=calculador_rota_euclidiano,
    )
    p_fixo = {"A1": 0.5, "A2": 0.5, "V1": 0.5, "V2": 0.5}

    sec.observar(
        ObservacaoSaude(
            turno=1,
            notificados={"A1": 50.0, "A2": 0.0, "V1": 0.0, "V2": 0.0},
            p_notif=p_fixo,
        )
    )
    sec.registrar_doses_aplicadas({"A1": 60.0})

    sec.observar(
        ObservacaoSaude(
            turno=2,
            notificados={"A1": 10.0, "A2": 0.0, "V1": 0.0, "V2": 0.0},
            p_notif=p_fixo,
        )
    )
    assert sec.infectados_est["A1"] == pytest.approx(60.0)
    assert sec.imunes_est_total["A1"] == pytest.approx(60.0)
    assert sec.suscetiveis_est["A1"] == pytest.approx(880.0)

    for t in (3, 4):
        sec.observar(
            ObservacaoSaude(
                turno=t,
                notificados={"A1": 0.0, "A2": 0.0, "V1": 0.0, "V2": 0.0},
                p_notif=p_fixo,
            )
        )
        assert sec.imunes_est_total["A1"] == pytest.approx(60.0)

    sec.observar(
        ObservacaoSaude(
            turno=5,
            notificados={"A1": 0.0, "A2": 0.0, "V1": 0.0, "V2": 0.0},
            p_notif=p_fixo,
        )
    )
    assert sec.imunes_est_total["A1"] == pytest.approx(0.0)
    assert sec.suscetiveis_est["A1"] == pytest.approx(940.0)


def test_idempotencia_e_clone():
    sec = SecretarioSaude(
        criar_cidade_teste(),
        criar_params(),
        calculador_rota=calculador_rota_euclidiano,
    )
    p_fixo = {"A1": 0.5, "A2": 0.5, "V1": 0.5, "V2": 0.5}
    obs = ObservacaoSaude(
        turno=1,
        notificados={"A1": 25.0, "A2": 0.0, "V1": 0.0, "V2": 0.0},
        p_notif=p_fixo,
    )
    sec.observar(obs)
    sec.observar(obs)
    assert sec.infectados_est["A1"] == pytest.approx(50.0)

    clone = sec.clonar()
    clone.observar(
        ObservacaoSaude(
            turno=2,
            notificados={"A1": 50.0, "A2": 0.0, "V1": 0.0, "V2": 0.0},
            p_notif=p_fixo,
        )
    )
    assert sec.infectados_est["A1"] == pytest.approx(50.0)
    assert clone.infectados_est["A1"] == pytest.approx(150.0)