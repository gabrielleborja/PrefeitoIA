from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from src.agents.alimentacao import SecretarioAlimentacao
from src.agents.propostas import AlocacaoAlimentacao, ObservacaoAlimentacao


@dataclass(frozen=True)
class RotaFake:
    origem: str
    destinos: tuple[str, ...]
    distancia: float


def criar_cidade_teste():
    """
    Prefeitura em (0, 0).
    Região 'azul' próxima: A1=(10, 0), A2=(20, 0).
    Região 'verde' distante: V1=(200, 0), V2=(210, 0).
    """
    return SimpleNamespace(
        ids=["P", "A1", "A2", "V1", "V2"],
        regioes=("azul", "verde"),
        regiao=np.array([-1, 0, 0, 1, 1], dtype=int),
        pop=np.array([0, 1000, 1000, 1000, 1000], dtype=float),
        pos=np.array(
            [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [200.0, 0.0], [210.0, 0.0]]
        ),
        mediana=np.array([1, 3], dtype=int),  # A1 e V1
    )


def calculador_rota_euclidiano(cidade, origem, destinos, algoritmo):
    """Vizinho mais próximo com distância euclidiana para testes unitários isolados."""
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
        "cresc_fome": 0.5,
        "eficacia_cesta": 0.5,
        "fome_retorno": 0.05,
        "cestas_por_hab": 0.1,
        "duracao_seguranca": 3,
        "duracao_seguranca_dep": 6,
        "preco_cesta": 1.0,
        "custo_km": 2.0,
        "fome_max": 0.25,
    }
    base.update(overrides)
    return base


def test_proposta_zero_quando_fome_projetada_ja_esta_abaixo_do_limite():
    sec = SecretarioAlimentacao(
        criar_cidade_teste(),
        criar_params(fome_max=0.40),
        calculador_rota=calculador_rota_euclidiano,
    )
    obs = ObservacaoAlimentacao(
        turno=1,
        fome={"A1": 0.10, "A2": 0.10, "V1": 0.10, "V2": 0.10},
        seguranca={"A1": 2, "A2": 2, "V1": 2, "V2": 2},
    )
    sec.observar(obs)
    prop = sec.propor()

    assert prop.custo_minimo == pytest.approx(0.0)
    assert prop.cestas_previstas == {}
    assert prop.fome_media_projetada == pytest.approx(0.10)
    # Custos de ciclo continuam disponíveis para o Prefeito Guloso
    assert prop.custo_ciclo["verde"] > prop.custo_ciclo_dep["verde"]
    assert prop.custo_ciclo["azul"] > prop.custo_ciclo_dep["azul"]


def test_sacrifica_regiao_distante_para_minimizar_custo_e_garante_fome_max():
    sec = SecretarioAlimentacao(
        criar_cidade_teste(),
        criar_params(fome_max=0.25),
        calculador_rota=calculador_rota_euclidiano,
    )
    obs = ObservacaoAlimentacao(
        turno=2,
        fome={"A1": 0.25, "A2": 0.25, "V1": 0.25, "V2": 0.25},
        seguranca={"A1": 1, "A2": 1, "V1": 1, "V2": 1},
    )
    sec.observar(obs)
    prop = sec.propor()

    assert prop.custo_minimo > 0.0
    assert prop.fome_media_projetada <= 0.25 + 1e-9
    # Prefere a região azul (próxima) e sacrifica a verde (distante)
    assert any(b in prop.cestas_previstas for b in ("A1", "A2"))
    assert "V1" not in prop.cestas_previstas
    assert "V2" not in prop.cestas_previstas

    res = sec.executar(AlocacaoAlimentacao(verba_total=prop.custo_minimo))
    assert res.gasto_total == pytest.approx(prop.custo_minimo)
    assert res.sobra_devolvida == pytest.approx(0.0)


def test_reserva_regional_forca_entrega_na_regiao_distante():
    sec = SecretarioAlimentacao(
        criar_cidade_teste(),
        criar_params(fome_max=0.25),
        calculador_rota=calculador_rota_euclidiano,
    )
    obs = ObservacaoAlimentacao(
        turno=3,
        fome={"A1": 0.25, "A2": 0.25, "V1": 0.25, "V2": 0.25},
        seguranca={"A1": 1, "A2": 1, "V1": 1, "V2": 1},
    )
    sec.observar(obs)
    prop = sec.propor()

    # Reserva específica para a região verde (custo até V1 = 200*2 + 100*1 = 500)
    aloc = AlocacaoAlimentacao(
        verba_total=prop.custo_minimo + 600.0,
        reserva_regional={"verde": 600.0},
    )
    res = sec.executar(aloc)

    assert "V1" in res.cestas
    assert res.cestas["V1"] >= 100.0
    assert res.gasto_total <= aloc.verba_total + 1e-9


def test_deposito_muda_origem_para_mediana_e_barateia_transporte():
    sec = SecretarioAlimentacao(
        criar_cidade_teste(),
        criar_params(fome_max=0.20),
        calculador_rota=calculador_rota_euclidiano,
    )
    obs_sem = ObservacaoAlimentacao(
        turno=4,
        fome={"A1": 0.0, "A2": 0.0, "V1": 0.50, "V2": 0.50},
        seguranca={"A1": 3, "A2": 3, "V1": 1, "V2": 1},
        regioes_com_deposito=frozenset(),
    )
    obs_com = ObservacaoAlimentacao(
        turno=4,
        fome={"A1": 0.0, "A2": 0.0, "V1": 0.50, "V2": 0.50},
        seguranca={"A1": 3, "A2": 3, "V1": 1, "V2": 1},
        regioes_com_deposito=frozenset({"verde"}),
    )

    sec.observar(obs_sem)
    prop_sem = sec.propor()

    sec.observar(obs_com)
    prop_com = sec.propor()

    # Com depósito em V1, a rota sai de V1 em vez de P (200 de distância economizados)
    assert prop_com.custo_transporte < prop_sem.custo_transporte
    assert prop_com.custo_minimo < prop_sem.custo_minimo


def test_verba_extra_reduz_fome_alem_do_minimo_e_devolve_sobra_quando_zera():
    sec = SecretarioAlimentacao(
        criar_cidade_teste(),
        criar_params(fome_max=0.30),
        calculador_rota=calculador_rota_euclidiano,
    )
    obs = ObservacaoAlimentacao(
        turno=5,
        fome={"A1": 0.40, "A2": 0.40, "V1": 0.10, "V2": 0.10},
        seguranca={"A1": 1, "A2": 1, "V1": 3, "V2": 3},
    )
    sec.observar(obs)
    prop = sec.propor()

    res_min = sec.executar(AlocacaoAlimentacao(verba_total=prop.custo_minimo))
    res_extra = sec.executar(AlocacaoAlimentacao(verba_total=prop.custo_minimo + 500.0))

    assert sum(res_extra.cestas.values()) > sum(res_min.cestas.values())
    assert res_extra.gasto_total <= prop.custo_minimo + 500.0 + 1e-9

    # Com verba gigantesca, zera a fome possível e devolve o excesso ao caixa
    res_ilimitada = sec.executar(AlocacaoAlimentacao(verba_total=100_000.0))
    assert res_ilimitada.sobra_devolvida > 90_000.0


def test_subfinanciamento_nunca_excede_verba_recebida():
    sec = SecretarioAlimentacao(
        criar_cidade_teste(),
        criar_params(fome_max=0.10),
        calculador_rota=calculador_rota_euclidiano,
    )
    obs = ObservacaoAlimentacao(
        turno=6,
        fome={"A1": 0.40, "A2": 0.40, "V1": 0.40, "V2": 0.40},
        seguranca={"A1": 1, "A2": 1, "V1": 1, "V2": 1},
    )
    sec.observar(obs)
    prop = sec.propor()

    verba_curta = prop.custo_minimo * 0.4
    res = sec.executar(AlocacaoAlimentacao(verba_total=verba_curta))

    assert res.gasto_total <= verba_curta + 1e-9
    assert res.sobra_devolvida >= 0.0


def test_suporta_cestas_por_hab_igual_a_zero():
    sec = SecretarioAlimentacao(
        criar_cidade_teste(),
        criar_params(cestas_por_hab=0.0, fome_max=0.10),
        calculador_rota=calculador_rota_euclidiano,
    )
    obs = ObservacaoAlimentacao(
        turno=1,
        fome={"A1": 0.0, "A2": 0.0, "V1": 0.20, "V2": 0.20},
        seguranca={"A1": 1, "A2": 1, "V1": 2, "V2": 2},
    )
    sec.observar(obs)
    prop = sec.propor()

    assert prop.fome_media_projetada <= 0.10 + 1e-9
    for qtd in prop.cestas_previstas.values():
        assert qtd > 0.0