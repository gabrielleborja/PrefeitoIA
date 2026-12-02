import numpy as np
import pytest

import src.agents as agents_pkg
from src.agents import AlocacaoSaude, ObservacaoSaude, SecretarioSaude
from src.environment.state import estado_inicial
from src.utils import criar_rng
from tests.helpers import cidade_teste_real, p_notif_real, params_reais


def test_exports_de_agents_estao_completos():
    for nome in agents_pkg.__all__:
        assert hasattr(agents_pkg, nome)


def test_observacao_saude_exige_p_notif_e_nao_tem_dist_posto():
    assert not hasattr(ObservacaoSaude, "dist_posto")
    with pytest.raises(TypeError):
        ObservacaoSaude(  # type: ignore[call-arg]
            turno=1,
            notificados=np.zeros(3),
            posto=np.zeros(2, dtype=bool),
        )


def test_estimativas_iniciais_usam_p_notif_recebido_em_arrays():
    cidade = cidade_teste_real()
    params = params_reais()
    estado = estado_inicial(cidade, params, criar_rng(7))
    p_notif = p_notif_real(estado, cidade)

    sec = SecretarioSaude(cidade, params)
    novos_reais = np.array([100.0, 50.0, 200.0])
    obs = ObservacaoSaude(
        turno=1,
        notificados=novos_reais * p_notif,
        p_notif=p_notif,
        posto=estado.posto.copy(),
    )
    sec.observar(obs)

    assert np.allclose(sec.p_notif_atual, p_notif)
    assert np.allclose(sec.novos_est, novos_reais)
    assert np.allclose(sec.infectados_est, novos_reais)
    assert np.allclose(sec.suscetiveis_est, cidade.pop - novos_reais)


def test_proposta_pr_por_regiao_transp_min_e_dist_rota_posto():
    cidade = cidade_teste_real()
    params = params_reais(preco_med=5.0, custo_km=2.0)
    sec = SecretarioSaude(cidade, params)

    # cidade_teste.json:
    #   norte (idx 0): N1=(0,100), N2=(100,150), mediana=N1
    #   sul   (idx 1): S1=(50,-120), mediana=S1, dist(P, S1) = 130
    p_notif = np.array([0.5, 0.5, 0.5])
    obs = ObservacaoSaude(
        turno=1,
        notificados=np.array([0.0, 0.0, 75.0]),  # 150 infectados estimados em S1
        p_notif=p_notif,
        posto=np.array([False, False], dtype=bool),
    )
    sec.observar(obs)
    prop = sec.propor()

    assert prop.infectados_est_reg.shape == (len(cidade.regioes),)
    assert prop.pedido.shape == (len(cidade.regioes),)
    assert prop.infectados_est_reg[0] == pytest.approx(0.0)
    assert prop.pedido[0] == pytest.approx(0.0)
    assert prop.transp_min[0] == pytest.approx(0.0)

    # Região sul: S1 com 150 infectados, M_r = 750, dist(P, S1) = 130, T_r = 260, P_r = 1010
    assert prop.infectados_est_reg[1] == pytest.approx(150.0)
    assert prop.med_previsto[1] == pytest.approx(750.0)
    assert prop.dist_rota[1] == pytest.approx(130.0)
    assert prop.transp_previsto[1] == pytest.approx(260.0)
    assert prop.pedido[1] == pytest.approx(1010.0)
    assert prop.transp_min[1] == pytest.approx(260.0)
    # Com posto na região sul (mediana = S1), dist_rota_posto = 0
    assert prop.dist_rota_posto[1] == pytest.approx(0.0)


def test_evolucao_multiturno_doses_e_fila_de_imunidade():
    cidade = cidade_teste_real()
    params = params_reais(duracao_imunidade=3)
    sec = SecretarioSaude(cidade, params)
    p_fixo = np.full(cidade.n, 0.5)
    posto = np.zeros(len(cidade.regioes), dtype=bool)

    sec.observar(
        ObservacaoSaude(
            turno=1,
            notificados=np.array([50.0, 0.0, 0.0]),  # 100 novos em N1
            p_notif=p_fixo,
            posto=posto,
        )
    )
    sec.registrar_doses_aplicadas(np.array([60.0, 0.0, 0.0]))

    sec.observar(
        ObservacaoSaude(
            turno=2,
            notificados=np.array([10.0, 0.0, 0.0]),  # +20 novos - 60 doses -> 60
            p_notif=p_fixo,
            posto=posto,
        )
    )
    assert sec.infectados_est[0] == pytest.approx(60.0)
    assert sec.imunes_est_total[0] == pytest.approx(60.0)
    assert sec.suscetiveis_est[0] == pytest.approx(cidade.pop[0] - 60.0 - 60.0)

    for t in (3, 4):
        sec.observar(
            ObservacaoSaude(
                turno=t,
                notificados=np.zeros(cidade.n),
                p_notif=p_fixo,
                posto=posto,
            )
        )
        assert sec.imunes_est_total[0] == pytest.approx(60.0)

    # No turno 5, as 60 doses do turno 2 saem da fila de T_imune = 3
    sec.observar(
        ObservacaoSaude(
            turno=5,
            notificados=np.zeros(cidade.n),
            p_notif=p_fixo,
            posto=posto,
        )
    )
    assert sec.imunes_est_total[0] == pytest.approx(0.0)
    assert sec.suscetiveis_est[0] == pytest.approx(cidade.pop[0] - 60.0)


def test_idempotencia_e_clone_com_execucao():
    cidade = cidade_teste_real()
    params = params_reais()
    sec = SecretarioSaude(cidade, params)
    p_fixo = np.full(cidade.n, 0.5)
    posto = np.zeros(len(cidade.regioes), dtype=bool)
    obs = ObservacaoSaude(
        turno=1,
        notificados=np.array([25.0, 0.0, 0.0]),
        p_notif=p_fixo,
        posto=posto,
    )
    sec.observar(obs)
    sec.observar(obs)  # idempotente no mesmo turno
    assert sec.infectados_est[0] == pytest.approx(50.0)

    clone = sec.clonar()
    prop_clone = clone.propor()
    res_clone = clone.executar(AlocacaoSaude(verba_saude=prop_clone.pedido))
    clone.observar(
        ObservacaoSaude(
            turno=2,
            notificados=np.array([50.0, 0.0, 0.0]),
            p_notif=p_fixo,
            posto=posto,
        )
    )

    assert res_clone.doses[0] == pytest.approx(50.0)
    assert clone.infectados_est[0] == pytest.approx(100.0)
    # Original permanece intocado
    assert sec.infectados_est[0] == pytest.approx(50.0)
    assert sec.imunes_est_total[0] == pytest.approx(0.0)
    assert sec.ultima_proposta is None
    assert sec.ultimo_resultado is None


def test_carregar_estimativas_atualiza_estado_publicamente_e_preserva_idempotencia():
    cidade = cidade_teste_real()
    params = params_reais(duracao_imunidade=3)
    sec = SecretarioSaude(cidade, params)
    p_fixo = np.full(cidade.n, 0.5)
    posto = np.zeros(len(cidade.regioes), dtype=bool)
    obs = ObservacaoSaude(
        turno=2,
        notificados=np.array([15.0, 10.0, 5.0]),
        p_notif=p_fixo,
        posto=posto,
    )
    imunes_2d = np.array(
        [
            [10.0, 20.0, 30.0],
            [0.0, 5.0, 5.0],
            [1.0, 2.0, 3.0],
        ]
    )
    inf_est = np.array([120.0, 40.0, 20.0])
    novos_est = np.array([30.0, 20.0, 10.0])

    sec.carregar_estimativas(
        obs,
        infectados_est=inf_est,
        novos_est=novos_est,
        imunes_est=imunes_2d,
    )

    assert sec.ultima_observacao == obs
    assert np.allclose(sec.infectados_est, inf_est)
    assert np.allclose(sec.novos_est, novos_est)
    assert np.allclose(sec.imunes_est, imunes_2d)
    assert np.allclose(sec.imunes_est_total, np.array([60.0, 10.0, 6.0]))
    assert np.allclose(
        sec.suscetiveis_est,
        cidade.pop - inf_est - np.array([60.0, 10.0, 6.0]),
    )
    assert np.allclose(sec.p_notif_atual, p_fixo)

    # Re-observar o mesmo turno não duplica novos casos
    sec.observar(obs)
    assert np.allclose(sec.infectados_est, inf_est)

    # Avançar para o próximo turno usa normalmente as estimativas carregadas
    prop = sec.propor()
    res = sec.executar(AlocacaoSaude(verba_saude=prop.pedido))
    sec.observar(
        ObservacaoSaude(
            turno=3,
            notificados=np.zeros(cidade.n),
            p_notif=p_fixo,
            posto=posto,
        )
    )
    assert np.allclose(sec.infectados_est, np.maximum(0.0, inf_est - res.doses))

    with pytest.raises(ValueError, match="Turno da proposta"):
        sec.carregar_estimativas(
            ObservacaoSaude(turno=4, notificados=np.zeros(cidade.n), p_notif=p_fixo, posto=posto),
            proposta=prop,
        )
