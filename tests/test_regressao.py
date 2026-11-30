import numpy as np
import pytest

from src.algorithms.regressao import RegressorContagio, ResultadoRegressao
from src.environment.saude import passo_saude
from src.environment.state import estado_inicial
from src.utils import criar_rng
from tests.helpers import cidade_teste_real, params_reais


def _criar_cidade_sintetica(seed: int = 7, n_bairros: int = 10):
    rng = criar_rng(seed)
    A = np.zeros((n_bairros, n_bairros), dtype=float)
    # Anel conectado + cordas aleatórias para variar graus e vizinhanças
    for i in range(n_bairros):
        j = (i + 1) % n_bairros
        A[i, j] = 1.0
        A[j, i] = 1.0
    for i in range(n_bairros):
        for j in range(i + 2, n_bairros):
            if rng.random() < 0.25:
                A[i, j] = 1.0
                A[j, i] = 1.0
    pop = rng.integers(3000, 12000, size=n_bairros).astype(float)
    return A, pop


def _simular_episodio_sintetico(
    *,
    seed: int,
    n_turnos: int,
    beta0_por_turno,
    c_real: float,
    alpha_real: float,
    saturacao_exponencial: bool = False,
    com_ruido_subnotificacao: bool = False,
):
    rng = criar_rng(seed)
    A, pop = _criar_cidade_sintetica(seed=seed, n_bairros=10)
    n = len(pop)

    I = pop * rng.uniform(0.01, 0.06, size=n)
    S = pop - I
    p_notif = rng.uniform(0.35, 0.90, size=n)

    transicoes = []
    for t in range(1, n_turnos + 1):
        beta0 = float(beta0_por_turno(t)) if callable(beta0_por_turno) else float(beta0_por_turno)
        # Fome varia entre bairros e turnos para garantir identificabilidade de c
        fome = np.clip(
            rng.uniform(0.0, 0.55, size=n) + 0.05 * np.sin(t * 0.4 + np.arange(n)),
            0.0,
            1.0,
        )

        p = I / pop
        v = (A @ I) / pop
        lambdas = beta0 * (1.0 + c_real * fome) * (p + alpha_real * v)
        if saturacao_exponencial:
            fracao = 1.0 - np.exp(-np.maximum(0.0, lambdas))
        else:
            fracao = np.clip(lambdas, 0.0, 1.0)

        novos_reais = S * fracao

        if com_ruido_subnotificacao:
            contagem_real = rng.poisson(np.maximum(0.0, novos_reais))
            notificados = rng.binomial(np.minimum(contagem_real, S.astype(int)), p_notif)
            novos_obs = notificados / p_notif
        else:
            novos_obs = novos_reais

        transicoes.append(
            {
                "turno": t,
                "beta0_real": beta0,
                "S": S.copy(),
                "I": I.copy(),
                "pop": pop.copy(),
                "fome": fome.copy(),
                "novos_reais": novos_reais.copy(),
                "novos_obs": novos_obs.copy(),
                "p_notif": p_notif.copy(),
            }
        )

        # Recuperação parcial + perda de imunidade simples para manter dinâmica ativa
        curados = 0.25 * I
        re_suscetiveis = 0.15 * (pop - S - I)
        S = np.clip(S - novos_reais + re_suscetiveis, 0.0, pop)
        I = np.clip(I + novos_reais - curados, 0.0, pop)

    return A, pop, transicoes


def test_recuperacao_exata_sem_ruido():
    beta0_real, c_real, alpha_real = 0.22, 1.35, 0.14
    A, _, transicoes = _simular_episodio_sintetico(
        seed=42,
        n_turnos=20,
        beta0_por_turno=beta0_real,
        c_real=c_real,
        alpha_real=alpha_real,
        com_ruido_subnotificacao=False,
    )

    reg = RegressorContagio(
        A,
        beta0_inicial=0.5,
        acoplamento_fome_inicial=0.1,
        contagio_vizinhos_inicial=0.0,
    )

    resultados = [
        reg.atualizar(tr["S"], tr["I"], tr["pop"], tr["fome"], tr["novos_obs"])
        for tr in transicoes
    ]

    ultimo = resultados[-1]
    assert isinstance(ultimo, ResultadoRegressao)
    assert ultimo.beta0 == pytest.approx(beta0_real, abs=0.01)
    assert ultimo.acoplamento_fome == pytest.approx(c_real, abs=0.05)
    assert ultimo.contagio_vizinhos == pytest.approx(alpha_real, abs=0.02)
    assert ultimo.erro_mae < 1e-2
    assert resultados[0].erro_mae > ultimo.erro_mae


def test_recuperacao_com_saturacao_exponencial():
    beta0_real, c_real, alpha_real = 0.25, 1.0, 0.12
    A, _, transicoes = _simular_episodio_sintetico(
        seed=11,
        n_turnos=20,
        beta0_por_turno=beta0_real,
        c_real=c_real,
        alpha_real=alpha_real,
        saturacao_exponencial=True,
        com_ruido_subnotificacao=False,
    )

    reg = RegressorContagio(
        A,
        saturacao_exponencial=True,
        beta0_inicial=0.1,
        acoplamento_fome_inicial=0.2,
        contagio_vizinhos_inicial=0.0,
    )
    for tr in transicoes:
        res = reg.atualizar(tr["S"], tr["I"], tr["pop"], tr["fome"], tr["novos_obs"])

    assert res.beta0 == pytest.approx(beta0_real, abs=0.01)
    assert res.acoplamento_fome == pytest.approx(c_real, abs=0.05)
    assert res.contagio_vizinhos == pytest.approx(alpha_real, abs=0.02)
    assert res.erro_mae < 1e-2


def test_convergencia_com_ruido_de_subnotificacao():
    beta0_real, c_real, alpha_real = 0.20, 1.0, 0.10
    A, _, transicoes = _simular_episodio_sintetico(
        seed=123,
        n_turnos=35,
        beta0_por_turno=beta0_real,
        c_real=c_real,
        alpha_real=alpha_real,
        com_ruido_subnotificacao=True,
    )

    reg = RegressorContagio(
        A,
        fator_esquecimento=0.88,
        beta0_inicial=0.45,
        acoplamento_fome_inicial=0.0,
        contagio_vizinhos_inicial=0.3,
    )

    resultados = [
        reg.atualizar(
            tr["S"],
            tr["I"],
            tr["pop"],
            tr["fome"],
            tr["novos_obs"],
            p_notif=tr["p_notif"],
        )
        for tr in transicoes
    ]

    # Média dos últimos 5 turnos deve ficar bem próxima dos valores reais
    b0_est = float(np.mean([r.beta0 for r in resultados[-5:]]))
    c_est = float(np.mean([r.acoplamento_fome for r in resultados[-5:]]))
    a_est = float(np.mean([r.contagio_vizinhos for r in resultados[-5:]]))

    assert b0_est == pytest.approx(beta0_real, abs=0.04)
    assert c_est == pytest.approx(c_real, abs=0.35)
    assert a_est == pytest.approx(alpha_real, abs=0.05)
    assert not any(r.mudanca_regime for r in resultados[5:])


def test_adaptacao_a_mudanca_abrupta_de_beta0():
    c_real, alpha_real = 1.0, 0.10
    A, _, transicoes = _simular_episodio_sintetico(
        seed=99,
        n_turnos=45,
        beta0_por_turno=lambda t: 0.18 if t <= 20 else 0.42,
        c_real=c_real,
        alpha_real=alpha_real,
        com_ruido_subnotificacao=True,
    )

    reg = RegressorContagio(
        A,
        beta0_inicial=0.18,
        acoplamento_fome_inicial=0.5,
        contagio_vizinhos_inicial=0.1,
    )

    resultados = [
        reg.atualizar(
            tr["S"],
            tr["I"],
            tr["pop"],
            tr["fome"],
            tr["novos_obs"],
            p_notif=tr["p_notif"],
        )
        for tr in transicoes
    ]

    # Antes da troca (turno 20): perto de 0.18
    assert resultados[19].beta0 == pytest.approx(0.18, abs=0.04)

    # Na transição (turnos 21-22): erro dispara e mudança de regime é detectada
    erro_antes = resultados[19].erro_relativo_global
    erro_na_troca = resultados[20].erro_relativo_global
    assert erro_na_troca > erro_antes * 2.0
    assert any(r.mudanca_regime for r in resultados[20:23])

    # Poucos turnos depois (turnos 26-45): erro volta a cair e beta0 converge para 0.42
    erro_pos_adaptacao = float(np.mean([r.erro_relativo_global for r in resultados[26:32]]))
    assert erro_pos_adaptacao < erro_na_troca * 0.45
    assert resultados[27].beta0 == pytest.approx(0.42, abs=0.06)
    assert resultados[-1].beta0 == pytest.approx(0.42, abs=0.05)


def test_reducao_abrupta_de_beta0_tambem_adapta():
    A, _, transicoes = _simular_episodio_sintetico(
        seed=77,
        n_turnos=40,
        beta0_por_turno=lambda t: 0.40 if t <= 18 else 0.12,
        c_real=0.8,
        alpha_real=0.15,
        com_ruido_subnotificacao=False,
    )

    reg = RegressorContagio(A)
    resultados = [
        reg.atualizar(tr["S"], tr["I"], tr["pop"], tr["fome"], tr["novos_obs"])
        for tr in transicoes
    ]

    assert resultados[17].beta0 == pytest.approx(0.40, abs=0.02)
    assert any(r.mudanca_regime for r in resultados[18:21])
    assert resultados[24].beta0 == pytest.approx(0.12, abs=0.03)
    assert resultados[-1].erro_mae < 1e-2


def test_casos_de_borda_e_nao_negatividade():
    A = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
        ]
    )
    pop = np.array([1000.0, 2000.0, 1500.0])
    reg = RegressorContagio(A)

    # 1. Cidade totalmente sem infectados
    res_zero = reg.atualizar(
        S=pop,
        I=np.zeros(3),
        pop=pop,
        fome=np.array([0.2, 0.2, 0.2]),
        novos=np.zeros(3),
    )
    assert res_zero.amostras_validas == 0
    assert res_zero.erro_mae == 0.0

    # 2. Suscetíveis zerados em toda a cidade
    res_sat = reg.atualizar(
        S=np.zeros(3),
        I=pop * 0.5,
        pop=pop,
        fome=np.array([0.3, 0.3, 0.3]),
        novos=np.zeros(3),
    )
    assert res_sat.amostras_validas == 0

    # 3. Fome idêntica entre bairros (colinearidade entre beta0 e c) e valores negativos descartados
    res_colinear = reg.atualizar(
        S=np.array([900.0, 1800.0, 1400.0]),
        I=np.array([100.0, 200.0, 100.0]),
        pop=pop,
        fome=np.array([0.25, 0.25, 0.25]),
        novos=np.array([25.0, 45.0, 30.0]),
    )
    assert res_colinear.amostras_validas == 3
    for val in (
        res_colinear.beta0,
        res_colinear.acoplamento_fome,
        res_colinear.contagio_vizinhos,
        res_colinear.erro_mae,
    ):
        assert np.isfinite(val)
        assert val >= 0.0


def test_validacao_de_entradas_resetar_e_clonar():
    A = np.array([[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError):
        RegressorContagio(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        RegressorContagio(np.array([[0.0, -1.0], [-1.0, 0.0]]))
    with pytest.raises(ValueError):
        RegressorContagio(A, fator_esquecimento=0.0)
    with pytest.raises(ValueError):
        RegressorContagio(A, fator_esquecimento=0.8, fator_esquecimento_adaptativo=-0.1)
    with pytest.raises(ValueError):
        RegressorContagio(A, fator_esquecimento=0.8, fator_esquecimento_adaptativo=0.9)

    reg = RegressorContagio(A, beta0_inicial=0.2, acoplamento_fome_inicial=0.5, contagio_vizinhos_inicial=0.1)
    with pytest.raises(ValueError):
        reg.prever_novos(np.zeros(3), np.zeros(2), np.ones(2), np.zeros(2))
    pop = np.array([1000.0, 1000.0])
    reg.atualizar(
        S=np.array([900.0, 950.0]),
        I=np.array([100.0, 50.0]),
        pop=pop,
        fome=np.array([0.1, 0.4]),
        novos=np.array([30.0, 25.0]),
    )
    assert len(reg.historico) == 1

    clone = reg.clonar()
    params_antes = reg.parametros_estimados
    clone.atualizar(
        S=np.array([800.0, 900.0]),
        I=np.array([200.0, 100.0]),
        pop=pop,
        fome=np.array([0.5, 0.5]),
        novos=np.array([120.0, 90.0]),
    )
    assert reg.parametros_estimados == params_antes
    assert len(reg.historico) == 1
    assert len(clone.historico) == 2

    reg.resetar()
    assert reg.parametros_estimados == (0.2, 0.5, 0.1)
    assert reg.historico == ()


def test_regressao_alinhada_com_passo_saude_real():
    cidade = cidade_teste_real()
    params = params_reais(beta0=0.22, acoplamento_fome=1.15, contagio_vizinhos=0.14)
    rng = criar_rng(17)
    estado = estado_inicial(cidade, params, rng)
    estado.I = np.array([250.0, 120.0, 80.0])
    estado.S = cidade.pop - estado.I

    reg = RegressorContagio(
        cidade.A,
        beta0_inicial=0.45,
        acoplamento_fome_inicial=0.2,
        contagio_vizinhos_inicial=0.0,
    )

    for t in range(1, 20):
        estado.fome = np.clip(
            rng.uniform(0.05, 0.55, size=cidade.n) + 0.05 * np.sin(t + np.arange(cidade.n)),
            0.0,
            1.0,
        )
        S_antes = estado.S.copy()
        I_antes = estado.I.copy()
        fome_antes = estado.fome.copy()
        doses = 0.2 * I_antes
        novos, _ = passo_saude(estado, cidade, doses)
        res = reg.atualizar(S_antes, I_antes, cidade.pop, fome_antes, novos)

    assert res.beta0 == pytest.approx(params.beta0, abs=0.01)
    assert res.acoplamento_fome == pytest.approx(params.acoplamento_fome, abs=0.05)
    assert res.contagio_vizinhos == pytest.approx(params.contagio_vizinhos, abs=0.02)
    assert res.erro_mae < 0.05
    assert res.erro_relativo_global < 1e-3
