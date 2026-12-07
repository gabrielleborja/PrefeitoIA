from dataclasses import replace
import math

import networkx as nx
import numpy as np
import pytest

from src.agents import ObservacaoAlimentacao, SecretarioAlimentacao, SecretarioSaude
from src.agents.prefeito_base import criar_contexto_turno
from src.agents.prefeito_nivel3 import (
    PrefeitoNivel3,
    RegistroErroNivel3,
    calcular_erros_parametros,
)
from src.agents.prefeito_reativo import PrefeitoReativo
from src.environment.cidade import montar_cidade
from src.environment.economia import passo_economia
from src.environment.fome import aplicar_entregas, passo_fome
from src.environment.instalacoes import construir
from src.environment.notificacao import calcular_p_notif, notificar, observacao_saude
from src.environment.saude import passo_saude
from src.environment.state import estado_inicial
from src.utils import criar_rng
from tests.helpers import cidade_teste_real, params_reais


def _cidade_multi_regiao():
    """Cidade com 6 bairros em 3 regiões para estimabilidade de beta0, c e alpha."""
    grafo = nx.Graph()
    coords = {
        "P": (0.0, 0.0, None, 0),
        "N1": (0.0, 80.0, "norte", 4000),
        "N2": (30.0, 110.0, "norte", 3500),
        "S1": (0.0, -80.0, "sul", 4000),
        "S2": (40.0, -110.0, "sul", 3000),
        "L1": (110.0, 0.0, "leste", 3500),
        "L2": (140.0, 30.0, "leste", 3000),
    }
    for no, (x, y, reg, pop) in coords.items():
        grafo.add_node(no, regiao=reg, pop=pop, pos=(x, y))
    arestas = [
        ("P", "N1"), ("N1", "N2"),
        ("P", "S1"), ("S1", "S2"),
        ("P", "L1"), ("L1", "L2"),
        ("N1", "L1"), ("L1", "S1"), ("N2", "L2"),
    ]
    for u, v in arestas:
        pos_u, pos_v = grafo.nodes[u]["pos"], grafo.nodes[v]["pos"]
        grafo.add_edge(
            u, v, weight=math.hypot(pos_u[0] - pos_v[0], pos_u[1] - pos_v[1])
        )
    return montar_cidade(grafo)


def _simular_episodio_nivel3(
    cidade,
    params,
    prefeito,
    *,
    seed: int = 10,
    n_turnos: int = 12,
    beta0_por_turno=None,
    vincular_secretarios: bool = True,
    fome_inicial: np.ndarray | None = None,
    I_inicial: np.ndarray | None = None,
    inicializar_notificados: bool = False,
):
    rng = criar_rng(seed)
    estado = estado_inicial(cidade, params, rng)
    if fome_inicial is not None:
        estado.fome = fome_inicial.copy()
    if I_inicial is not None:
        estado.I = I_inicial.copy()
        estado.S = np.maximum(0.0, cidade.pop - estado.I)
    if inicializar_notificados:
        estado.notificados = estado.I * calcular_p_notif(estado, cidade)

    sec_alim = SecretarioAlimentacao(cidade, params)
    sec_saude = SecretarioSaude(cidade, params)
    if isinstance(prefeito, PrefeitoNivel3) and vincular_secretarios:
        prefeito.vincular_secretarios(sec_alim, sec_saude)

    doses_ant = None
    decisoes = []
    fomes = []
    infectados = []
    derrota = False
    vitoria = False

    for t in range(n_turnos):
        if beta0_por_turno is not None:
            estado.params = replace(estado.params, beta0=float(beta0_por_turno(t)))

        sec_alim.observar(
            ObservacaoAlimentacao(
                turno=estado.turno,
                fome=estado.fome.copy(),
                seguranca=estado.seguranca.copy(),
                deposito=estado.deposito.copy(),
            )
        )
        sec_saude.observar(observacao_saude(estado, cidade, doses_anteriores=doses_ant))
        prop_alim = sec_alim.propor()
        prop_saude = sec_saude.propor()

        ctx = criar_contexto_turno(
            estado,
            cidade,
            prop_alim,
            prop_saude,
            doses_aplicadas_anterior=doses_ant,
            incluir_estado_real=False,
        )
        decisao = prefeito.decidir(ctx)
        decisoes.append(decisao)

        if decisao.obra is not None:
            construir(
                estado,
                cidade,
                decisao.obra.tipo,
                decisao.obra.regiao,
            )

        res_alim = sec_alim.executar(decisao.alocacao_alimentacao)
        res_saude = sec_saude.executar(decisao.alocacao_saude)

        novos, doses_ef = passo_saude(estado, cidade, res_saude.doses)
        notificar(estado, cidade, novos)
        doses_ant = doses_ef

        aplicar_entregas(estado, cidade, res_alim.cestas)
        passo_fome(estado, cidade)

        p_atual = estado.params
        economia = passo_economia(
            estado,
            cidade,
            gasto_alimentacao=res_alim.gasto_total,
            gasto_saude=res_saude.gasto_total,
        )
        estado.turno += 1

        f_media = economia.fome_media
        i_total = economia.infectados_reais
        fomes.append(f_media)
        infectados.append(i_total)
        if (
            f_media > p_atual.fome_max + 1e-9
            or i_total > p_atual.infectados_max + 1e-9
            or estado.saldo < -1e-9
        ):
            derrota = True
            break
        if i_total <= 1e-9:
            vitoria = True
            break

    return {
        "estado": estado,
        "decisoes": decisoes,
        "fomes": fomes,
        "infectados": infectados,
        "derrota": derrota,
        "vitoria": vitoria,
    }


def test_nivel3_validacoes_e_observabilidade_parcial_estrita():
    cidade = cidade_teste_real()
    params = params_reais(beta0=0.49, acoplamento_fome=2.7, contagio_vizinhos=0.33)

    with pytest.raises(ValueError):
        PrefeitoNivel3(cidade, None)
    with pytest.raises(ValueError):
        PrefeitoNivel3(cidade, params, turnos_aquecimento=-1)

    n3_publico = PrefeitoNivel3(cidade, params, horizonte=3)
    n3_com_real_ignorado = PrefeitoNivel3(cidade, params, horizonte=3)

    for campo_oculto in ("beta0", "acoplamento_fome", "contagio_vizinhos"):
        assert not hasattr(n3_publico.params_publicos, campo_oculto)

    rng = criar_rng(31)
    estado = estado_inicial(cidade, params, rng)
    estado.I = np.array([200.0, 120.0, 80.0])
    estado.S = cidade.pop - estado.I
    estado.notificados = estado.I * calcular_p_notif(estado, cidade)

    sec_alim = SecretarioAlimentacao(cidade, params)
    sec_saude = SecretarioSaude(cidade, params)
    doses_ant = None

    for _ in range(5):
        sec_alim.observar(
            ObservacaoAlimentacao(
                turno=estado.turno,
                fome=estado.fome.copy(),
                seguranca=estado.seguranca.copy(),
                deposito=estado.deposito.copy(),
            )
        )
        sec_saude.observar(observacao_saude(estado, cidade, doses_anteriores=doses_ant))
        prop_a = sec_alim.propor()
        prop_s = sec_saude.propor()

        ctx_pub = criar_contexto_turno(
            estado, cidade, prop_a, prop_s, doses_aplicadas_anterior=doses_ant, incluir_estado_real=False
        )
        ctx_real = criar_contexto_turno(
            estado, cidade, prop_a, prop_s, doses_aplicadas_anterior=doses_ant, incluir_estado_real=True
        )

        dec_pub = n3_publico.decidir(ctx_pub)
        dec_ign = n3_com_real_ignorado.decidir(ctx_real)

        assert dec_pub.obra == dec_ign.obra
        assert dec_pub.alocacao_alimentacao.verba_total == pytest.approx(
            dec_ign.alocacao_alimentacao.verba_total
        )
        assert np.allclose(
            dec_pub.alocacao_saude.verba_saude, dec_ign.alocacao_saude.verba_saude
        )
        assert dec_pub.diagnostico["fase"] == dec_ign.diagnostico["fase"]
        assert dec_pub.diagnostico["parametros_estimados"] == dec_ign.diagnostico["parametros_estimados"]

        res_a = sec_alim.executar(dec_pub.alocacao_alimentacao)
        res_s = sec_saude.executar(dec_pub.alocacao_saude)
        novos, doses_ef = passo_saude(estado, cidade, res_s.doses)
        notificar(estado, cidade, novos)
        doses_ant = doses_ef
        aplicar_entregas(estado, cidade, res_a.cestas)
        passo_fome(estado, cidade)
        estado.turno += 1


def test_nivel3_reativo_nos_3_primeiros_turnos_e_planejamento_no_turno_4():
    cidade = cidade_teste_real()
    params = params_reais(saldo_inicial=45000.0, arrecadacao_base=25000.0)

    n3 = PrefeitoNivel3(cidade, params, horizonte=4, turnos_aquecimento=3)
    reativo = PrefeitoReativo(cidade, params)

    res_n3 = _simular_episodio_nivel3(
        cidade,
        params,
        n3,
        seed=8,
        n_turnos=6,
        inicializar_notificados=True,
    )
    res_reativo = _simular_episodio_nivel3(
        cidade,
        params,
        reativo,
        seed=8,
        n_turnos=3,
        inicializar_notificados=True,
    )

    assert not res_n3["derrota"]
    assert len(res_n3["decisoes"]) == 6

    # Turnos 0, 1, 2 (os 3 primeiros turnos): fase reativa e idêntica ao PrefeitoReativo
    for k in range(3):
        dec_n3 = res_n3["decisoes"][k]
        dec_r = res_reativo["decisoes"][k]
        assert dec_n3.diagnostico["fase"] == "aquecimento"
        assert dec_n3.obra is None
        assert dec_n3.alocacao_alimentacao.verba_total == pytest.approx(
            dec_r.alocacao_alimentacao.verba_total
        )
        assert np.allclose(
            dec_n3.alocacao_saude.verba_saude, dec_r.alocacao_saude.verba_saude
        )

    # A partir do 4º turno (índice 3+): ativa planejador e registra histórico de erro
    for k in range(3, 6):
        dec_n3 = res_n3["decisoes"][k]
        assert dec_n3.diagnostico["fase"] == "planejamento"
        assert "horizonte_usado" in dec_n3.diagnostico
        assert dec_n3.diagnostico["erro_previsao_mae"] is not None

    assert len(n3.historico_erros) == 6
    assert all(isinstance(r, RegistroErroNivel3) for r in n3.historico_erros)
    assert n3.historico_erros[0].amostra_atualizada is False
    assert all(r.amostra_atualizada for r in n3.historico_erros[1:])


def test_nivel3_adapta_erro_apos_mudanca_abrupta_de_beta0_em_episodio_completo():
    cidade = _cidade_multi_regiao()
    params = params_reais(
        beta0=0.18,
        acoplamento_fome=1.0,
        contagio_vizinhos=0.12,
        saldo_inicial=12000.0,
        arrecadacao_base=3500.0,
        infectados_max=25000.0,
        turnos_max=30,
        preco_med=18.0,
        custo_km=2.0,
    )
    fome_ini = np.array([0.25, 0.45, 0.15, 0.35, 0.50, 0.20])
    I_ini = np.array([180.0, 120.0, 150.0, 100.0, 140.0, 110.0])

    n3 = PrefeitoNivel3(
        cidade,
        params,
        horizonte=3,
        fator_esquecimento=0.82,
        beta0_inicial=0.25,
    )

    def beta_dinamico(t: int) -> float:
        return 0.18 if t < 12 else 0.44

    res = _simular_episodio_nivel3(
        cidade,
        params,
        n3,
        seed=42,
        n_turnos=24,
        beta0_por_turno=beta_dinamico,
        fome_inicial=fome_ini,
        I_inicial=I_ini,
        inicializar_notificados=True,
    )

    assert not res["derrota"]
    assert res["infectados"][12] > 100.0
    hist = n3.historico_erros
    assert len(hist) == 24

    # Antes da troca (turnos 8..11): beta0 estimado próximo de 0.18
    beta_antes = float(np.mean([h.beta0_est for h in hist[8:12]]))
    assert beta_antes == pytest.approx(0.18, abs=0.05)

    # Logo após a troca (turno 13): erro relativo dispara e depois cai conforme adapta para ~0.44
    erro_na_troca = hist[13].erro_relativo_global
    erro_pos_adapt = float(
        np.mean([h.erro_relativo_global for h in hist[19:24] if h.erro_relativo_global is not None])
    )
    beta_depois = float(np.mean([h.beta0_est for h in hist[20:24]]))

    assert erro_na_troca is not None
    assert erro_na_troca > 0.25
    assert erro_pos_adapt < erro_na_troca * 0.45
    assert beta_depois == pytest.approx(0.44, abs=0.08)

    relatorio = calcular_erros_parametros(
        hist,
        lambda t: (beta_dinamico(t), params.acoplamento_fome, params.contagio_vizinhos),
    )
    assert len(relatorio) == 24
    assert relatorio[-1]["erro_abs_beta0"] < 0.10


def test_nivel3_autonomo_supera_reativo_e_suporta_clone_e_reset():
    cidade = cidade_teste_real()
    params = params_reais(
        saldo_inicial=32000.0,
        arrecadacao_base=16000.0,
        beta0=0.35,
        acoplamento_fome=2.2,
    )
    fome_ini = np.array([0.45, 0.40, 0.20])
    I_ini = np.array([350.0, 220.0, 100.0])

    n3_autonomo = PrefeitoNivel3(cidade, params, horizonte=4)
    res_n3 = _simular_episodio_nivel3(
        cidade,
        params,
        n3_autonomo,
        seed=19,
        n_turnos=8,
        vincular_secretarios=False,
        fome_inicial=fome_ini,
        I_inicial=I_ini,
        inicializar_notificados=True,
    )
    res_reativo = _simular_episodio_nivel3(
        cidade,
        params,
        PrefeitoReativo(cidade, params),
        seed=19,
        n_turnos=8,
        fome_inicial=fome_ini,
        I_inicial=I_ini,
        inicializar_notificados=True,
    )

    assert not res_n3["derrota"]
    assert res_n3["infectados"][-1] <= res_reativo["infectados"][-1] + 1e-6

    clone = n3_autonomo.clonar()
    assert len(clone.historico_erros) == len(n3_autonomo.historico_erros)
    assert clone.regressor.parametros_estimados == n3_autonomo.regressor.parametros_estimados
    assert clone.ultimo_planejamento is None

    n3_autonomo.resetar()
    assert n3_autonomo.historico_erros == ()
    assert n3_autonomo.ultima_decisao is None
    assert len(clone.historico_erros) == 8


def test_nivel3_estima_acoplamento_fome_com_ordem_saude_antes_da_fome():
    cidade = _cidade_multi_regiao()
    params = params_reais(
        beta0=0.20,
        acoplamento_fome=1.8,
        contagio_vizinhos=0.12,
        saldo_inicial=25000.0,
        arrecadacao_base=6000.0,
        infectados_max=25000.0,
        turnos_max=30,
        preco_med=10.0,
        custo_km=2.0,
    )
    # Fome variada entre bairros para identificabilidade de c com entregas ocorrendo nos turnos
    fome_ini = np.array([0.55, 0.15, 0.50, 0.10, 0.45, 0.20])
    I_ini = np.array([180.0, 150.0, 160.0, 130.0, 140.0, 120.0])

    n3 = PrefeitoNivel3(
        cidade,
        params,
        horizonte=3,
        fator_esquecimento=0.88,
        beta0_inicial=0.35,
        acoplamento_fome_inicial=0.3,
    )
    res = _simular_episodio_nivel3(
        cidade,
        params,
        n3,
        seed=42,
        n_turnos=16,
        vincular_secretarios=False,
        fome_inicial=fome_ini,
        I_inicial=I_ini,
        inicializar_notificados=True,
    )

    assert not res["derrota"]
    ultimo = n3.historico_erros[-1]
    assert ultimo.beta0_est == pytest.approx(params.beta0, abs=0.05)
    assert ultimo.acoplamento_fome_est == pytest.approx(params.acoplamento_fome, abs=0.35)
