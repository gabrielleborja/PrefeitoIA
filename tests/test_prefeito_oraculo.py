import math

import networkx as nx
import numpy as np
import pytest

from src.agents import ObservacaoAlimentacao, SecretarioAlimentacao, SecretarioSaude
from src.agents.prefeito_base import criar_contexto_turno
from src.agents.prefeito_guloso import PrefeitoGuloso
from src.agents.prefeito_oraculo import PrefeitoOraculo
from src.agents.prefeito_reativo import PrefeitoReativo
from src.environment.cidade import carregar_cidade, montar_cidade
from src.environment.economia import passo_economia
from src.environment.fome import aplicar_entregas, passo_fome
from src.environment.instalacoes import construir
from src.environment.notificacao import notificar, observacao_saude
from src.environment.saude import passo_saude
from src.environment.state import estado_inicial
from src.utils import criar_rng
from tests.helpers import RAIZ, cidade_teste_real, params_reais


def _cidade_duas_regioes_distantes():
    grafo = nx.Graph()
    coords = {
        "P": (0.0, 0.0, None, 0),
        "C1": (20.0, 0.0, "centro", 4000),
        "D1": (350.0, 0.0, "distante", 2500),
        "D2": (370.0, 0.0, "distante", 2500),
    }
    for no, (x, y, reg, pop) in coords.items():
        grafo.add_node(no, regiao=reg, pop=pop, pos=(x, y))
    for u, v in [("P", "C1"), ("P", "D1"), ("D1", "D2")]:
        pos_u, pos_v = grafo.nodes[u]["pos"], grafo.nodes[v]["pos"]
        grafo.add_edge(
            u, v, weight=math.hypot(pos_u[0] - pos_v[0], pos_u[1] - pos_v[1])
        )
    return montar_cidade(grafo)


def _simular_episodio(
    cidade,
    params,
    prefeito,
    *,
    seed: int = 42,
    n_turnos: int = 8,
    fome_inicial: np.ndarray | None = None,
    I_inicial: np.ndarray | None = None,
    vincular_secretarios_no_oraculo: bool = True,
):
    rng = criar_rng(seed)
    estado = estado_inicial(cidade, params, rng)
    if fome_inicial is not None:
        estado.fome = fome_inicial.copy()
    if I_inicial is not None:
        estado.I = I_inicial.copy()
        estado.S = np.maximum(0.0, cidade.pop - estado.I)

    sec_alim = SecretarioAlimentacao(cidade, params)
    sec_saude = SecretarioSaude(cidade, params)
    if isinstance(prefeito, PrefeitoOraculo) and vincular_secretarios_no_oraculo:
        prefeito.vincular_secretarios(sec_alim, sec_saude)

    doses_ant = None
    obras_construidas = []
    fomes = []
    infectados = []
    derrota = False
    vitoria = False

    for _ in range(n_turnos):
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
            incluir_estado_real=isinstance(prefeito, PrefeitoOraculo),
        )
        decisao = prefeito.decidir(ctx)

        if decisao.obra is not None:
            construir(
                estado,
                cidade,
                decisao.obra.tipo,
                decisao.obra.regiao,
            )
            obras_construidas.append((estado.turno, decisao.obra.tipo, decisao.obra.regiao))

        res_alim = sec_alim.executar(decisao.alocacao_alimentacao)
        res_saude = sec_saude.executar(decisao.alocacao_saude)

        novos, doses_ef = passo_saude(estado, cidade, res_saude.doses)
        notificar(estado, cidade, novos)
        doses_ant = doses_ef

        aplicar_entregas(estado, cidade, res_alim.cestas)
        passo_fome(estado, cidade)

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
            f_media > params.fome_max + 1e-9
            or i_total > params.infectados_max + 1e-9
            or estado.saldo < -1e-9
        ):
            derrota = True
            break
        if i_total <= 1e-9:
            vitoria = True
            break

    return {
        "estado": estado,
        "obras": obras_construidas,
        "fomes": fomes,
        "infectados": infectados,
        "derrota": derrota,
        "vitoria": vitoria,
    }


def test_oraculo_validacoes_isolamento_clone_e_reset():
    cidade = cidade_teste_real()
    params = params_reais()

    with pytest.raises(ValueError):
        PrefeitoOraculo(cidade, params, horizonte=0)

    oraculo = PrefeitoOraculo(cidade, params, horizonte=4)
    assert oraculo.nome == "oraculo"
    assert oraculo.horizonte == 4

    estado = estado_inicial(cidade, params, criar_rng(7))
    estado.turno = 1
    sec_alim = SecretarioAlimentacao(cidade, params)
    sec_saude = SecretarioSaude(cidade, params)
    sec_alim.observar(
        ObservacaoAlimentacao(
            turno=1,
            fome=estado.fome.copy(),
            seguranca=estado.seguranca.copy(),
            deposito=estado.deposito.copy(),
        )
    )
    sec_saude.observar(observacao_saude(estado, cidade))
    prop_alim = sec_alim.propor()
    prop_saude = sec_saude.propor()

    ctx_sem_real = criar_contexto_turno(
        estado, cidade, prop_alim, prop_saude, incluir_estado_real=False
    )
    with pytest.raises(ValueError, match="estado_real"):
        oraculo.decidir(ctx_sem_real)

    I_antes = estado.I.copy()
    saldo_antes = estado.saldo
    ctx_real = criar_contexto_turno(
        estado, cidade, prop_alim, prop_saude, incluir_estado_real=True
    )
    decisao = oraculo.decidir(ctx_real)

    assert decisao.gasto_planejado_total <= ctx_real.saldo + 1e-9
    assert decisao.diagnostico["estrategia"] == "oraculo"
    assert decisao.diagnostico["horizonte_usado"] == 4
    assert len(decisao.diagnostico["opcoes_obras_avaliadas"]) >= 1
    assert np.array_equal(estado.I, I_antes)
    assert estado.saldo == pytest.approx(saldo_antes)
    assert sec_alim.ultimo_resultado is None
    assert sec_saude.ultimo_resultado is None

    clone = oraculo.clonar()
    assert clone.ultima_decisao is not None
    assert clone.ultimo_planejamento is None
    oraculo.resetar()
    assert oraculo.ultima_decisao is None
    assert oraculo.ultimo_planejamento is None
    assert clone.ultima_decisao is not None


def test_oraculo_joga_episodio_completo_com_e_sem_secretarios_vinculados():
    cidade = cidade_teste_real()
    params = params_reais(saldo_inicial=45000.0, arrecadacao_base=20000.0)

    oraculo_vinculado = PrefeitoOraculo(cidade, params, horizonte=4)
    res_vinc = _simular_episodio(
        cidade,
        params,
        oraculo_vinculado,
        seed=15,
        n_turnos=8,
        vincular_secretarios_no_oraculo=True,
    )

    oraculo_autonomo = PrefeitoOraculo(cidade, params, horizonte=4)
    res_auto = _simular_episodio(
        cidade,
        params,
        oraculo_autonomo,
        seed=15,
        n_turnos=8,
        vincular_secretarios_no_oraculo=False,
    )

    assert not res_vinc["derrota"]
    assert not res_auto["derrota"]
    assert res_vinc["estado"].turno == 8
    assert res_auto["estado"].turno == 8
    assert max(res_vinc["fomes"]) <= params.fome_max + 1e-9
    assert max(res_auto["fomes"]) <= params.fome_max + 1e-9


def test_oraculo_supera_reativo_e_toma_decisao_estrategica_que_guloso_nao_ve():
    cidade = _cidade_duas_regioes_distantes()
    params = params_reais(
        saldo_inicial=15000.0,
        arrecadacao_base=4000.0,
        beta0=0.42,
        acoplamento_fome=1.2,
        custo_km=18.0,
        preco_med=5.0,
        base_obra=6000.0,
        obra_por_hab=0.4,
        base_manut=100.0,
        manut_por_hab=0.01,
        infectados_max=3500.0,
    )
    fome_ini = np.array([0.15, 0.25, 0.25])
    I_ini = np.array([0.0, 220.0, 220.0])

    res_reativo = _simular_episodio(
        cidade,
        params,
        PrefeitoReativo(cidade, params),
        seed=21,
        n_turnos=8,
        fome_inicial=fome_ini,
        I_inicial=I_ini,
    )
    res_guloso = _simular_episodio(
        cidade,
        params,
        PrefeitoGuloso(cidade, params),
        seed=21,
        n_turnos=8,
        fome_inicial=fome_ini,
        I_inicial=I_ini,
    )
    res_oraculo = _simular_episodio(
        cidade,
        params,
        PrefeitoOraculo(cidade, params, horizonte=6),
        seed=21,
        n_turnos=8,
        fome_inicial=fome_ini,
        I_inicial=I_ini,
    )

    assert not res_oraculo["derrota"]
    assert any(tipo == "posto" and reg == "distante" for _, tipo, reg in res_oraculo["obras"])
    assert res_oraculo["infectados"][-1] <= res_reativo["infectados"][-1] + 1e-6
    assert res_oraculo["infectados"][-1] <= res_guloso["infectados"][-1] + 1e-6


def test_oraculo_integra_com_cidade():
    cidade_real = carregar_cidade(RAIZ / "data" / "cidade_real.json")
    params = params_reais()
    res = _simular_episodio(
        cidade_real,
        params,
        PrefeitoOraculo(cidade_real, params, horizonte=3),
        seed=42,
        n_turnos=4,
        vincular_secretarios_no_oraculo=False,
    )
    assert len(res["fomes"]) == 4
    assert res["estado"].turno == 4
    assert not res["derrota"]
