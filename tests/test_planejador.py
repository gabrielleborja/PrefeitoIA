from types import SimpleNamespace

import numpy as np
import pytest

from src.agents import (
    ObservacaoAlimentacao,
    ObservacaoSaude,
    SecretarioAlimentacao,
    SecretarioSaude,
)
from src.agents.planejador import (
    PlanejadorAlocacao,
    ResultadoPassoSimulacao,
    simular_passo_turno_padrao,
)
from src.agents.prefeito_base import EscolhaObra, criar_contexto_turno
from src.agents.prefeito_reativo import PrefeitoReativo
from src.environment.cidade import grafo_de_json, montar_cidade
from src.environment.instalacoes import regioes_com_deposito, regioes_com_posto
from src.environment.params import carregar_params
from src.environment.state import CityState, estado_inicial
from src.utils import criar_rng


def _params_compativeis(**overrides):
    base = {
        campo: getattr(carregar_params(), campo)
        for campo in carregar_params().__dataclass_fields__
    }
    base["cestas_por_hab"] = 0.0
    base["eficacia_cesta"] = float(base["pessoas_por_cesta"])
    base["escala_dist"] = 1.0 / float(base["decaimento_notif"])
    base.update(overrides)
    return SimpleNamespace(**base)


def _preparar_cenario_real(
    *,
    seed: int = 12,
    saldo: float = 50000.0,
    fome_inicial: list[float] | None = None,
    I_inicial: list[float] | None = None,
    **param_overrides,
):
    params = _params_compativeis(**param_overrides)
    cidade = montar_cidade(grafo_de_json("data/cidade_teste.json"))
    state = estado_inicial(cidade, params, criar_rng(seed))
    state.saldo = float(saldo)
    state.turno = 1

    if fome_inicial is not None:
        state.fome = np.array(fome_inicial, dtype=float)
    if I_inicial is not None:
        state.I = np.array(I_inicial, dtype=float)
        state.S = np.maximum(0.0, cidade.pop - state.I)

    state.notificados = state.I * 0.5

    sec_alim = SecretarioAlimentacao(cidade, params)
    sec_saude = SecretarioSaude(cidade, params)

    obs_alim = ObservacaoAlimentacao(
        turno=state.turno,
        fome={b: float(state.fome[i]) for i, b in enumerate(cidade.ids)},
        seguranca={b: int(state.seguranca[i]) for i, b in enumerate(cidade.ids)},
        regioes_com_deposito=regioes_com_deposito(state, cidade),
    )
    obs_saude = ObservacaoSaude(
        turno=state.turno,
        notificados={b: float(state.notificados[i]) for i, b in enumerate(cidade.ids)},
        regioes_com_posto=regioes_com_posto(state, cidade),
    )

    sec_alim.observar(obs_alim)
    sec_saude.observar(obs_saude)
    prop_alim = sec_alim.propor()
    prop_saude = sec_saude.propor()
    ctx = criar_contexto_turno(state, cidade, prop_alim, prop_saude)
    return cidade, state, sec_alim, sec_saude, ctx


def test_planejador_isola_estado_e_secretarios_originais():
    cidade, state, sec_alim, sec_saude, ctx = _preparar_cenario_real(
        saldo=35000.0,
        fome_inicial=[0.45, 0.35, 0.30],
        I_inicial=[400.0, 200.0, 100.0],
    )

    S_antes = state.S.copy()
    I_antes = state.I.copy()
    fome_antes = state.fome.copy()
    seg_antes = state.seguranca.copy()
    dep_antes = state.deposito.copy()
    saldo_antes = state.saldo
    turno_antes = state.turno
    inf_est_antes = dict(sec_saude.infectados_est)

    planejador = PlanejadorAlocacao(cidade)
    resultado = planejador.planejar_alocacao(
        state,
        ctx,
        obra=EscolhaObra(tipo="deposito", regiao="norte", custo_estimado=24000.0),
        sec_alimentacao=sec_alim,
        sec_saude=sec_saude,
    )

    assert len(resultado.avaliacoes) >= 1
    assert np.array_equal(state.S, S_antes)
    assert np.array_equal(state.I, I_antes)
    assert np.array_equal(state.fome, fome_antes)
    assert np.array_equal(state.seguranca, seg_antes)
    assert np.array_equal(state.deposito, dep_antes)
    assert state.saldo == pytest.approx(saldo_antes)
    assert state.turno == turno_antes
    assert sec_alim.ultimo_resultado is None
    assert sec_saude.ultimo_resultado is None
    assert sec_saude.infectados_est == inf_est_antes


def test_perfis_candidatos_sao_factíveis_e_deduplicados():
    cidade, state, _, _, ctx = _preparar_cenario_real(
        saldo=40000.0,
        fome_inicial=[0.50, 0.40, 0.25],
        I_inicial=[300.0, 100.0, 500.0],
    )
    planejador = PlanejadorAlocacao(cidade)
    perfis = planejador.gerar_perfis_candidatos(ctx)

    assert len(perfis) >= 4
    chaves = set()
    for p in perfis:
        gasto = p.alocacao_alimentacao.verba_total + p.alocacao_saude.verba_total
        assert gasto <= ctx.saldo + 1e-9
        chave = (
            round(p.alocacao_alimentacao.verba_total, 6),
            tuple(sorted(p.alocacao_alimentacao.reserva_regional.items())),
            tuple(sorted(p.alocacao_saude.verba_saude.items())),
        )
        assert chave not in chaves
        chaves.add(chave)


def test_planejador_respeita_restricao_rigida_de_fome_e_usa_fallback_quando_impossivel():
    cidade, state, sec_alim, sec_saude, ctx = _preparar_cenario_real(
        saldo=25000.0,
        fome_inicial=[0.55, 0.55, 0.55],
        I_inicial=[500.0, 200.0, 600.0],
        fome_max=0.40,
    )

    # Caso 1: existe caixa para manter fome <= fome_max
    planejador = PlanejadorAlocacao(cidade)
    res_viavel = planejador.planejar_alocacao(
        state, ctx, sec_alimentacao=sec_alim, sec_saude=sec_saude
    )
    assert not res_viavel.usou_fallback_fome
    assert res_viavel.melhor.respeita_fome
    assert res_viavel.melhor.resultado.fome_media <= 0.40 + 1e-9

    # Caso 2: caixa quase zerado torna impossível cumprir fome_max -> ativa fallback pela menor fome
    _, state_crit, sec_alim_c, sec_saude_c, ctx_crit = _preparar_cenario_real(
        saldo=200.0,
        fome_inicial=[0.70, 0.70, 0.70],
        I_inicial=[200.0, 100.0, 200.0],
        fome_max=0.20,
    )
    res_fallback = planejador.planejar_alocacao(
        state_crit, ctx_crit, sec_alimentacao=sec_alim_c, sec_saude=sec_saude_c
    )
    assert res_fallback.usou_fallback_fome
    menor_fome_possivel = min(av.resultado.fome_media for av in res_fallback.avaliacoes)
    assert res_fallback.melhor.resultado.fome_media == pytest.approx(menor_fome_possivel)


def test_planejador_supera_reativo_em_cenario_com_acoplamento_fome_e_t_min():
    # Cenário com fome alta acoplada a contágio forte e orçamento apertado na saúde
    cidade, state, sec_alim, sec_saude, ctx = _preparar_cenario_real(
        saldo=12000.0,
        fome_inicial=[0.55, 0.55, 0.15],
        I_inicial=[1200.0, 600.0, 150.0],
        beta0=0.35,
        acoplamento_fome=2.5,
        custo_km=8.0,
    )

    dec_reativo = PrefeitoReativo(cidade).decidir(ctx)
    res_reativo = simular_passo_turno_padrao(
        state,
        cidade,
        dec_reativo.alocacao_alimentacao,
        dec_reativo.alocacao_saude,
        sec_alimentacao=sec_alim,
        sec_saude=sec_saude,
    )

    planejador = PlanejadorAlocacao(cidade)
    res_plan = planejador.planejar_alocacao(
        state, ctx, sec_alimentacao=sec_alim, sec_saude=sec_saude
    )

    _, _, custo_reativo = planejador.calcular_custo_objetivo(res_reativo, state)
    assert res_plan.melhor.custo_objetivo <= custo_reativo + 1e-9
    # Planejador deve investir além do mínimo ou concentrar saúde para reduzir mais o dano
    assert (
        res_plan.melhor.resultado.infectados_totais
        <= res_reativo.infectados_totais + 1e-6
    )


def test_planejador_aceita_simulador_injetavel_e_filtra_por_fome():
    cidade, state, _, _, ctx = _preparar_cenario_real(
        saldo=15000.0,
        fome_inicial=[0.40, 0.30, 0.30],
        I_inicial=[100.0, 50.0, 50.0],
        fome_max=0.40,
    )
    chamadas = []

    def simulador_stub(
        st: CityState,
        cid,
        aloc_alim,
        aloc_saude,
        *,
        obra=None,
        sec_alimentacao=None,
        sec_saude=None,
    ) -> ResultadoPassoSimulacao:
        chamadas.append(aloc_alim.verba_total)
        # Simula que só verba > minimo mantém fome abaixo de fome_max
        f_media = 0.50 if aloc_alim.verba_total <= ctx.proposta_alimentacao.custo_minimo + 1.0 else 0.20
        inf_tot = 100.0 if f_media == 0.50 else 150.0
        st_clone = st.clone()
        st_clone.turno += 1
        return ResultadoPassoSimulacao(
            state=st_clone,
            fome_media=f_media,
            infectados_totais=inf_tot,
            caos=0.2,
            saldo_final=5000.0,
            derrota=(f_media > 0.40),
            vitoria=False,
        )

    planejador = PlanejadorAlocacao(cidade, simulador_passo=simulador_stub)
    resultado = planejador.planejar_alocacao(state, ctx)

    assert len(chamadas) == len(resultado.avaliacoes)
    # Mesmo com inf_tot menor (100 vs 150), perfil que estoura fome_max deve ser descartado
    assert resultado.melhor.respeita_fome
    assert resultado.melhor.resultado.fome_media == pytest.approx(0.20)
    assert not resultado.usou_fallback_fome
