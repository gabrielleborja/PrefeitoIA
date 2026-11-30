import pytest

from src.agents.prefeito_base import (
    ContextoTurnoPrefeito,
    DecisaoPrefeito,
    EscolhaObra,
    PrefeitoBase,
    criar_contexto_turno,
)
from src.agents.prefeito_reativo import PrefeitoReativo
from src.agents.propostas import (
    AlocacaoAlimentacao,
    AlocacaoSaude,
    PropostaAlimentacao,
    PropostaSaude,
    PropostaSaudeRegiao,
)
from src.environment.cidade import grafo_de_json, montar_cidade
from src.environment.instalacoes import construir_instalacao
from src.environment.params import carregar_params
from src.environment.state import estado_inicial
from src.utils import criar_rng


def _criar_cidade_real():
    return montar_cidade(grafo_de_json("data/cidade_teste.json"))


def _criar_propostas(
    *,
    custo_cestas: float = 4000.0,
    custo_transporte_alim: float = 2000.0,
    pedidos_saude: dict[str, tuple[float, float]] | None = None,
    turno: int = 1,
) -> tuple[PropostaAlimentacao, PropostaSaude]:
    if pedidos_saude is None:
        pedidos_saude = {
            "norte": (7000.0, 3000.0),  # P_norte = 10000
            "sul": (21000.0, 9000.0),   # P_sul = 30000
        }

    prop_alim = PropostaAlimentacao(
        turno=turno,
        custo_cestas=custo_cestas,
        custo_transporte=custo_transporte_alim,
        dist_rota=400.0,
    )
    por_regiao = {
        regiao: PropostaSaudeRegiao(
            regiao=regiao,
            infectados_est_reg=med / 2.0,
            med_previsto=med,
            transp_previsto=transp,
            dist_rota=transp / 5.0,
        )
        for regiao, (med, transp) in pedidos_saude.items()
    }
    prop_saude = PropostaSaude(turno=turno, por_regiao=por_regiao)
    return prop_alim, prop_saude


def _criar_contexto_simples(
    *,
    saldo: float,
    custo_cestas: float = 4000.0,
    custo_transporte_alim: float = 2000.0,
    pedidos_saude: dict[str, tuple[float, float]] | None = None,
    turno: int = 1,
    turnos_max: int = 52,
) -> ContextoTurnoPrefeito:
    prop_alim, prop_saude = _criar_propostas(
        custo_cestas=custo_cestas,
        custo_transporte_alim=custo_transporte_alim,
        pedidos_saude=pedidos_saude,
        turno=turno,
    )
    return ContextoTurnoPrefeito(
        turno=turno,
        turnos_max=turnos_max,
        saldo=saldo,
        proposta_alimentacao=prop_alim,
        proposta_saude=prop_saude,
    )


def test_reativo_caixa_com_folga_paga_integralmente_e_preserva_excedente():
    cidade = _criar_cidade_real()
    prefeito = PrefeitoReativo(cidade, carregar_params())
    ctx = _criar_contexto_simples(saldo=50000.0)

    decisao = prefeito.decidir(ctx)

    assert prefeito.nome == "reativo"
    assert isinstance(decisao, DecisaoPrefeito)
    assert decisao.obra is None
    assert decisao.alocacao_alimentacao.verba_total == pytest.approx(6000.0)
    assert decisao.alocacao_alimentacao.reserva_regional == {}
    assert decisao.alocacao_saude.verba_saude["norte"] == pytest.approx(10000.0)
    assert decisao.alocacao_saude.verba_saude["sul"] == pytest.approx(30000.0)
    assert decisao.gasto_planejado_total == pytest.approx(46000.0)
    assert decisao.diagnostico["caixa_preservado"] == pytest.approx(4000.0)


def test_reativo_caixa_intermediario_reparte_saude_proporcionalmente():
    cidade = _criar_cidade_real()
    prefeito = PrefeitoReativo(cidade)
    # 26000 - 6000 (alim) = 20000 para dividir em [10000, 30000] -> fator 0.5
    ctx = _criar_contexto_simples(saldo=26000.0)

    decisao = prefeito.decidir(ctx)

    assert decisao.obra is None
    assert decisao.alocacao_alimentacao.verba_total == pytest.approx(6000.0)
    assert decisao.alocacao_saude.verba_saude["norte"] == pytest.approx(5000.0)
    assert decisao.alocacao_saude.verba_saude["sul"] == pytest.approx(15000.0)
    assert decisao.gasto_planejado_total == pytest.approx(26000.0)
    assert decisao.diagnostico["caixa_preservado"] == pytest.approx(0.0)


def test_reativo_caixa_critico_abaixo_do_minimo_da_fome():
    cidade = _criar_cidade_real()
    prefeito = PrefeitoReativo(cidade)
    ctx = _criar_contexto_simples(saldo=4000.0)

    decisao = prefeito.decidir(ctx)

    assert decisao.obra is None
    assert decisao.alocacao_alimentacao.verba_total == pytest.approx(4000.0)
    assert decisao.alocacao_saude.verba_saude == {"norte": 0.0, "sul": 0.0}
    assert decisao.gasto_planejado_total == pytest.approx(4000.0)


def test_reativo_saldo_zero_e_propostas_zeradas():
    cidade = _criar_cidade_real()
    prefeito = PrefeitoReativo(cidade)

    dec_sem_caixa = prefeito.decidir(_criar_contexto_simples(saldo=0.0))
    assert dec_sem_caixa.obra is None
    assert dec_sem_caixa.alocacao_alimentacao.verba_total == pytest.approx(0.0)
    assert dec_sem_caixa.alocacao_saude.verba_saude == {"norte": 0.0, "sul": 0.0}

    dec_sem_pedido = prefeito.decidir(
        _criar_contexto_simples(
            saldo=15000.0,
            custo_cestas=0.0,
            custo_transporte_alim=0.0,
            pedidos_saude={"norte": (0.0, 0.0), "sul": (0.0, 0.0)},
        )
    )
    assert dec_sem_pedido.gasto_planejado_total == pytest.approx(0.0)
    assert dec_sem_pedido.diagnostico["caixa_preservado"] == pytest.approx(15000.0)


def test_integracao_criar_contexto_turno_e_observabilidade_parcial():
    params = carregar_params()
    cidade = _criar_cidade_real()
    state = estado_inicial(cidade, params, criar_rng(7))
    construir_instalacao(state, cidade, "deposito", "norte")

    prop_alim, prop_saude = _criar_propostas(turno=state.turno)
    ctx_publico = criar_contexto_turno(state, cidade, prop_alim, prop_saude)
    assert ctx_publico.state_real is None
    assert ctx_publico.params_reais is None
    assert ctx_publico.regioes_com_deposito == frozenset({"norte"})
    assert ctx_publico.regioes_com_posto == frozenset()

    prefeito = PrefeitoReativo(cidade, params)
    for campo_oculto in ("beta0", "acoplamento_fome", "contagio_vizinhos"):
        assert not hasattr(prefeito.params_publicos, campo_oculto)
    assert prefeito._param_publico("fome_max") == pytest.approx(params.fome_max)

    decisao = prefeito.decidir(ctx_publico)
    assert decisao.gasto_planejado_total <= ctx_publico.saldo + 1e-9

    ctx_oraculo = criar_contexto_turno(
        state, cidade, prop_alim, prop_saude, incluir_estado_real=True
    )
    assert ctx_oraculo.state_real is state
    assert ctx_oraculo.params_reais is params


def test_prefeito_base_valida_invariante_orcamentaria_obras_reset_e_clone():
    class _PrefeitoFake(PrefeitoBase):
        nome = "guloso"

        def __init__(self, cidade, decisao_forcada: DecisaoPrefeito):
            super().__init__(cidade)
            self._decisao_forcada = decisao_forcada

        def _decidir(self, contexto: ContextoTurnoPrefeito) -> DecisaoPrefeito:
            return self._decisao_forcada

    cidade = _criar_cidade_real()
    ctx = _criar_contexto_simples(saldo=10000.0)

    # Estouro de orçamento deve falhar
    estouro = DecisaoPrefeito(
        obra=EscolhaObra(tipo="deposito", regiao="norte", custo_estimado=6000.0),
        alocacao_alimentacao=AlocacaoAlimentacao(verba_total=3000.0),
        alocacao_saude=AlocacaoSaude(verba_saude={"norte": 2000.0, "sul": 0.0}),
    )
    with pytest.raises(ValueError, match="Invariante orçamentária violada"):
        _PrefeitoFake(cidade, estouro).decidir(ctx)

    # Obra duplicada deve falhar
    ctx_dup = ContextoTurnoPrefeito(
        turno=1,
        turnos_max=52,
        saldo=50000.0,
        proposta_alimentacao=ctx.proposta_alimentacao,
        proposta_saude=ctx.proposta_saude,
        regioes_com_deposito=frozenset({"norte"}),
    )
    obra_dup = DecisaoPrefeito(
        obra=EscolhaObra(tipo="deposito", regiao="norte", custo_estimado=24000.0),
        alocacao_alimentacao=AlocacaoAlimentacao(verba_total=0.0),
        alocacao_saude=AlocacaoSaude(verba_saude={"norte": 0.0, "sul": 0.0}),
    )
    with pytest.raises(ValueError, match="Obra duplicada"):
        _PrefeitoFake(cidade, obra_dup).decidir(ctx_dup)

    # Obra em região inexistente deve falhar
    obra_inv = DecisaoPrefeito(
        obra=EscolhaObra(tipo="posto", regiao="oeste", custo_estimado=1000.0),
        alocacao_alimentacao=AlocacaoAlimentacao(verba_total=0.0),
        alocacao_saude=AlocacaoSaude(verba_saude={"norte": 0.0, "sul": 0.0}),
    )
    with pytest.raises(ValueError, match="região desconhecida"):
        _PrefeitoFake(cidade, obra_inv).decidir(ctx)

    # Resetar e clonar mantêm isolamento
    reativo = PrefeitoReativo(cidade)
    dec1 = reativo.decidir(_criar_contexto_simples(saldo=26000.0))
    clone = reativo.clonar()
    assert clone.ultima_decisao == dec1

    clone.decidir(_criar_contexto_simples(saldo=50000.0))
    assert reativo.ultima_decisao == dec1
    reativo.resetar()
    assert reativo.ultima_decisao is None
    assert clone.ultima_decisao is not None
