import pytest

from src.agents.prefeito_base import ContextoTurnoPrefeito, EscolhaObra
from src.agents.prefeito_guloso import PrefeitoGuloso
from src.agents.propostas import (
    PropostaAlimentacao,
    PropostaSaude,
    PropostaSaudeRegiao,
)
from src.environment.cidade import grafo_de_json, montar_cidade
from src.environment.params import carregar_params


def _criar_cidade_real():
    return montar_cidade(grafo_de_json("data/cidade_teste.json"))


def _criar_contexto_guloso(
    *,
    saldo: float = 50000.0,
    turno: int = 10,
    turnos_max: int = 52,
    custo_minimo_alim: float = 6000.0,
    custo_ciclo: dict[str, float] | None = None,
    custo_ciclo_dep: dict[str, float] | None = None,
    saude_regioes: dict[str, tuple[float, float, float, float]] | None = None,
    regioes_com_deposito: frozenset[str] = frozenset(),
    regioes_com_posto: frozenset[str] = frozenset(),
) -> ContextoTurnoPrefeito:
    if custo_ciclo is None:
        custo_ciclo = {"norte": 15000.0, "sul": 21000.0}
    if custo_ciclo_dep is None:
        custo_ciclo_dep = {"norte": 9000.0, "sul": 6000.0}
    if saude_regioes is None:
        # (med, transp, dist_rota, dist_rota_posto)
        saude_regioes = {
            "norte": (5000.0, 600.0, 120.0, 40.0),
            "sul": (15000.0, 2500.0, 500.0, 80.0),
        }

    prop_alim = PropostaAlimentacao(
        turno=turno,
        custo_cestas=custo_minimo_alim * 0.7,
        custo_transporte=custo_minimo_alim * 0.3,
        dist_rota=300.0,
        custo_ciclo=custo_ciclo,
        custo_ciclo_dep=custo_ciclo_dep,
    )
    por_regiao = {
        reg: PropostaSaudeRegiao(
            regiao=reg,
            infectados_est_reg=med / 2.0,
            med_previsto=med,
            transp_previsto=transp,
            dist_rota=dist_rota,
            dist_rota_posto=dist_posto,
        )
        for reg, (med, transp, dist_rota, dist_posto) in saude_regioes.items()
    }
    prop_saude = PropostaSaude(turno=turno, por_regiao=por_regiao)
    return ContextoTurnoPrefeito(
        turno=turno,
        turnos_max=turnos_max,
        saldo=saldo,
        proposta_alimentacao=prop_alim,
        proposta_saude=prop_saude,
        regioes_com_deposito=regioes_com_deposito,
        regioes_com_posto=regioes_com_posto,
    )


def test_guloso_escolhe_obra_de_menor_payback_e_aloca_restante():
    params = carregar_params()
    cidade = _criar_cidade_real()
    prefeito = PrefeitoGuloso(cidade, params)
    ctx = _criar_contexto_guloso(saldo=50000.0, turno=10, turnos_max=52)

    decisao = prefeito.decidir(ctx)

    # Depósito sul: (21000/3 - 6000/6) - 660 = 5340/turno -> payback = 24000/5340 ~= 4.49
    # Depósito norte: (15000/3 - 9000/6) - 660 = 2840/turno -> payback ~= 8.45
    # Posto sul: (500 - 80)*5 - 660 = 1440/turno -> payback ~= 16.67
    # Posto norte: (120 - 40)*5 - 660 = -260 <= 0 (rejeitado)
    assert prefeito.nome == "guloso"
    assert decisao.obra == EscolhaObra(tipo="deposito", regiao="sul", custo_estimado=24000.0)
    assert decisao.diagnostico["payback_escolhido"] == pytest.approx(24000.0 / 5340.0)
    assert decisao.alocacao_alimentacao.verba_total == pytest.approx(6000.0)
    # Folga restante = 50000 - 6000 - 24000 = 20000 (dividida em [5600, 17500], total 23100)
    assert decisao.alocacao_saude.verba_total == pytest.approx(20000.0)
    assert decisao.gasto_planejado_total == pytest.approx(50000.0)


def test_guloso_prefere_posto_em_regiao_distante_e_ignora_regiao_proxima():
    params = carregar_params()
    cidade = _criar_cidade_real()
    prefeito = PrefeitoGuloso(cidade, params)

    ctx = _criar_contexto_guloso(
        saldo=50000.0,
        turno=5,
        custo_ciclo={"norte": 3000.0, "sul": 3000.0},
        custo_ciclo_dep={"norte": 3000.0, "sul": 3000.0},
        saude_regioes={
            "norte": (2000.0, 400.0, 80.0, 20.0),    # (80-20)*5 - 660 = -360 <= 0
            "sul": (8000.0, 3000.0, 600.0, 100.0),   # (600-100)*5 - 660 = 1840 > 0 -> payback ~13.04
        },
        regioes_com_deposito=frozenset({"norte", "sul"}),
    )

    decisao = prefeito.decidir(ctx)
    assert decisao.obra == EscolhaObra(tipo="posto", regiao="sul", custo_estimado=24000.0)
    assert decisao.diagnostico["economia_liquida_escolhida"] == pytest.approx(1840.0)


def test_guloso_recusa_obra_quando_horizonte_e_curto_ou_excede_payback_max():
    params = carregar_params()
    cidade = _criar_cidade_real()

    # Turno 49 de 52: restam 3 turnos, menor payback é ~4.49 -> não compensa construir
    prefeito = PrefeitoGuloso(cidade, params)
    decisao_fim = prefeito.decidir(
        _criar_contexto_guloso(saldo=50000.0, turno=49, turnos_max=52)
    )
    assert decisao_fim.obra is None
    assert decisao_fim.alocacao_saude.verba_total == pytest.approx(23100.0)
    assert decisao_fim.diagnostico["caixa_preservado"] == pytest.approx(20900.0)

    # Payback max restritivo também barra obras longas
    prefeito_conservador = PrefeitoGuloso(cidade, params, payback_max=4.0)
    decisao_lim = prefeito_conservador.decidir(
        _criar_contexto_guloso(saldo=50000.0, turno=10, turnos_max=52)
    )
    assert decisao_lim.obra is None
    motivos = {av["regiao"] + ":" + av["tipo"]: av["motivo_rejeicao"] for av in decisao_lim.diagnostico["avaliacoes"]}
    assert motivos["sul:deposito"] == "payback_excede_limite"


def test_guloso_recusa_obra_sem_saldo_livre_e_respeita_folga_minima_saude():
    params = carregar_params()
    cidade = _criar_cidade_real()
    prefeito = PrefeitoGuloso(cidade, params)

    # Saldo 28000 - 6000 (alim) = 22000 < 24000 (obra) -> não constrói
    decisao_sem_caixa = prefeito.decidir(_criar_contexto_guloso(saldo=28000.0, turno=10))
    assert decisao_sem_caixa.obra is None
    assert decisao_sem_caixa.alocacao_alimentacao.verba_total == pytest.approx(6000.0)
    assert decisao_sem_caixa.alocacao_saude.verba_total == pytest.approx(22000.0)

    # Com folga_minima_saude=10000 e saldo=35000: 35000 - 6000 - 10000 = 19000 < 24000
    prefeito_reserva = PrefeitoGuloso(cidade, params, folga_minima_saude=10000.0)
    decisao_res = prefeito_reserva.decidir(_criar_contexto_guloso(saldo=35000.0, turno=10))
    assert decisao_res.obra is None
    assert decisao_res.alocacao_saude.verba_total == pytest.approx(23100.0)


def test_guloso_nao_constroi_quando_economia_nao_paga_manutencao_ou_ja_existe():
    params = carregar_params()
    cidade = _criar_cidade_real()
    prefeito = PrefeitoGuloso(cidade, params)

    # Sem casos notificados (dist_rota == 0) e ciclos já iguais -> economia líquida negativa
    ctx_parado = _criar_contexto_guloso(
        saldo=50000.0,
        turno=1,
        custo_ciclo={"norte": 1000.0, "sul": 1000.0},
        custo_ciclo_dep={"norte": 1000.0, "sul": 1000.0},
        saude_regioes={"norte": (0.0, 0.0, 0.0, 0.0), "sul": (0.0, 0.0, 0.0, 0.0)},
    )
    assert prefeito.decidir(ctx_parado).obra is None

    # Se depósito sul já existe, escolhe a próxima melhor (depósito norte)
    ctx_com_dep_sul = _criar_contexto_guloso(
        saldo=50000.0,
        turno=10,
        regioes_com_deposito=frozenset({"sul"}),
    )
    dec = prefeito.decidir(ctx_com_dep_sul)
    assert dec.obra == EscolhaObra(tipo="deposito", regiao="norte", custo_estimado=24000.0)


def test_guloso_validacoes_observabilidade_reset_e_clone():
    params = carregar_params()
    cidade = _criar_cidade_real()

    with pytest.raises(ValueError):
        PrefeitoGuloso(cidade, None)
    with pytest.raises(ValueError):
        PrefeitoGuloso(cidade, params, payback_max=0.0)
    with pytest.raises(ValueError):
        PrefeitoGuloso(cidade, params, folga_minima_saude=-1.0)

    prefeito = PrefeitoGuloso(cidade, params)
    for campo_oculto in ("beta0", "acoplamento_fome", "contagio_vizinhos"):
        assert not hasattr(prefeito.params_publicos, campo_oculto)

    dec = prefeito.decidir(_criar_contexto_guloso(saldo=50000.0, turno=10))
    clone = prefeito.clonar()
    assert clone.ultima_decisao == dec
    clone.resetar()
    assert clone.ultima_decisao is None
    assert prefeito.ultima_decisao == dec
