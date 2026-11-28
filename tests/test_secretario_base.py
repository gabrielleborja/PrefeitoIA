from types import SimpleNamespace

import numpy as np
import pytest

from src.agents import (
    AlocacaoAlimentacao,
    AlocacaoSaude,
    ObservacaoSaude,
    PropostaAlimentacao,
    PropostaSaude,
    PropostaSaudeRegiao,
    ResultadoExecucaoAlimentacao,
    ResultadoExecucaoSaude,
    SecretarioBase,
)


def criar_cidade_fake():
    """Dublê compatível com os atributos reais de `src.environment.cidade.Cidade`."""
    return SimpleNamespace(
        ids=["P", "A1", "A2", "V1", "V2"],
        regioes=("azul", "verde"),
        regiao=np.array([-1, 0, 0, 1, 1], dtype=int),
        mediana=np.array([1, 3], dtype=int),  # A1 para azul, V1 para verde
    )


class SecretarioSaudeDummy(
    SecretarioBase[ObservacaoSaude, PropostaSaude, AlocacaoSaude, ResultadoExecucaoSaude]
):
    def __init__(self, cidade, params, algoritmo_busca="astar"):
        super().__init__(cidade, params, algoritmo_busca)
        self.infectados_est: dict[str, float] = {}

    def _atualizar_estado(self, observacao: ObservacaoSaude) -> None:
        doses_anteriores = observacao.doses_aplicadas_anterior or {}
        p_notif_obs = observacao.p_notif or {}
        for bairro, notif in observacao.notificados.items():
            p = p_notif_obs[bairro]
            novos_est = notif / p
            doses_ant = doses_anteriores.get(bairro, 0.0)
            anterior = self.infectados_est.get(bairro, 0.0)
            self.infectados_est[bairro] = max(0.0, anterior + novos_est - doses_ant)

    def _propor(self, observacao: ObservacaoSaude) -> PropostaSaude:
        regiao = "azul"
        i_hat = sum(
            self.infectados_est.get(b, 0.0)
            for b in self.bairros_da_regiao(regiao)
        )
        prop_reg = PropostaSaudeRegiao(
            regiao=regiao,
            infectados_est_reg=i_hat,
            med_previsto=i_hat * self.params["preco_med"],
            transp_previsto=50.0,
            dist_rota=100.0,
            transp_min=20.0,
        )
        return PropostaSaude(
            turno=observacao.turno,
            por_regiao={regiao: prop_reg},
            infectados_est=dict(self.infectados_est),
        )

    def _executar(
        self, alocacao: AlocacaoSaude, observacao: ObservacaoSaude
    ) -> ResultadoExecucaoSaude:
        verba = alocacao.verba_total
        gasto_med = min(verba * 0.8, 100.0)
        gasto_transp = min(verba - gasto_med, 20.0)
        return ResultadoExecucaoSaude(
            turno=observacao.turno,
            verba_recebida=verba,
            gasto_insumo=gasto_med,
            gasto_transporte=gasto_transp,
            doses={"A1": gasto_med / self.params["preco_med"]},
        )

    def _resetar_estado_interno(self) -> None:
        self.infectados_est.clear()

    def _clonar_estado_interno(self, origem: "SecretarioSaudeDummy") -> None:
        self.infectados_est = dict(origem.infectados_est)


def test_proposta_saude_calcula_totais_e_mapas():
    p_azul = PropostaSaudeRegiao(
        regiao="azul",
        infectados_est_reg=100.0,
        med_previsto=200.0,
        transp_previsto=40.0,
        dist_rota=80.0,
        transp_min=15.0,
    )
    p_verde = PropostaSaudeRegiao(
        regiao="verde",
        infectados_est_reg=50.0,
        med_previsto=100.0,
        transp_previsto=60.0,
        dist_rota=120.0,
        transp_min=25.0,
    )
    proposta = PropostaSaude(turno=1, por_regiao={"azul": p_azul, "verde": p_verde})

    assert proposta.pedido == {"azul": 240.0, "verde": 160.0}
    assert proposta.custo_total == pytest.approx(400.0)
    assert proposta.infectados_est_total == pytest.approx(150.0)
    assert proposta.dist_rota == {"azul": 80.0, "verde": 120.0}


def test_proposta_alimentacao_e_reserva_regional():
    prop = PropostaAlimentacao(
        turno=2,
        custo_cestas=300.0,
        custo_transporte=75.0,
        dist_rota=150.0,
        cestas_previstas={"A1": 30.0},
        custo_por_regiao={"azul": 375.0},
    )
    assert prop.custo_minimo == pytest.approx(375.0)
    assert prop.custo_total == pytest.approx(375.0)

    aloc = AlocacaoAlimentacao(verba_total=500.0, reserva_regional={"verde": 100.0})
    assert aloc.verba_livre == pytest.approx(400.0)

    with pytest.raises(ValueError):
        AlocacaoAlimentacao(verba_total=100.0, reserva_regional={"verde": 150.0})


def test_resultado_execucao_bloqueia_gasto_acima_da_verba():
    res = ResultadoExecucaoAlimentacao(
        turno=1,
        verba_recebida=200.0,
        gasto_insumo=120.0,
        gasto_transporte=35.0,
    )
    assert res.gasto_total == pytest.approx(155.0)
    assert res.sobra_devolvida == pytest.approx(45.0)

    with pytest.raises(ValueError):
        ResultadoExecucaoAlimentacao(
            turno=1,
            verba_recebida=100.0,
            gasto_insumo=80.0,
            gasto_transporte=30.0,
        )


def test_ciclo_secretario_origem_bairros_e_validacoes():
    sec = SecretarioSaudeDummy(
        criar_cidade_fake(), {"preco_med": 2.0}, algoritmo_busca="ucs"
    )

    assert sec.bairros_da_regiao("azul") == ["A1", "A2"]
    assert sec.origem_para_regiao("azul", tem_instalacao=False) == "P"
    assert sec.origem_para_regiao("azul", tem_instalacao=True) == "A1"

    with pytest.raises(ValueError):
        sec.definir_algoritmo_busca("dijkstra")  # type: ignore[arg-type]

    with pytest.raises(RuntimeError):
        sec.propor()

    obs = ObservacaoSaude(
        turno=1,
        notificados={"A1": 20.0},
        p_notif={"A1": 0.5},
    )
    sec.observar(obs)
    proposta = sec.propor()
    assert proposta.infectados_est_reg["azul"] == pytest.approx(40.0)
    assert proposta.pedido["azul"] == pytest.approx(130.0)

    resultado = sec.executar(AlocacaoSaude(verba_saude={"azul": 100.0}))
    assert resultado.gasto_total == pytest.approx(100.0)
    assert resultado.sobra_devolvida == pytest.approx(0.0)


def test_clonar_isola_estado_para_planejador():
    cidade = criar_cidade_fake()
    sec = SecretarioSaudeDummy(cidade, {"preco_med": 2.0})
    sec.observar(
        ObservacaoSaude(turno=1, notificados={"A1": 10.0}, p_notif={"A1": 0.5})
    )

    clone = sec.clonar()
    assert clone.cidade is sec.cidade  # não duplica o grafo estático
    assert clone.infectados_est == {"A1": 20.0}

    clone.observar(
        ObservacaoSaude(turno=2, notificados={"A1": 10.0}, p_notif={"A1": 0.5})
    )
    assert clone.infectados_est["A1"] == pytest.approx(40.0)
    assert sec.infectados_est["A1"] == pytest.approx(20.0)