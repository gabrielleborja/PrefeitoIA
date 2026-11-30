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
from src.environment.cidade import Cidade
from src.environment.params import Params
from tests.helpers import cidade_teste_real, params_reais


class SecretarioSaudeDummy(
    SecretarioBase[ObservacaoSaude, PropostaSaude, AlocacaoSaude, ResultadoExecucaoSaude]
):
    def __init__(self, cidade: Cidade, params: Params, algoritmo_busca="astar"):
        super().__init__(cidade, params, algoritmo_busca)
        self.infectados_est = np.zeros(cidade.n, dtype=float)

    def _atualizar_estado(self, observacao: ObservacaoSaude) -> None:
        doses_ant = (
            observacao.doses_aplicadas_anterior
            if observacao.doses_aplicadas_anterior is not None
            else np.zeros(self.cidade.n, dtype=float)
        )
        novos_est = observacao.notificados / observacao.p_notif
        self.infectados_est = np.maximum(0.0, self.infectados_est + novos_est - doses_ant)

    def _propor(self, observacao: ObservacaoSaude) -> PropostaSaude:
        por_regiao = []
        for r, regiao in enumerate(self.cidade.regioes):
            idx = np.flatnonzero(self.cidade.regiao == r)
            i_hat = float(self.infectados_est[idx].sum())
            por_regiao.append(
                PropostaSaudeRegiao(
                    regiao=regiao,
                    infectados_est_reg=i_hat,
                    med_previsto=i_hat * self.params.preco_med,
                    transp_previsto=50.0 if i_hat > 0 else 0.0,
                    dist_rota=100.0 if i_hat > 0 else 0.0,
                    transp_min=20.0 if i_hat > 0 else 0.0,
                )
            )
        return PropostaSaude(
            turno=observacao.turno,
            por_regiao=tuple(por_regiao),
            infectados_est=self.infectados_est.copy(),
        )

    def _executar(
        self, alocacao: AlocacaoSaude, observacao: ObservacaoSaude
    ) -> ResultadoExecucaoSaude:
        verba = alocacao.verba_total
        gasto_med = min(verba * 0.8, 100.0)
        gasto_transp = min(verba - gasto_med, 20.0)
        doses = np.zeros(self.cidade.n, dtype=float)
        doses[0] = gasto_med / self.params.preco_med
        return ResultadoExecucaoSaude(
            turno=observacao.turno,
            verba_recebida=verba,
            gasto_insumo=gasto_med,
            gasto_transporte=gasto_transp,
            doses=doses,
        )

    def _resetar_estado_interno(self) -> None:
        self.infectados_est = np.zeros(self.cidade.n, dtype=float)

    def _clonar_estado_interno(self, origem: "SecretarioSaudeDummy") -> None:
        self.infectados_est = origem.infectados_est.copy()


def test_proposta_saude_calcula_totais_e_arrays():
    p_norte = PropostaSaudeRegiao(
        regiao="norte",
        infectados_est_reg=100.0,
        med_previsto=200.0,
        transp_previsto=40.0,
        dist_rota=80.0,
        transp_min=15.0,
    )
    p_sul = PropostaSaudeRegiao(
        regiao="sul",
        infectados_est_reg=50.0,
        med_previsto=100.0,
        transp_previsto=60.0,
        dist_rota=120.0,
        transp_min=25.0,
    )
    proposta = PropostaSaude(turno=1, por_regiao=(p_norte, p_sul))

    assert np.allclose(proposta.pedido, np.array([240.0, 160.0]))
    assert proposta.custo_total == pytest.approx(400.0)
    assert proposta.infectados_est_total == pytest.approx(150.0)
    assert np.allclose(proposta.dist_rota, np.array([80.0, 120.0]))


def test_proposta_alimentacao_e_reserva_regional():
    prop = PropostaAlimentacao(
        turno=2,
        custo_cestas=300.0,
        custo_transporte=75.0,
        dist_rota=150.0,
        cestas_previstas=np.array([30.0, 0.0, 0.0]),
        custo_por_regiao=np.array([375.0, 0.0]),
    )
    assert prop.custo_minimo == pytest.approx(375.0)
    assert prop.custo_total == pytest.approx(375.0)

    aloc = AlocacaoAlimentacao(
        verba_total=500.0, reserva_regional=np.array([0.0, 100.0])
    )
    assert aloc.verba_livre == pytest.approx(400.0)

    with pytest.raises(ValueError):
        AlocacaoAlimentacao(
            verba_total=100.0, reserva_regional=np.array([0.0, 150.0])
        )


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
    cidade = cidade_teste_real()
    params = params_reais(preco_med=2.0)
    sec = SecretarioSaudeDummy(cidade, params, algoritmo_busca="ucs")

    assert sec.bairros_da_regiao("norte") == ["N1", "N2"]
    assert sec.origem_para_regiao("norte", tem_instalacao=False) == "P"
    assert sec.origem_para_regiao("norte", tem_instalacao=True) == cidade.ids[int(cidade.mediana[0])]

    with pytest.raises(ValueError):
        sec.definir_algoritmo_busca("dijkstra")  # type: ignore[arg-type]

    with pytest.raises(RuntimeError):
        sec.propor()

    obs = ObservacaoSaude(
        turno=1,
        notificados=np.array([20.0, 0.0, 0.0]),
        p_notif=np.array([0.5, 0.5, 0.5]),
        posto=np.zeros(len(cidade.regioes), dtype=bool),
    )
    sec.observar(obs)
    proposta = sec.propor()
    assert proposta.infectados_est_reg[0] == pytest.approx(40.0)
    assert proposta.pedido[0] == pytest.approx(130.0)

    resultado = sec.executar(AlocacaoSaude(verba_saude=np.array([100.0, 0.0])))
    assert resultado.gasto_total == pytest.approx(100.0)
    assert resultado.sobra_devolvida == pytest.approx(0.0)


def test_clonar_isola_estado_para_planejador():
    cidade = cidade_teste_real()
    params = params_reais(preco_med=2.0)
    sec = SecretarioSaudeDummy(cidade, params)
    posto = np.zeros(len(cidade.regioes), dtype=bool)
    sec.observar(
        ObservacaoSaude(
            turno=1,
            notificados=np.array([10.0, 0.0, 0.0]),
            p_notif=np.array([0.5, 0.5, 0.5]),
            posto=posto,
        )
    )

    clone = sec.clonar()
    assert clone.cidade is sec.cidade  # não duplica o grafo estático
    assert np.allclose(clone.infectados_est, np.array([20.0, 0.0, 0.0]))

    clone.observar(
        ObservacaoSaude(
            turno=2,
            notificados=np.array([10.0, 0.0, 0.0]),
            p_notif=np.array([0.5, 0.5, 0.5]),
            posto=posto,
        )
    )
    clone.propor()
    clone.executar(AlocacaoSaude(verba_saude=np.array([100.0, 0.0])))

    assert clone.infectados_est[0] == pytest.approx(40.0)
    assert sec.infectados_est[0] == pytest.approx(20.0)
    assert sec.ultima_proposta is None
    assert sec.ultimo_resultado is None
