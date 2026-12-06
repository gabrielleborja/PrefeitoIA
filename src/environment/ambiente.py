from dataclasses import dataclass, field

import numpy as np

from src.agents.alimentacao import SecretarioAlimentacao
from src.agents.prefeito_base import (
    ContextoTurnoPrefeito,
    DecisaoPrefeito,
    EscolhaObra,
    PrefeitoBase,
    criar_contexto_turno,
)
from src.agents.propostas import ObservacaoAlimentacao
from src.agents.saude import SecretarioSaude
from src.environment.cidade import Cidade
from src.environment.economia import ResultadoEconomia, passo_economia
from src.environment.fome import aplicar_entregas, passo_fome
from src.environment.instalacoes import construir
from src.environment.notificacao import notificar, observacao_saude
from src.environment.params import Params
from src.environment.saude import passo_saude
from src.environment.state import CityState, estado_inicial
from src.utils import criar_rng

TOLERANCIA = 1e-9
LIMITE_ERRADICACAO = 1.0  # menos de 1 infectado na cidade = doença erradicada

@dataclass
class ResultadoTurno:
    """O que aconteceu num turno, depois da decisão do prefeito."""

    novos: np.ndarray            # novos casos reais por bairro
    doses_efetivas: np.ndarray   # doses que curaram alguém
    economia: ResultadoEconomia  # saldo, caos, arrecadação, gastos
    fim: str | None              # "fome"(derrota), "infectados"(derrota), "saldo"(derrota), "vitoria", "tempo"(derrota) ou none


def verificar_fim(estado: CityState, economia: ResultadoEconomia) -> str | None:
    """Vê se o jogo acabou e por quê. Derrota tem prioridade sobre vitória."""
    p = estado.params

    if economia.fome_media > p.fome_max + TOLERANCIA:
        return "fome"
    if economia.infectados_reais > p.infectados_max + TOLERANCIA:
        return "infectados"
    if estado.saldo < -TOLERANCIA:
        return "saldo"

    if economia.infectados_reais < LIMITE_ERRADICACAO:
        return "vitoria"

    if estado.turno >= p.turnos_max:
        return "tempo"

    return None

def observacao_alimentacao(estado: CityState) -> ObservacaoAlimentacao:
    """Monta o que o secretário da Alimentação vê: fome, segurança e depósitos.

    Os arrays são copiados para o agente não alterar o estado.
    """
    return ObservacaoAlimentacao(
        turno=estado.turno,
        fome=estado.fome.copy(),
        seguranca=estado.seguranca.copy(),
        deposito=estado.deposito.copy(),
    )

def aplicar_turno(
    estado: CityState,
    cidade: Cidade,
    *,
    obra: EscolhaObra | None,
    cestas: np.ndarray,
    doses: np.ndarray,
    gasto_alimentacao: float,
    gasto_saude: float,
) -> ResultadoTurno:
    """Aplica tudo o que acontece depois da decisão do prefeito, na ordem da especificação.

    Só altera o `estado` recebido, então também funciona num clone (usado pelo planejador).
    """
    # execução: a obra é construída e debitada
    if obra is not None:
        construir(estado, cidade, obra.tipo, obra.regiao)

    # Saúde: doses curam, contágio com a fome do início do turno, imunidade vencida volta para S
    novos, doses_efetivas = passo_saude(estado, cidade, doses)
    notificar(estado, cidade, novos)

    # Fome: entregas reduzem a fome e renovam a segurança; depois a fome volta a crescer onde acabou
    aplicar_entregas(estado, cidade, cestas)
    passo_fome(estado, cidade)

    # Economia: arrecadação pelo caos, gastos e manutenção
    economia = passo_economia(
        estado,
        cidade,
        gasto_alimentacao=gasto_alimentacao,
        gasto_saude=gasto_saude,
    )

    estado.turno += 1
    fim = verificar_fim(estado, economia)

    return ResultadoTurno(
        novos=novos,
        doses_efetivas=doses_efetivas,
        economia=economia,
        fim=fim,
    )


class Ambiente:

    def __init__(self, cidade: Cidade, params: Params, prefeito: PrefeitoBase, seed: int = 42):
        self.cidade = cidade
        self.prefeito = prefeito
        self.estado = estado_inicial(cidade, params, criar_rng(seed))
        self.sec_alim = SecretarioAlimentacao(cidade, params)
        self.sec_saude = SecretarioSaude(cidade, params)

        # Oráculo e nível 3 simulam com cópias dos secretários
        if hasattr(prefeito, "vincular_secretarios"):
            prefeito.vincular_secretarios(self.sec_alim, self.sec_saude)

        # Os casos iniciais são notificados como se tivessem acabado de surgir (sem isso a saúde começa estimando zero infectados)
        notificar(self.estado, cidade, self.estado.I)

        self.doses_anteriores: np.ndarray | None = None
        self.historico: list[dict] = []
        self.fim: str | None = None

    def observar(self) -> ContextoTurnoPrefeito:
        #Passos 1 a 3: secretários observam, estimam e propõem. depois devolve o que o prefeito vê
        self.sec_alim.observar(observacao_alimentacao(self.estado))
        self.sec_saude.observar(
            observacao_saude(self.estado, self.cidade, doses_anteriores=self.doses_anteriores)
        )
        proposta_alim = self.sec_alim.propor()
        proposta_saude = self.sec_saude.propor()

        return criar_contexto_turno(
            self.estado,
            self.cidade,
            proposta_alim,
            proposta_saude,
            doses_aplicadas_anterior=self.doses_anteriores,
            incluir_estado_real=(self.prefeito.nome == "oraculo"),  # só o oráculo vê o estado real
        )

    def step(self) -> ResultadoTurno:
        """turno completo de jogo"""
        if self.fim is not None:
            raise RuntimeError(f"O episódio já terminou ({self.fim}).")

        turno = self.estado.turno
        contexto = self.observar()
        decisao = self.prefeito.decidir(contexto)

        res_alim = self.sec_alim.executar(decisao.alocacao_alimentacao)
        res_saude = self.sec_saude.executar(decisao.alocacao_saude)

        resultado = aplicar_turno(
            self.estado,
            self.cidade,
            obra=decisao.obra,
            cestas=res_alim.cestas,
            doses=res_saude.doses,
            gasto_alimentacao=res_alim.gasto_total,
            gasto_saude=res_saude.gasto_total,
        )

        self.doses_anteriores = resultado.doses_efetivas
        self.fim = resultado.fim
        self._registrar(turno, contexto, decisao, resultado)
        return resultado

    def rodar(self) -> list[dict]:
        """Joga até o fim e devolve o histórico."""
        while self.fim is None:
            self.step()
        return self.historico

    def _registrar(self, turno: int, contexto: ContextoTurnoPrefeito,
                   decisao: DecisaoPrefeito, resultado: ResultadoTurno) -> None:
        economia = resultado.economia
        self.historico.append({
            "turno": turno,
            "infectados_reais": economia.infectados_reais,
            "infectados_estimados": float(contexto.proposta_saude.infectados_est_total),
            "novos_reais": float(resultado.novos.sum()),
            "notificados": float(self.estado.notificados.sum()),
            "fome_media": economia.fome_media,
            "saldo": economia.saldo_final,
            "caos": economia.caos,
            "arrecadacao": economia.arrecadacao,
            "verba_alimentacao": float(decisao.alocacao_alimentacao.verba_total),
            "verba_saude": float(decisao.alocacao_saude.verba_total),
            "obra": None if decisao.obra is None else (decisao.obra.tipo, decisao.obra.regiao),
            "fim": resultado.fim,
        })