import math
from dataclasses import dataclass

import numpy as np

from .cidade import Cidade
from .fome import fome_media
from .instalacoes import custo_manutencao_turno
from .state import CityState


@dataclass(frozen=True)
class ResultadoEconomia:
    saldo_anterior: float
    fome_media: float
    infectados_reais: float
    caos: float
    arrecadacao: float
    gasto_alimentacao: float
    gasto_saude: float
    manutencao: float
    saldo_final: float

    @property
    def gasto_total(self) -> float:
        return self.gasto_alimentacao + self.gasto_saude


def passo_economia(
    estado: CityState,
    cidade: Cidade,
    *,
    gasto_alimentacao: float,
    gasto_saude: float,
) -> ResultadoEconomia:
    """Aplica arrecadação, gastos efetivos e manutenção ao saldo.

    Deve ser chamado depois das entregas, da doença e de uma eventual construção.
    A obra já é debitada por ``construir_instalacao`` e não entra novamente aqui.
    Mantém a fórmula de caos já usada pelo planejador, normalizada pelos
    limites de derrota. O saldo pode ficar negativo para a checagem de falência.
    """
    gasto_alimentacao = float(gasto_alimentacao)
    gasto_saude = float(gasto_saude)
    for nome, valor in (
        ("gasto_alimentacao", gasto_alimentacao),
        ("gasto_saude", gasto_saude),
    ):
        if not math.isfinite(valor) or valor < 0:
            raise ValueError(f"{nome} deve ser finito e não negativo: {valor}")

    saldo_anterior = float(estado.saldo)
    if not math.isfinite(saldo_anterior):
        raise ValueError(f"saldo deve ser finito: {saldo_anterior}")

    populacao_total = float(cidade.pop.sum())
    if populacao_total <= 0:
        raise ValueError("a população total da cidade deve ser positiva")

    p = estado.params
    fome = fome_media(estado, cidade)
    infectados = float(estado.I.sum())
    taxa_fome = fome / max(float(p.fome_max), 1e-6)
    taxa_doenca = infectados / max(float(p.infectados_max), 1.0)
    caos = float(
        np.clip(float(p.peso_fome) * taxa_fome + float(p.peso_saude) * taxa_doenca, 0.0, 1.0)
    )
    arrecadacao = float(p.arrecadacao_base * (1.0 - caos))
    manutencao = custo_manutencao_turno(estado, cidade)
    saldo_final = (
        saldo_anterior + arrecadacao - gasto_alimentacao - gasto_saude - manutencao
    )

    resultado = ResultadoEconomia(
        saldo_anterior=saldo_anterior,
        fome_media=fome,
        infectados_reais=infectados,
        caos=caos,
        arrecadacao=arrecadacao,
        gasto_alimentacao=gasto_alimentacao,
        gasto_saude=gasto_saude,
        manutencao=manutencao,
        saldo_final=saldo_final,
    )
    estado.saldo = saldo_final
    return resultado
