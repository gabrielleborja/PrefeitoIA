"""Intervenções usadas apenas nos experimentos comparativos."""

from dataclasses import replace
import math

from src.agents.prefeito_oraculo import PrefeitoOraculo
from src.agents.prefeito_base import ContextoTurnoPrefeito
from src.environment.cidade import Cidade
from src.environment.params import Params
from src.environment.state import CityState


class PrefeitoOraculoFixo(PrefeitoOraculo):
    """Planeja com o β₀ inicial mesmo após uma mudança real no ambiente."""

    def __init__(self, cidade: Cidade, params: Params):
        super().__init__(cidade, params)
        self.params_modelo = params

    def _estado_real_planejamento(self, contexto: ContextoTurnoPrefeito) -> CityState:
        estado = super()._estado_real_planejamento(contexto)
        return estado.clone(params=self.params_modelo)


def mudar_beta0(estado: CityState, novo_beta0: float) -> None:
    """Troca apenas o parâmetro real de transmissão do ambiente."""
    if not math.isfinite(novo_beta0) or novo_beta0 <= 0:
        raise ValueError("novo_beta0 deve ser finito e positivo")
    estado.params = replace(estado.params, beta0=float(novo_beta0))
