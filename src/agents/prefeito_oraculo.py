import numpy as np

from src.environment.notificacao import observacao_saude
from src.environment.state import CityState

from .planejador import PrefeitoPlanejadorBase
from .prefeito_base import ContextoTurnoPrefeito, DecisaoPrefeito
from .saude import SecretarioSaude
from .secretario_base import SecretarioBase


class PrefeitoOraculo(PrefeitoPlanejadorBase):
    """Referência superior: planeja em horizonte de H turnos usando o estado real."""

    nome = "oraculo"

    def _preparar_secretario_saude(
        self, state_ref: CityState, contexto: ContextoTurnoPrefeito
    ) -> SecretarioBase:
        if self._sec_saude is not None:
            return self._sec_saude

        sec = SecretarioSaude(self.cidade, state_ref.params)
        sec._cache_dist_rota = self._cache_dist_saude
        obs = observacao_saude(
            state_ref, self.cidade, doses_anteriores=contexto.doses_aplicadas_anterior
        )
        sec.ultima_observacao = obs
        sec.ultima_proposta = contexto.proposta_saude
        sec._ultimo_turno_estimado = int(state_ref.turno)

        prop_s = contexto.proposta_saude
        n = self.cidade.n
        sec._p_notif = prop_s.p_notif.copy() if prop_s.p_notif.size == n else obs.p_notif.copy()
        sec._infectados_est = (
            prop_s.infectados_est.copy() if prop_s.infectados_est.size == n else state_ref.I.copy()
        )
        sec._novos_est = (
            prop_s.novos_est.copy() if prop_s.novos_est.size == n else np.zeros(n, dtype=float)
        )
        sec._imunes_est = state_ref.imunes.copy()
        imunes_tot = (
            sec._imunes_est.sum(axis=1)
            if sec._imunes_est.ndim == 2 and sec._imunes_est.shape[1] > 0
            else np.zeros(n, dtype=float)
        )
        sec._suscetiveis_est = (
            prop_s.suscetiveis_est.copy()
            if prop_s.suscetiveis_est.size == n
            else np.maximum(0.0, self.cidade.pop - sec._infectados_est - imunes_tot)
        )
        return sec

    def _estado_real_planejamento(self, contexto: ContextoTurnoPrefeito) -> CityState:
        if contexto.state_real is None:
            raise ValueError(
                "PrefeitoOraculo requer `contexto.state_real` preenchido "
                "(use incluir_estado_real=True em criar_contexto_turno)."
            )
        params_ref = (
            contexto.params_reais
            if contexto.params_reais is not None
            else contexto.state_real.params
        )
        estado = contexto.state_real.clone(params=params_ref)
        estado.saldo = float(contexto.saldo)
        estado.turno = int(contexto.turno)
        return estado

    def _decidir(self, contexto: ContextoTurnoPrefeito) -> DecisaoPrefeito:
        estado_real = self._estado_real_planejamento(contexto)
        sec_alim = self._preparar_secretario_alimentacao(estado_real, contexto)
        sec_saude = self._preparar_secretario_saude(estado_real, contexto)

        res_obras = self.planejador_obras.planejar(
            estado_real, contexto, sec_alimentacao=sec_alim, sec_saude=sec_saude
        )
        self.ultimo_planejamento = res_obras
        return self._montar_decisao_planejada(contexto, res_obras)
