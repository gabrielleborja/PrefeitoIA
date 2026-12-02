from src.environment.notificacao import observacao_saude
from src.environment.state import CityState

from .planejador import PrefeitoPlanejadorBase
from .prefeito_base import ContextoTurnoPrefeito, DecisaoPrefeito
from .secretario_base import SecretarioBase


class PrefeitoOraculo(PrefeitoPlanejadorBase):
    """Referência superior: planeja em horizonte de H turnos usando o estado real."""

    nome = "oraculo"

    def _preparar_secretario_saude(
        self, estado_ref: CityState, contexto: ContextoTurnoPrefeito
    ) -> SecretarioBase:
        if self._sec_saude is not None:
            return self._sec_saude

        sec = self._obter_secretario_saude_padrao(estado_ref.params)
        obs = observacao_saude(
            estado_ref, self.cidade, doses_anteriores=contexto.doses_aplicadas_anterior
        )
        prop_s = contexto.proposta_saude
        n = self.cidade.n
        sec.carregar_estimativas(
            obs,
            proposta=prop_s,
            infectados_est=(
                prop_s.infectados_est if prop_s.infectados_est.size == n else estado_ref.I
            ),
            novos_est=prop_s.novos_est if prop_s.novos_est.size == n else None,
            imunes_est=estado_ref.imunes,
            suscetiveis_est=(
                prop_s.suscetiveis_est if prop_s.suscetiveis_est.size == n else None
            ),
            p_notif=prop_s.p_notif if prop_s.p_notif.size == n else obs.p_notif,
        )
        return sec

    def _estado_real_planejamento(self, contexto: ContextoTurnoPrefeito) -> CityState:
        if contexto.estado_real is None:
            raise ValueError(
                "PrefeitoOraculo requer `contexto.estado_real` preenchido "
                "(use incluir_estado_real=True em criar_contexto_turno)."
            )
        params_ref = (
            contexto.params_reais
            if contexto.params_reais is not None
            else contexto.estado_real.params
        )
        estado = contexto.estado_real.clone(params=params_ref)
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
