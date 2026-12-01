from .prefeito_base import ContextoTurnoPrefeito, DecisaoPrefeito, PrefeitoBase, alocar_reativo


class PrefeitoReativo(PrefeitoBase):
    """Baseline nível 0: sem obras, prioriza o mínimo de fome e divide o resto na saúde."""

    nome = "reativo"

    def _decidir(self, contexto: ContextoTurnoPrefeito) -> DecisaoPrefeito:
        aloc_alim, aloc_saude, caixa = alocar_reativo(self.cidade, contexto)
        return DecisaoPrefeito(
            obra=None,
            alocacao_alimentacao=aloc_alim,
            alocacao_saude=aloc_saude,
            diagnostico={
                "estrategia": self.nome,
                "turno": contexto.turno,
                "verba_alimentacao": aloc_alim.verba_total,
                "verba_saude": aloc_saude.verba_total,
                "caixa_preservado": caixa,
            },
        )
