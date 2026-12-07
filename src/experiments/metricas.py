"""Métricas observadas após cada turno de um episódio."""

from src.environment.ambiente import Ambiente, ResultadoTurno
from src.environment.params import Params


def registrar_metricas_turno(
    ambiente: Ambiente,
    resultado: ResultadoTurno,
    saldo_antes: float,
    params_reais: Params,
) -> dict[str, float | int | str | None]:
    """Registra resultados reais sem alterar as observações dos agentes."""
    cidade = ambiente.cidade
    estado = ambiente.estado
    registro = ambiente.historico[-1]
    economia = resultado.economia
    rotas_alim = ambiente.sec_alim.ultimo_resultado.rotas
    rotas_saude = ambiente.sec_saude.ultimo_resultado.rotas
    obra = registro["obra"]
    custo_obra = float(saldo_antes - economia.saldo_anterior) if obra else 0.0

    fome_regional = {}
    for indice, nome in enumerate(cidade.regioes):
        bairros = cidade.regiao == indice
        populacao = cidade.pop[bairros]
        fome_regional[f"fome_{nome}"] = float(
            populacao @ estado.fome[bairros] / populacao.sum()
        )
    valores_fome = list(fome_regional.values())

    erros = getattr(ambiente.prefeito, "historico_erros", ())
    estimativa = erros[-1] if erros else None
    dados: dict[str, float | int | str | None] = {
        "gasto_alimentacao": economia.gasto_alimentacao,
        "gasto_saude": economia.gasto_saude,
        "manutencao": economia.manutencao,
        "custo_obra": custo_obra,
        "gasto_total_turno": economia.gasto_total + economia.manutencao + custo_obra,
        "desigualdade_fome": max(valores_fome) - min(valores_fome),
        "rotas_alimentacao": len(rotas_alim),
        "rotas_saude": len(rotas_saude),
        "distancia_rotas": sum(r.distancia_total for r in rotas_alim + rotas_saude),
        "nos_expandidos_rotas": sum(r.nos_expandidos for r in rotas_alim + rotas_saude),
        "tempo_rotas_s": sum(r.tempo_s for r in rotas_alim + rotas_saude),
        "beta0_real": params_reais.beta0,
        "acoplamento_fome_real": params_reais.acoplamento_fome,
        "contagio_vizinhos_real": params_reais.contagio_vizinhos,
        "beta0_est": None if estimativa is None else estimativa.beta0_est,
        "acoplamento_fome_est": (
            None if estimativa is None else estimativa.acoplamento_fome_est
        ),
        "contagio_vizinhos_est": (
            None if estimativa is None else estimativa.contagio_vizinhos_est
        ),
        "erro_abs_beta0": (
            None if estimativa is None else abs(estimativa.beta0_est - params_reais.beta0)
        ),
        "erro_abs_acoplamento_fome": (
            None
            if estimativa is None
            else abs(estimativa.acoplamento_fome_est - params_reais.acoplamento_fome)
        ),
        "erro_abs_contagio_vizinhos": (
            None
            if estimativa is None
            else abs(estimativa.contagio_vizinhos_est - params_reais.contagio_vizinhos)
        ),
        "fase_nivel3": None if estimativa is None else estimativa.fase,
        "amostras_validas_nivel3": (
            None if estimativa is None else estimativa.amostras_validas
        ),
        "erro_previsao_mae": (
            None if estimativa is None else estimativa.erro_previsao_mae
        ),
        "erro_previsao_rmse": (
            None if estimativa is None else estimativa.erro_previsao_rmse
        ),
        "mudanca_regime": None if estimativa is None else estimativa.mudanca_regime,
    }
    dados.update(fome_regional)
    return dados
