"""Análises da T30 sobre episódios pareados pela mesma seed.

Uso:
    python -m src.experiments.analise --seeds 30 --saida resultados/t30
"""

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.algorithms.busca import buscar, comparar_pares
from src.environment.cidade import Cidade, carregar_cidade
from src.environment.params import CAMINHO_PADRAO, Params, carregar_params
from src.experiments.run import PREFEITOS, RAIZ, executar_rodada, rodar_episodio
from src.experiments.visualizacao import gerar_graficos


def calcular_regret(
    turnos: pd.DataFrame,
    *,
    coluna_politica: str = "prefeito",
    referencia: str = "oraculo",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Soma I_agente − I_referência nos turnos observados por ambos."""
    colunas = ["seed", "turno", "infectados_reais"]
    oraculo = turnos.loc[turnos[coluna_politica] == referencia, colunas].rename(
        columns={"infectados_reais": "infectados_referencia"}
    )
    if oraculo.empty:
        raise ValueError(f"Referência {referencia!r} ausente dos turnos")
    pares = turnos.merge(oraculo, on=["seed", "turno"], how="inner", validate="many_to_one")
    pares["diferenca_infectados"] = (
        pares["infectados_reais"] - pares["infectados_referencia"]
    )
    pares = pares.sort_values([coluna_politica, "seed", "turno"])
    chaves = [coluna_politica, "seed"]
    pares["regret_acumulado"] = pares.groupby(chaves)["diferenca_infectados"].cumsum()
    resumo = pares.groupby(chaves, as_index=False).agg(
        regret_infectados=("diferenca_infectados", "sum"),
        turnos_comparados=("turno", "size"),
    )
    return pares, resumo


def _intervalo_wilson(vitorias: int, total: int) -> tuple[float, float]:
    z = 1.96
    proporcao = vitorias / total
    denominador = 1 + z * z / total
    centro = (proporcao + z * z / (2 * total)) / denominador
    margem = z * (
        proporcao * (1 - proporcao) / total + z * z / (4 * total * total)
    ) ** 0.5 / denominador
    return max(0.0, centro - margem), min(1.0, centro + margem)


def resumir_politicas(
    episodios: pd.DataFrame,
    regret: pd.DataFrame | None = None,
    *,
    coluna_politica: str = "prefeito",
) -> pd.DataFrame:
    """Agrega vitórias, causas, duração, infecções, custo, fome e obras."""
    linhas = []
    for politica, grupo in episodios.groupby(coluna_politica, sort=False):
        total = len(grupo)
        vitorias = int(grupo["venceu"].sum())
        inferior, superior = _intervalo_wilson(vitorias, total)
        venceu = grupo.loc[grupo["venceu"]]
        linha = {
            coluna_politica: politica,
            "episodios": total,
            "vitorias": vitorias,
            "taxa_vitoria": vitorias / total,
            "ic95_vitoria_inferior": inferior,
            "ic95_vitoria_superior": superior,
            "derrotas_fome": int((grupo["fim"] == "fome").sum()),
            "derrotas_infectados": int((grupo["fim"] == "infectados").sum()),
            "derrotas_saldo": int((grupo["fim"] == "saldo").sum()),
            "derrotas_tempo": int((grupo["fim"] == "tempo").sum()),
            "turnos_vitoria_media": venceu["turnos"].mean(),
            "infectados_acumulados_media": grupo["infectados_acumulados"].mean(),
            "gasto_total_media": grupo["gasto_total"].mean(),
            "desigualdade_fome_maxima_media": grupo["desigualdade_fome_maxima"].mean(),
            "obras_media": grupo["obras"].mean(),
        }
        if regret is not None:
            comparacoes = regret.loc[regret[coluna_politica] == politica]
            linha["regret_medio"] = comparacoes["regret_infectados"].mean()
            linha["turnos_comparados_media"] = comparacoes["turnos_comparados"].mean()
        linhas.append(linha)
    return pd.DataFrame(linhas)


def comparar_episodios_pareados(
    episodios: pd.DataFrame,
    regret: pd.DataFrame,
    *,
    reamostragens: int = 20_000,
) -> pd.DataFrame:
    """Diferenças por seed contra o oráculo, com IC bootstrap de 95%."""
    oraculo = episodios.loc[episodios.prefeito == "oraculo"].set_index("seed")
    if oraculo.empty:
        raise ValueError("Oráculo ausente dos episódios")
    gerador = np.random.default_rng(42)
    linhas = []
    for nome, grupo in episodios.groupby("prefeito"):
        if nome == "oraculo":
            continue
        agente = grupo.set_index("seed").loc[oraculo.index]
        regret_agente = regret.loc[regret.prefeito == nome].set_index("seed")
        valores = {
            "delta_vitorias_pp": 100 * (
                agente.venceu.astype(int) - oraculo.venceu.astype(int)
            ).to_numpy(),
            "delta_gasto_total": (agente.gasto_total - oraculo.gasto_total).to_numpy(),
            "delta_infectados_acumulados": (
                agente.infectados_acumulados - oraculo.infectados_acumulados
            ).to_numpy(),
            "regret_infectados": regret_agente.loc[oraculo.index].regret_infectados.to_numpy(),
        }
        indices = gerador.integers(0, len(agente), size=(reamostragens, len(agente)))
        for metrica, amostras in valores.items():
            medias = amostras[indices].mean(axis=1)
            inferior, superior = np.quantile(medias, [0.025, 0.975])
            linhas.append({
                "prefeito": nome,
                "metrica": metrica,
                "media": float(amostras.mean()),
                "ic95_inferior": float(inferior),
                "ic95_superior": float(superior),
            })
    return pd.DataFrame(linhas)


def fome_por_regiao(turnos: pd.DataFrame, cidade: Cidade) -> pd.DataFrame:
    """Transforma as colunas regionais em séries de turnos."""
    colunas = [f"fome_{nome}" for nome in cidade.regioes]
    longo = turnos.melt(
        id_vars=["prefeito", "seed", "turno"],
        value_vars=colunas,
        var_name="regiao",
        value_name="fome",
    )
    longo["regiao"] = longo["regiao"].str.removeprefix("fome_")
    return longo


def _regiao_critica(turnos: pd.DataFrame, cidade: Cidade, limite: float) -> pd.Series:
    colunas = [f"fome_{nome}" for nome in cidade.regioes]
    return turnos[colunas].max(axis=1).gt(limite) & turnos["fome_media"].le(limite)


def varrer_acoplamento(
    cidade: Cidade,
    params: Params,
    *,
    seeds: int,
    valores: list[float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Repete as mesmas seeds sob diferentes valores reais de c."""
    episodios = []
    turnos = []
    for valor in valores:
        params_c = replace(params, acoplamento_fome=valor)
        resumos, linhas = executar_rodada(
            cidade, params_c, seeds=seeds, nomes_prefeitos=list(PREFEITOS), silencioso=True
        )
        episodios.extend({"c": valor, **r} for r in resumos)
        turnos.extend({"c": valor, **t} for t in linhas)
        print(f"Varredura de c: {valor:g} concluído ({seeds} seeds)", flush=True)

    df_episodios = pd.DataFrame(episodios)
    df_turnos = pd.DataFrame(turnos)
    df_turnos["regiao_critica"] = _regiao_critica(df_turnos, cidade, params.fome_max)
    fracao = df_turnos.groupby(["c", "prefeito", "seed"], as_index=False).agg(
        fracao_turnos_regiao_critica=("regiao_critica", "mean"),
        desigualdade_fome_media=("desigualdade_fome", "mean"),
    )
    df_episodios = df_episodios.merge(
        fracao, on=["c", "prefeito", "seed"], validate="one_to_one"
    )
    resumo = df_episodios.groupby(["c", "prefeito"], as_index=False).agg(
        episodios=("seed", "size"),
        taxa_vitoria=("venceu", "mean"),
        regiao_critica_fracao_media=("fracao_turnos_regiao_critica", "mean"),
        desigualdade_fome_media=("desigualdade_fome_media", "mean"),
        desigualdade_fome_maxima_media=("desigualdade_fome_maxima", "mean"),
    )
    return df_episodios, df_turnos, resumo


def experimentar_mudanca_beta0(
    cidade: Cidade,
    params: Params,
    *,
    seeds: int,
    turno_mudanca: int,
    beta_novo: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compara N3, oráculo atualizado e oráculo de modelo fixo."""
    episodios = []
    turnos = []
    politicas = (
        ("oraculo_atualizado", "oraculo", False),
        ("oraculo_fixo", "oraculo", True),
        ("nivel3", "nivel3", False),
    )
    for seed in range(seeds):
        for politica, prefeito, fixo in politicas:
            resumo, linhas = rodar_episodio(
                cidade,
                params,
                prefeito,
                seed,
                mudanca_beta0=(turno_mudanca, beta_novo),
                oraculo_fixo=fixo,
            )
            episodios.append({
                **resumo,
                "politica": politica,
                "mudanca_observada": resumo["turnos"] > turno_mudanca,
            })
            turnos.extend({**linha, "politica": politica} for linha in linhas)
        if (seed + 1) % 5 == 0 or seed + 1 == seeds:
            print(f"Mudança de β₀: {seed + 1}/{seeds} seeds", flush=True)

    df_episodios = pd.DataFrame(episodios)
    df_turnos = pd.DataFrame(turnos)
    _, regret_seed = calcular_regret(
        df_turnos, coluna_politica="politica", referencia="oraculo_atualizado"
    )
    resumo = resumir_politicas(
        df_episodios, regret_seed, coluna_politica="politica"
    )
    resumo["mudancas_observadas"] = resumo["politica"].map(
        df_episodios.groupby("politica")["mudanca_observada"].sum()
    )
    return df_episodios, df_turnos, resumo


def comparar_buscas(cidade: Cidade, repeticoes: int = 20) -> pd.DataFrame:
    """Compara os três algoritmos nos pares com caminhos diferentes."""
    if repeticoes < 1:
        raise ValueError("repeticoes deve ser positivo")
    linhas = []
    for origem, destino, resultados in comparar_pares(cidade.grafo, nos=cidade.ids):
        if len({tuple(r.caminho) for r in resultados.values()}) < 2:
            continue
        custo_otimo = resultados["ucs"].custo
        for algoritmo, resultado in resultados.items():
            tempos = [
                buscar(cidade.grafo, origem, destino, algoritmo=algoritmo).tempo_s
                for _ in range(repeticoes)
            ]
            linhas.append({
                "origem": origem,
                "destino": destino,
                "algoritmo": algoritmo,
                "caminho": " → ".join(resultado.caminho),
                "custo": resultado.custo,
                "excesso_custo_vs_ucs": resultado.custo - custo_otimo,
                "nos_expandidos": resultado.nos_expandidos,
                "tempo_mediano_s": float(pd.Series(tempos).median()),
            })
    return pd.DataFrame(
        linhas,
        columns=[
            "origem", "destino", "algoritmo", "caminho", "custo",
            "excesso_custo_vs_ucs", "nos_expandidos", "tempo_mediano_s",
        ],
    )


def executar_analise(
    cidade: Cidade,
    params: Params,
    *,
    seeds: int,
    valores_c: list[float],
    turno_mudanca: int,
    beta_novo: float,
    saida: Path,
) -> None:
    """Executa todos os cenários e salva tabelas auditáveis."""
    saida.mkdir(parents=True, exist_ok=True)
    resumos, linhas = executar_rodada(
        cidade, params, seeds=seeds, nomes_prefeitos=list(PREFEITOS), silencioso=True
    )
    episodios = pd.DataFrame(resumos)
    turnos = pd.DataFrame(linhas)
    regret_turnos, regret_seed = calcular_regret(turnos)
    resumo = resumir_politicas(episodios, regret_seed)
    episodios.to_csv(saida / "episodios.csv", index=False)
    turnos.to_csv(saida / "turnos.csv", index=False)
    regret_turnos.to_csv(saida / "regret_turnos.csv", index=False)
    regret_seed.to_csv(saida / "regret_seeds.csv", index=False)
    resumo.to_csv(saida / "resumo_politicas.csv", index=False)
    comparar_episodios_pareados(episodios, regret_seed).to_csv(
        saida / "comparacao_pareada.csv", index=False
    )
    fome_por_regiao(turnos, cidade).to_csv(saida / "fome_regioes.csv", index=False)
    turnos.loc[turnos["obra"].ne("")].to_csv(saida / "obras.csv", index=False)
    turnos.loc[turnos["prefeito"].eq("nivel3")].to_csv(
        saida / "erros_nivel3.csv", index=False
    )
    print(f"Base: {seeds} seeds × {len(PREFEITOS)} prefeitos concluídas", flush=True)

    ep_c, turnos_c, resumo_c = varrer_acoplamento(
        cidade, params, seeds=seeds, valores=valores_c
    )
    ep_c.to_csv(saida / "acoplamento_episodios.csv", index=False)
    turnos_c.to_csv(saida / "acoplamento_turnos.csv", index=False)
    resumo_c.to_csv(saida / "acoplamento_resumo.csv", index=False)

    ep_beta, turnos_beta, resumo_beta = experimentar_mudanca_beta0(
        cidade,
        params,
        seeds=seeds,
        turno_mudanca=turno_mudanca,
        beta_novo=beta_novo,
    )
    ep_beta.to_csv(saida / "mudanca_beta_episodios.csv", index=False)
    turnos_beta.to_csv(saida / "mudanca_beta_turnos.csv", index=False)
    resumo_beta.to_csv(saida / "mudanca_beta_resumo.csv", index=False)

    comparar_buscas(cidade).to_csv(saida / "buscas_pares.csv", index=False)
    gerar_graficos(saida, turno_mudanca)
    print(f"Análises salvas em {saida}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Executa as análises da tarefa 30")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--cidade", default="data/cidade_real.json")
    parser.add_argument("--config", default=str(CAMINHO_PADRAO))
    parser.add_argument("--saida", default="resultados/t30")
    parser.add_argument("--c-valores", type=float, nargs="+", default=[0.0, 0.9, 1.8, 2.7, 3.6])
    parser.add_argument("--beta-turno", type=int, default=6,
                        help="turno humano em que β₀ muda, antes da decisão")
    parser.add_argument("--beta-novo", type=float, default=0.55)
    args = parser.parse_args(argv)
    if args.seeds < 1 or not args.c_valores or any(
        not math.isfinite(c) or c < 0 for c in args.c_valores
    ):
        parser.error("seeds deve ser positivo e c-valores devem ser finitos e não negativos")
    caminho_cidade = RAIZ / args.cidade
    caminho_config = Path(args.config)
    cidade = carregar_cidade(caminho_cidade)
    params = carregar_params(caminho=caminho_config)
    if (
        not 2 <= args.beta_turno <= params.turnos_max
        or not math.isfinite(args.beta_novo)
        or args.beta_novo <= 0
    ):
        parser.error("beta-turno deve estar entre 2 e T_max e beta-novo deve ser finito e positivo")
    saida = RAIZ / args.saida
    executar_analise(
        cidade,
        params,
        seeds=args.seeds,
        valores_c=args.c_valores,
        turno_mudanca=args.beta_turno - 1,
        beta_novo=args.beta_novo,
        saida=saida,
    )
    nivel3_padrao = PREFEITOS["nivel3"](cidade, params)
    manifesto = {
        "cidade": str(caminho_cidade),
        "cidade_sha256": hashlib.sha256(caminho_cidade.read_bytes()).hexdigest(),
        "config": str(caminho_config),
        "config_sha256": hashlib.sha256(caminho_config.read_bytes()).hexdigest(),
        "seeds": list(range(args.seeds)),
        "valores_c": args.c_valores,
        "beta_turno": args.beta_turno,
        "beta_inicial": params.beta0,
        "beta_novo": args.beta_novo,
        "nivel3_turnos_aquecimento": nivel3_padrao.turnos_aquecimento,
        "nivel3_limiar_mudanca_regime": nivel3_padrao.regressor.limiar_mudanca_regime,
    }
    (saida / "manifesto.json").write_text(
        json.dumps(manifesto, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
