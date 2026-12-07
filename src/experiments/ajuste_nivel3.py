"""Compara durações de aquecimento do Nível 3 nas mesmas seeds.

Uso:
    python -m src.experiments.ajuste_nivel3 --seeds 60
"""

import argparse
from dataclasses import replace
import math
from pathlib import Path

import pandas as pd

from src.agents.prefeito_nivel3 import PrefeitoNivel3
from src.environment.ambiente import Ambiente
from src.environment.cidade import Cidade, carregar_cidade
from src.environment.params import CAMINHO_PADRAO, Params, carregar_params
from src.experiments.cenarios import mudar_beta0
from src.experiments.run import RAIZ


def comparar_aquecimentos(
    cidade: Cidade,
    params: Params,
    *,
    inicio: int,
    seeds: int,
    aquecimentos: list[int],
    beta_turno: int,
    beta_novo: float,
) -> pd.DataFrame:
    """Repete estado inicial e choque para cada duração de aquecimento."""
    linhas = []
    for seed in range(inicio, inicio + seeds):
        for aquecimento in aquecimentos:
            for cenario in ("estavel", "mudanca_beta0"):
                prefeito = PrefeitoNivel3(
                    cidade, params, turnos_aquecimento=aquecimento
                )
                ambiente = Ambiente(cidade, params, prefeito, seed=seed)
                while ambiente.fim is None:
                    if cenario == "mudanca_beta0" and ambiente.estado.turno == beta_turno - 1:
                        mudar_beta0(ambiente.estado, beta_novo)
                    ambiente.step()

                historico = ambiente.historico
                linhas.append({
                    "seed": seed,
                    "aquecimento": aquecimento,
                    "cenario": cenario,
                    "c": params.acoplamento_fome,
                    "beta_inicial": params.beta0,
                    "beta_turno": beta_turno,
                    "beta_novo": beta_novo,
                    "fim": ambiente.fim,
                    "venceu": ambiente.fim == "vitoria",
                    "turnos": len(historico),
                    "infectados_acumulados": sum(
                        linha["infectados_reais"] for linha in historico
                    ),
                    "fome_maxima": max(linha["fome_media"] for linha in historico),
                    "mudanca_observada": (
                        cenario == "mudanca_beta0" and len(historico) >= beta_turno
                    ),
                    "deteccoes_regime": sum(
                        registro.mudanca_regime for registro in prefeito.historico_erros
                    ),
                })
    return pd.DataFrame(linhas)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compara aquecimento do Nível 3")
    parser.add_argument("--seeds", type=int, default=60)
    parser.add_argument("--inicio", type=int, default=0)
    parser.add_argument("--aquecimentos", type=int, nargs="+", default=[3, 1])
    parser.add_argument("--cidade", default="data/cidade_real.json")
    parser.add_argument("--config", default=str(CAMINHO_PADRAO))
    parser.add_argument("--c", type=float)
    parser.add_argument("--beta-turno", type=int, default=6)
    parser.add_argument("--beta-novo", type=float, default=0.55)
    parser.add_argument("--saida", default="resultados/t30/ajuste_nivel3.csv")
    args = parser.parse_args(argv)
    if args.seeds < 1 or args.inicio < 0 or not args.aquecimentos or min(args.aquecimentos) < 0:
        parser.error("seeds deve ser positivo, inicio e aquecimentos não negativos")

    cidade = carregar_cidade(RAIZ / args.cidade)
    params = carregar_params(caminho=args.config)
    if args.c is not None and (not math.isfinite(args.c) or args.c < 0):
        parser.error("c deve ser finito e não negativo")
    if args.c is not None:
        params = replace(params, acoplamento_fome=args.c)
    if not 2 <= args.beta_turno <= params.turnos_max:
        parser.error("beta-turno deve estar entre 2 e T_max")
    if not math.isfinite(args.beta_novo) or args.beta_novo <= 0:
        parser.error("beta-novo deve ser finito e positivo")

    linhas = comparar_aquecimentos(
        cidade, params, inicio=args.inicio, seeds=args.seeds,
        aquecimentos=args.aquecimentos, beta_turno=args.beta_turno,
        beta_novo=args.beta_novo,
    )
    saida = RAIZ / Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    linhas.to_csv(saida, index=False)
    print(linhas.groupby(["aquecimento", "cenario"]).venceu.agg(["sum", "count"]))
    print(f"Comparação salva em {saida}")


if __name__ == "__main__":
    main()
