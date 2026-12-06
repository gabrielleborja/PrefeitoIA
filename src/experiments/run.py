"""Experimentos: roda cada prefeito em várias seeds e salva os resultados em CSV.

Uso:
    python -m src.experiments.run                      # 4 prefeitos x 30 seeds, cidade real
    python -m src.experiments.run --seeds 2            # rodada rápida para conferir
    python -m src.experiments.run --prefeitos reativo guloso --cidade data/cidade_teste.json

Gera dois arquivos na pasta de saída:
    episodios.csv  uma linha por prefeito x seed (resumo do episódio)
    turnos.csv     o histórico completo, uma linha por turno de cada episódio
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from src.agents.prefeito_guloso import PrefeitoGuloso
from src.agents.prefeito_nivel3 import PrefeitoNivel3
from src.agents.prefeito_oraculo import PrefeitoOraculo
from src.agents.prefeito_reativo import PrefeitoReativo
from src.environment.ambiente import Ambiente
from src.environment.cidade import Cidade, carregar_cidade
from src.environment.params import Params, carregar_params

RAIZ = Path(__file__).resolve().parents[2]

PREFEITOS = {
    "reativo": PrefeitoReativo,
    "guloso": PrefeitoGuloso,
    "oraculo": PrefeitoOraculo,
    "nivel3": PrefeitoNivel3,
}


def rodar_episodio(
    cidade: Cidade, params: Params, nome_prefeito: str, seed: int
) -> tuple[dict, list[dict]]:
    """Roda um episódio inteiro e devolve (resumo do episódio e histórico por turno)"""
    prefeito = PREFEITOS[nome_prefeito](cidade, params)
    ambiente = Ambiente(cidade, params, prefeito, seed=seed)

    inicio = time.perf_counter()
    historico = ambiente.rodar()
    tempo_s = time.perf_counter() - inicio

    resumo = {
        "prefeito": nome_prefeito,
        "seed": seed,
        "fim": ambiente.fim,
        "venceu": ambiente.fim == "vitoria",
        "turnos": len(historico),
        "infectados_acumulados": sum(h["infectados_reais"] for h in historico),
        "infectados_finais": historico[-1]["infectados_reais"],
        "fome_maxima": max(h["fome_media"] for h in historico),
        "saldo_final": historico[-1]["saldo"],
        "gasto_total": sum(h["verba_alimentacao"] + h["verba_saude"] for h in historico),
        "obras": sum(h["obra"] is not None for h in historico),
        "tempo_s": tempo_s,
        "beta0_est": None,
        "acoplamento_fome_est": None,
        "contagio_vizinhos_est": None,
    }
    erros = getattr(prefeito, "historico_erros", ())
    if erros:
        ultimo = erros[-1]
        resumo["beta0_est"] = ultimo.beta0_est
        resumo["acoplamento_fome_est"] = ultimo.acoplamento_fome_est
        resumo["contagio_vizinhos_est"] = ultimo.contagio_vizinhos_est

    turnos = [
        {"prefeito": nome_prefeito, "seed": seed, **h, "obra": _obra_texto(h["obra"])}
        for h in historico
    ]
    return resumo, turnos


def _obra_texto(obra: tuple[str, str] | None) -> str:
    """ para caber numa coluna do csv"""
    return "" if obra is None else f"{obra[0]}:{obra[1]}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Roda os prefeitos em várias seeds.")
    parser.add_argument("--seeds", type=int, default=30, help="quantidade de seeds (0 até N-1)")
    parser.add_argument("--cidade", default="data/cidade_real.json", help="JSON da cidade")
    parser.add_argument(
        "--prefeitos", nargs="+", choices=list(PREFEITOS), default=list(PREFEITOS),
        help="quais prefeitos rodar",
    )
    parser.add_argument("--saida", default="resultados", help="pasta dos CSVs")
    args = parser.parse_args(argv)

    cidade = carregar_cidade(RAIZ / args.cidade)
    params = carregar_params()
    saida = RAIZ / args.saida
    saida.mkdir(parents=True, exist_ok=True)

    resumos: list[dict] = []
    turnos: list[dict] = []
    total = args.seeds * len(args.prefeitos)
    feitos = 0

    # em cada seed todos os prefeitos jogam o mesmo cenário inicial
    for seed in range(args.seeds):
        for nome in args.prefeitos:
            resumo, linhas = rodar_episodio(cidade, params, nome, seed)
            resumos.append(resumo)
            turnos.extend(linhas)
            feitos += 1
            print(
                f"[{feitos}/{total}] seed {seed:2d} | {nome:8s} | "
                f"{resumo['fim']:10s} | {resumo['turnos']:2d} turnos | {resumo['tempo_s']:.1f}s"
            )

    pd.DataFrame(resumos).to_csv(saida / "episodios.csv", index=False)
    pd.DataFrame(turnos).to_csv(saida / "turnos.csv", index=False)
    print(f"Salvo em {saida}/episodios.csv e {saida}/turnos.csv")


if __name__ == "__main__":
    main()