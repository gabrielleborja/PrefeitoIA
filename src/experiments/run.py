"""Experimentos e calibração: roda cada prefeito em várias seeds e salva os resultados em CSV.

Uso (experimentos):
    python -m src.experiments.run                      # 4 prefeitos x 30 seeds, cidade real
    python -m src.experiments.run --seeds 2            # rodada rápida para conferir
    python -m src.experiments.run --prefeitos reativo guloso --cidade data/cidade_teste.json

Gera dois arquivos na pasta de saída:
    episodios.csv  uma linha por prefeito x seed (resumo do episódio)
    turnos.csv     o histórico completo, uma linha por turno de cada episódio

O gasto_total soma gastos efetivos dos secretários, manutenção e construções.
As verbas alocadas continuam nas colunas verba_alimentacao e verba_saude.
"""

import argparse
import math
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.agents.prefeito_base import PrefeitoBase
from src.agents.prefeito_guloso import PrefeitoGuloso
from src.agents.prefeito_nivel3 import PrefeitoNivel3
from src.agents.prefeito_oraculo import PrefeitoOraculo
from src.agents.prefeito_reativo import PrefeitoReativo
from src.environment.ambiente import Ambiente
from src.environment.cidade import Cidade, carregar_cidade
from src.environment.params import CAMINHO_PADRAO, Params, carregar_params
from src.experiments.calibracao import (
    GRADE_CALIBRACAO_PADRAO,
    formatar_relatorio_calibracao,
    gerar_combinacoes_grade,
    interpretar_grade,
    interpretar_substituicoes,
    resumir_rodada_calibracao,
    salvar_params_yaml,
)
from src.experiments.cenarios import PrefeitoOraculoFixo, mudar_beta0
from src.experiments.metricas import registrar_metricas_turno

RAIZ = Path(__file__).resolve().parents[2]

PREFEITOS = {
    "reativo": PrefeitoReativo,
    "guloso": PrefeitoGuloso,
    "oraculo": PrefeitoOraculo,
    "nivel3": PrefeitoNivel3,
}


def rodar_episodio(
    cidade: Cidade,
    params: Params,
    nome_prefeito: str,
    seed: int,
    *,
    mudanca_beta0: tuple[int, float] | None = None,
    oraculo_fixo: bool = False,
    fabrica_prefeito: Callable[[Cidade, Params], PrefeitoBase] | None = None,
) -> tuple[dict, list[dict]]:
    """Roda um episódio inteiro e devolve (resumo do episódio e histórico por turno)"""
    if oraculo_fixo and nome_prefeito != "oraculo":
        raise ValueError("oraculo_fixo só pode ser usado com o prefeito oraculo")
    if oraculo_fixo and fabrica_prefeito is not None:
        raise ValueError("oraculo_fixo e fabrica_prefeito não podem ser combinados")
    if mudanca_beta0 is not None:
        turno_mudanca, beta_novo = mudanca_beta0
        if (
            not 1 <= turno_mudanca < params.turnos_max
            or not math.isfinite(beta_novo)
            or beta_novo <= 0
        ):
            raise ValueError("mudanca_beta0 exige turno interno válido e β₀ positivo")
    classe_prefeito = PrefeitoOraculoFixo if oraculo_fixo else PREFEITOS[nome_prefeito]
    prefeito = (
        fabrica_prefeito(cidade, params)
        if fabrica_prefeito is not None
        else classe_prefeito(cidade, params)
    )
    ambiente = Ambiente(cidade, params, prefeito, seed=seed)

    inicio = time.perf_counter()
    turnos = []
    while ambiente.fim is None:
        if mudanca_beta0 is not None and ambiente.estado.turno == mudanca_beta0[0]:
            mudar_beta0(ambiente.estado, mudanca_beta0[1])
        saldo_antes = float(ambiente.estado.saldo)
        resultado = ambiente.step()
        registro = ambiente.historico[-1]
        turnos.append({
            "prefeito": nome_prefeito,
            "seed": seed,
            **registro,
            "obra": _obra_texto(registro["obra"]),
            **registrar_metricas_turno(
                ambiente, resultado, saldo_antes, ambiente.estado.params
            ),
        })
    tempo_s = time.perf_counter() - inicio
    historico = ambiente.historico
    obras = [linha for linha in turnos if linha["obra"]]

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
        "gasto_total": sum(linha["gasto_total_turno"] for linha in turnos),
        "gasto_alimentacao": sum(linha["gasto_alimentacao"] for linha in turnos),
        "gasto_saude": sum(linha["gasto_saude"] for linha in turnos),
        "custo_manutencao": sum(linha["manutencao"] for linha in turnos),
        "custo_obras": sum(linha["custo_obra"] for linha in turnos),
        "desigualdade_fome_maxima": max(linha["desigualdade_fome"] for linha in turnos),
        "distancia_rotas": sum(linha["distancia_rotas"] for linha in turnos),
        "nos_expandidos_rotas": sum(linha["nos_expandidos_rotas"] for linha in turnos),
        "tempo_rotas_s": sum(linha["tempo_rotas_s"] for linha in turnos),
        "obras": len(obras),
        "ordem_obras": " | ".join(f"{linha['turno'] + 1}:{linha['obra']}" for linha in obras),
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

    return resumo, turnos


def _obra_texto(obra: tuple[str, str] | None) -> str:
    """ para caber numa coluna do csv"""
    return "" if obra is None else f"{obra[0]}:{obra[1]}"


def _resolver_caminho(caminho_str: str) -> Path:
    caminho = Path(caminho_str)
    return caminho if caminho.is_absolute() else (RAIZ / caminho)


def executar_rodada(
    cidade: Cidade,
    params: Params,
    *,
    seeds: int,
    nomes_prefeitos: list[str],
    silencioso: bool = False,
    prefixo_log: str = "",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Executa ``seeds`` episódios para cada prefeito listado no mesmo cenário inicial."""
    resumos: list[dict[str, Any]] = []
    turnos: list[dict[str, Any]] = []
    total = seeds * len(nomes_prefeitos)
    feitos = 0

    for seed in range(seeds):
        for nome in nomes_prefeitos:
            resumo, linhas = rodar_episodio(cidade, params, nome, seed)
            resumos.append(resumo)
            turnos.extend(linhas)
            feitos += 1
            if not silencioso:
                pref = f"{prefixo_log} " if prefixo_log else ""
                print(
                    f"{pref}[{feitos}/{total}] seed {seed:2d} | {nome:8s} | "
                    f"{resumo['fim']:10s} | {resumo['turnos']:2d} turnos | {resumo['tempo_s']:.1f}s"
                )
    return resumos, turnos


def _executar_modo_calibracao(
    cidade: Cidade,
    caminho_config: Path,
    *,
    seeds: int,
    nomes_prefeitos: list[str],
    saida: Path,
    substituicoes_fixas: dict[str, int | float],
    grade: dict[str, list[int | float]],
    caminho_salvar_melhor: Path | None,
) -> pd.DataFrame:
    combinacoes = gerar_combinacoes_grade(grade)
    n_comb = len(combinacoes)
    linhas_calibracao: list[dict[str, Any]] = []

    melhor_idx = 0
    melhor_score = float("-inf")
    melhor_params: Params | None = None
    melhores_resumos: list[dict[str, Any]] = []
    melhores_turnos: list[dict[str, Any]] = []

    for idx, var_grade in enumerate(combinacoes):
        ov_rodada = {**substituicoes_fixas, **var_grade}
        params_rodada = carregar_params(caminho=caminho_config, **ov_rodada)
        prefixo = f"(cfg {idx + 1}/{n_comb})" if n_comb > 1 else ""

        resumos_r, turnos_r = executar_rodada(
            cidade,
            params_rodada,
            seeds=seeds,
            nomes_prefeitos=nomes_prefeitos,
            silencioso=(n_comb > 1),
            prefixo_log=prefixo,
        )
        diag = resumir_rodada_calibracao(
            resumos_r,
            cidade,
            params_rodada,
            substituicoes=ov_rodada,
        )
        diag_com_id = {"config_id": idx, **diag}
        linhas_calibracao.append(diag_com_id)

        if n_comb > 1:
            print(f"\n=== Configuração {idx + 1}/{n_comb} ===")
        print(formatar_relatorio_calibracao(diag))

        if float(diag["score_calibracao"]) > melhor_score:
            melhor_score = float(diag["score_calibracao"])
            melhor_idx = idx
            melhor_params = params_rodada
            melhores_resumos = resumos_r
            melhores_turnos = turnos_r

    df_calibracao = pd.DataFrame(linhas_calibracao).sort_values(
        by=["cenario_equilibrado", "score_calibracao"],
        ascending=[False, False],
    )
    df_calibracao.to_csv(saida / "calibracao.csv", index=False)
    pd.DataFrame(melhores_resumos).to_csv(saida / "episodios.csv", index=False)
    pd.DataFrame(melhores_turnos).to_csv(saida / "turnos.csv", index=False)

    if n_comb > 1:
        print(
            f"\nMelhor configuração da varredura: config_id={melhor_idx} "
            f"(score={melhor_score:.3f})"
        )

    if caminho_salvar_melhor is not None and melhor_params is not None:
        salvar_params_yaml(melhor_params, caminho_salvar_melhor)
        print(f"Parâmetros da melhor rodada salvos em {caminho_salvar_melhor}")

    print(
        f"Salvo em {saida}/calibracao.csv, {saida}/episodios.csv e {saida}/turnos.csv"
    )
    return df_calibracao


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Roda os prefeitos em várias seeds ou executa calibração de parâmetros."
    )
    parser.add_argument("--seeds", type=int, default=30, help="quantidade de seeds (0 até N-1)")
    parser.add_argument("--cidade", default="data/cidade_real.json", help="JSON da cidade")
    parser.add_argument(
        "--config",
        default=None,
        help="YAML base de parâmetros (padrão: config/default.yaml)",
    )
    parser.add_argument(
        "--prefeitos", nargs="+", choices=list(PREFEITOS), default=list(PREFEITOS),
        help="quais prefeitos rodar",
    )
    parser.add_argument("--saida", default="resultados", help="pasta dos CSVs")
    parser.add_argument(
        "--param",
        nargs="+",
        default=None,
        metavar="CHAVE=VALOR",
        help="substitui parâmetros nesta rodada sem editar o YAML (ex.: beta0=0.31 custo_km=8)",
    )
    parser.add_argument(
        "--calibrar",
        action="store_true",
        help="ativa o modo de calibração (diagnóstico de equilíbrio e geração de calibracao.csv)",
    )
    parser.add_argument(
        "--grade",
        nargs="+",
        default=None,
        metavar="CHAVE=V1,V2",
        help="varredura de parâmetros no modo --calibrar (ex.: beta0=0.28,0.31 acoplamento_fome=1.5,1.8)",
    )
    parser.add_argument(
        "--grade-padrao",
        action="store_true",
        help="usa a grade padrão de calibração (beta0, acoplamento_fome, arrecadacao_base, base_obra)",
    )
    parser.add_argument(
        "--salvar-melhor",
        default=None,
        metavar="CAMINHO_YAML",
        help="salva os parâmetros da melhor configuração calibrada num arquivo YAML",
    )
    args = parser.parse_args(argv)

    if args.seeds < 1:
        raise ValueError(f"--seeds deve ser >= 1, recebeu {args.seeds}")

    caminho_cidade = _resolver_caminho(args.cidade)
    caminho_config = CAMINHO_PADRAO if args.config is None else _resolver_caminho(args.config)
    saida = _resolver_caminho(args.saida)
    saida.mkdir(parents=True, exist_ok=True)

    substituicoes_fixas = interpretar_substituicoes(args.param)
    grade_cli = interpretar_grade(args.grade)
    grade: dict[str, list[int | float]] = {}
    if args.grade_padrao:
        grade.update({k: list(v) for k, v in GRADE_CALIBRACAO_PADRAO.items()})
    grade.update(grade_cli)

    modo_calibracao = bool(args.calibrar or grade or args.salvar_melhor is not None)
    cidade = carregar_cidade(caminho_cidade)

    if modo_calibracao:
        caminho_salvar = (
            None if args.salvar_melhor is None else _resolver_caminho(args.salvar_melhor)
        )
        _executar_modo_calibracao(
            cidade,
            caminho_config,
            seeds=args.seeds,
            nomes_prefeitos=list(args.prefeitos),
            saida=saida,
            substituicoes_fixas=substituicoes_fixas,
            grade=grade,
            caminho_salvar_melhor=caminho_salvar,
        )
        return

    params = carregar_params(caminho=caminho_config, **substituicoes_fixas)
    resumos, turnos = executar_rodada(
        cidade,
        params,
        seeds=args.seeds,
        nomes_prefeitos=list(args.prefeitos),
    )

    pd.DataFrame(resumos).to_csv(saida / "episodios.csv", index=False)
    pd.DataFrame(turnos).to_csv(saida / "turnos.csv", index=False)
    print(f"Salvo em {saida}/episodios.csv e {saida}/turnos.csv")


if __name__ == "__main__":
    main()
