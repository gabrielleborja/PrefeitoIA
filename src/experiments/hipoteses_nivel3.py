"""Testa o papel da inferência e da mudança de regime no Nível 3.

Uso:
    python -m src.experiments.hipoteses_nivel3 --saida resultados/t30/hipoteses
"""

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from src.agents.prefeito_nivel3 import PrefeitoNivel3
from src.agents.prefeito_oraculo import PrefeitoOraculo
from src.algorithms.regressao import RegressorContagio
from src.environment.ambiente import Ambiente
from src.environment.cidade import Cidade, carregar_cidade, montar_cidade
from src.environment.params import CAMINHO_PADRAO, Params, carregar_params
from src.experiments.cenarios import PrefeitoOraculoFixo, mudar_beta0
from src.experiments.run import RAIZ, rodar_episodio


class RegressorCongelado(RegressorContagio):
    """Controle experimental: preserva os parâmetros, sem aprender das observações."""

    def __init__(self, cidade: Cidade, beta0: float, c: float, alpha: float):
        self.cidade_experimental = cidade
        super().__init__(
            cidade.A,
            beta0_inicial=beta0,
            acoplamento_fome_inicial=c,
            contagio_vizinhos_inicial=alpha,
        )

    def atualizar(self, **_: Any) -> None:
        return None

    def clonar(self) -> "RegressorCongelado":
        return RegressorCongelado(
            self.cidade_experimental,
            *self.parametros_estimados,
        )


def _prefeito_fixo(cidade: Cidade, params: Params, politica: str) -> PrefeitoNivel3:
    if politica == "fixo_inicial":
        valores = (0.2, 0.5, 0.1)
    elif politica == "fixo_calibrado":
        valores = (params.beta0, params.acoplamento_fome, params.contagio_vizinhos)
    else:
        raise ValueError(f"Política fixa desconhecida: {politica}")
    return PrefeitoNivel3(
        cidade, params, regressor=RegressorCongelado(cidade, *valores)
    )


def _executar(
    cidade: Cidade,
    params: Params,
    politica: str,
    seed: int,
    *,
    choque: tuple[int, float] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if politica in {"fixo_inicial", "fixo_calibrado"}:
        fabrica = lambda c, p: _prefeito_fixo(c, p, politica)
        nome, fixo = "nivel3", False
    elif politica in {"oraculo_atualizado", "oraculo_fixo"}:
        fabrica = None
        nome, fixo = "oraculo", politica == "oraculo_fixo"
    elif politica == "nivel3":
        fabrica = None
        nome, fixo = "nivel3", False
    else:
        raise ValueError(f"Política desconhecida: {politica}")
    resumo, turnos = rodar_episodio(
        cidade, params, nome, seed,
        mudanca_beta0=choque, oraculo_fixo=fixo, fabrica_prefeito=fabrica,
    )
    return {**resumo, "politica": politica}, [{**t, "politica": politica} for t in turnos]


def _rodada(
    cidade: Cidade,
    params: Params,
    *,
    experimento: str,
    cenario: str,
    seeds: range,
    politicas: tuple[str, ...],
    choque: tuple[int, float] | None = None,
    mapa: str = "real",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    episodios: list[dict[str, Any]] = []
    turnos: list[dict[str, Any]] = []
    for seed in seeds:
        for politica in politicas:
            resumo, linhas = _executar(cidade, params, politica, seed, choque=choque)
            identificacao = {
                "experimento": experimento,
                "cenario": cenario,
                "mapa": mapa,
                "beta0_base": params.beta0,
                "c_base": params.acoplamento_fome,
                "turno_choque": None if choque is None else choque[0] + 1,
                "beta0_novo": None if choque is None else choque[1],
            }
            episodios.append({**identificacao, **resumo})
            turnos.extend({**identificacao, **t} for t in linhas)
    return episodios, turnos


def _mesma_decisao(a: Any, b: Any) -> tuple[bool, float]:
    obra_a = None if a.obra is None else (a.obra.tipo, a.obra.regiao)
    obra_b = None if b.obra is None else (b.obra.tipo, b.obra.regiao)
    alim_a = a.alocacao_alimentacao
    alim_b = b.alocacao_alimentacao
    saude_a = a.alocacao_saude.verba_saude
    saude_b = b.alocacao_saude.verba_saude
    diffs = [abs(alim_a.verba_total - alim_b.verba_total)]
    diffs.extend(abs(saude_a - saude_b).tolist())
    if alim_a.reserva_regional is not None and alim_b.reserva_regional is not None:
        diffs.extend(abs(alim_a.reserva_regional - alim_b.reserva_regional).tolist())
    elif (alim_a.reserva_regional is None) != (alim_b.reserva_regional is None):
        return False, float("nan")
    maior = max(diffs)
    return obra_a == obra_b and maior <= 1e-6, maior


def testar_sensibilidade(
    cidade: Cidade,
    params: Params,
    *,
    seeds: range,
    choques: tuple[tuple[int, float], ...],
    turnos_apos_choque: int = 4,
) -> pd.DataFrame:
    """Compara duas decisões para cada estado real da mesma trajetória."""
    linhas = []
    for turno_choque, beta_novo in choques:
        for seed in seeds:
            agente_trajetoria = PrefeitoOraculo(cidade, params)
            ambiente = Ambiente(cidade, params, agente_trajetoria, seed=seed)
            while ambiente.fim is None:
                turno = ambiente.estado.turno
                if turno == turno_choque:
                    mudar_beta0(ambiente.estado, beta_novo)
                if turno_choque <= turno < turno_choque + turnos_apos_choque:
                    contexto = ambiente.observar()
                    agentes = (
                        PrefeitoOraculo(cidade, params),
                        PrefeitoOraculoFixo(cidade, params),
                    )
                    for agente in agentes:
                        agente.vincular_secretarios(
                            ambiente.sec_alim.clonar(), ambiente.sec_saude.clonar()
                        )
                    atual, antigo = (agente.decidir(contexto) for agente in agentes)
                    igual, diferenca = _mesma_decisao(atual, antigo)
                    linhas.append({
                        "seed": seed,
                        "turno": turno + 1,
                        "turno_choque": turno_choque + 1,
                        "beta0_base": params.beta0,
                        "beta0_novo": beta_novo,
                        "mesma_decisao": igual,
                        "diferenca_verba_maxima": diferenca,
                    })
                ambiente.step()
                if ambiente.estado.turno >= turno_choque + turnos_apos_choque:
                    break
    return pd.DataFrame(linhas)


def _variantes_mapa(cidade: Cidade) -> dict[str, Cidade]:
    """Duas perturbações determinísticas da topologia, sem mudar bairros/população."""
    grafo_denso = cidade.grafo.copy()
    ausentes = []
    for i, origem in enumerate(cidade.ids):
        for destino in cidade.ids[i + 1:]:
            if not grafo_denso.has_edge(origem, destino):
                pos_a = grafo_denso.nodes[origem]["pos"]
                pos_b = grafo_denso.nodes[destino]["pos"]
                distancia = math.dist(pos_a, pos_b)
                ausentes.append((distancia, origem, destino))
    for distancia, origem, destino in sorted(ausentes)[:2]:
        grafo_denso.add_edge(origem, destino, weight=distancia)

    grafo_esparso = cidade.grafo.copy()
    retiradas = 0
    for origem, destino, _ in sorted(
        grafo_esparso.edges(data=True),
        key=lambda aresta: (-aresta[2]["weight"], *sorted(aresta[:2])),
    ):
        if "P" in (origem, destino):
            continue
        dados = grafo_esparso.get_edge_data(origem, destino).copy()
        grafo_esparso.remove_edge(origem, destino)
        if not nx.is_connected(grafo_esparso):
            grafo_esparso.add_edge(origem, destino, **dados)
            continue
        retiradas += 1
        if retiradas == 2:
            break
    if not ausentes or not retiradas:
        raise ValueError("A cidade requer arestas alteráveis para testar topologias")
    return {
        "real": cidade,
        "denso": montar_cidade(grafo_denso),
        "esparso": montar_cidade(grafo_esparso),
    }


def _resumo_pareado(episodios: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    rng = np.random.default_rng(42)
    for (experimento, cenario, mapa), grupo in episodios.groupby(
        ["experimento", "cenario", "mapa"]
    ):
        referencia = grupo.loc[grupo.politica == "oraculo_atualizado"].set_index("seed")
        if referencia.empty:
            continue
        for politica, dados in grupo.groupby("politica"):
            if politica == "oraculo_atualizado":
                continue
            agente = dados.set_index("seed").loc[referencia.index]
            for metrica, coluna in (
                ("vitoria_pp", "venceu"),
                ("infectados_acumulados", "infectados_acumulados"),
                ("gasto_total", "gasto_total"),
            ):
                escala = 100 if metrica == "vitoria_pp" else 1
                delta = (
                    agente[coluna].astype(float) - referencia[coluna].astype(float)
                ).to_numpy() * escala
                indices = rng.integers(0, len(delta), size=(10_000, len(delta)))
                inferior, superior = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
                linhas.append({
                    "experimento": experimento, "cenario": cenario, "mapa": mapa,
                    "politica": politica, "metrica": metrica,
                    "media": float(delta.mean()),
                    "ic95_inferior": float(inferior),
                    "ic95_superior": float(superior),
                    "seeds": len(delta),
                })
    return pd.DataFrame(linhas)


def executar_hipoteses(
    cidade: Cidade,
    params: Params,
    *,
    inicio: int = 30,
    seeds: int = 30,
    seeds_choque: int = 10,
    seeds_mapa: int = 15,
) -> dict[str, pd.DataFrame]:
    """Executa controles, choques, sensibilidade e mapas com seeds pareadas."""
    politicas = ("oraculo_atualizado", "nivel3", "fixo_inicial", "fixo_calibrado")
    choques = ((3, 0.55), (5, 0.55), (9, 0.55), (5, 0.25), (5, 0.75))
    todos_episodios = []
    todos_turnos = []

    for cenario, choque in (("estavel", None), ("beta_0_55_t6", (5, 0.55))):
        episodios, turnos = _rodada(
            cidade, params, experimento="ablacao", cenario=cenario,
            seeds=range(inicio, inicio + seeds), politicas=politicas, choque=choque,
        )
        todos_episodios.extend(episodios)
        todos_turnos.extend(turnos)
        print(f"Ablação {cenario}: {len(episodios)} episódios", flush=True)

    for turno, beta in choques:
        cenario = f"beta_{beta:.2f}_t{turno + 1}"
        episodios, turnos = _rodada(
            cidade, params, experimento="choques", cenario=cenario,
            seeds=range(inicio, inicio + seeds_choque),
            politicas=("oraculo_atualizado", "oraculo_fixo", "nivel3", "fixo_calibrado"),
            choque=(turno, beta),
        )
        todos_episodios.extend(episodios)
        todos_turnos.extend(turnos)
        print(f"Choque {cenario}: {len(episodios)} episódios", flush=True)

    sensibilidade = testar_sensibilidade(
        cidade, params, seeds=range(inicio, inicio + seeds_choque), choques=choques
    )
    print(f"Sensibilidade: {len(sensibilidade)} estados compartilhados", flush=True)

    for nome_mapa, mapa in _variantes_mapa(cidade).items():
        if nome_mapa == "real":
            continue
        for c in (1.2, 2.7):
            cenario = f"c_{c:.1f}"
            episodios, turnos = _rodada(
                mapa, replace(params, acoplamento_fome=c),
                experimento="mapas", cenario=cenario,
                seeds=range(inicio, inicio + seeds_mapa),
                politicas=("oraculo_atualizado", "nivel3", "fixo_inicial"),
                mapa=nome_mapa,
            )
            todos_episodios.extend(episodios)
            todos_turnos.extend(turnos)
            print(f"Mapa {nome_mapa} {cenario}: {len(episodios)} episódios", flush=True)

    episodios = pd.DataFrame(todos_episodios)
    turnos = pd.DataFrame(todos_turnos)
    resumo = episodios.groupby(
        ["experimento", "cenario", "mapa", "politica"], as_index=False
    ).agg(
        seeds=("venceu", "size"), vitorias=("venceu", "sum"),
        infectados_medios=("infectados_acumulados", "mean"),
        gasto_medio=("gasto_total", "mean"),
    )
    pareado = _resumo_pareado(episodios)
    return {
        "episodios": episodios, "turnos": turnos,
        "resumo": resumo, "pareado": pareado,
        "sensibilidade": sensibilidade,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Testa hipóteses sobre inferência do Nível 3")
    parser.add_argument("--inicio", type=int, default=30)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--seeds-choque", type=int, default=10)
    parser.add_argument("--seeds-mapa", type=int, default=15)
    parser.add_argument("--cidade", default="data/cidade_real.json")
    parser.add_argument("--config", default=str(CAMINHO_PADRAO))
    parser.add_argument("--saida", default="resultados/t30/hipoteses")
    args = parser.parse_args(argv)
    if args.inicio < 0 or min(args.seeds, args.seeds_choque, args.seeds_mapa) < 1:
        parser.error("inicio deve ser não negativo e quantidades de seeds positivas")
    cidade = carregar_cidade(RAIZ / args.cidade)
    params = carregar_params(caminho=args.config)
    resultados = executar_hipoteses(
        cidade, params, inicio=args.inicio, seeds=args.seeds,
        seeds_choque=args.seeds_choque, seeds_mapa=args.seeds_mapa,
    )
    saida = Path(args.saida)
    if not saida.is_absolute():
        saida = RAIZ / saida
    saida.mkdir(parents=True, exist_ok=True)
    for nome, tabela in resultados.items():
        tabela.to_csv(saida / f"{nome}.csv", index=False)
    caminho_cidade = RAIZ / args.cidade
    caminho_config = Path(args.config)
    mapas = _variantes_mapa(cidade)
    (saida / "manifesto.json").write_text(
        json.dumps({
            "cidade": args.cidade, "config": args.config,
            "sha256_cidade": hashlib.sha256(caminho_cidade.read_bytes()).hexdigest(),
            "sha256_config": hashlib.sha256(caminho_config.read_bytes()).hexdigest(),
            "beta0_base": params.beta0,
            "acoplamento_fome_base": params.acoplamento_fome,
            "inicio": args.inicio, "seeds": args.seeds,
            "seeds_choque": args.seeds_choque, "seeds_mapa": args.seeds_mapa,
            "choques": [[4, 0.55], [6, 0.55], [10, 0.55], [6, 0.25], [6, 0.75]],
            "arestas_mapas": {
                nome: sorted(tuple(sorted((a, b))) for a, b in mapa.grafo.edges)
                for nome, mapa in mapas.items()
            },
        }, indent=2), encoding="utf-8"
    )
    print(resultados["resumo"].to_string(index=False))
    print(f"Resultados salvos em {saida}")


if __name__ == "__main__":
    main()
