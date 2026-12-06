from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.environment.cidade import Cidade
from src.environment.instalacoes import custo_construcao, custo_manutencao_regiao
from src.environment.params import CAMINHO_PADRAO, Params, carregar_params

TIPOS_CAMPOS_PARAMS = {campo.name: campo.type for campo in fields(Params)}

# Grade enxuta das variáveis centrais do plano (β₀, c, verba e custo das obras)
GRADE_CALIBRACAO_PADRAO: dict[str, list[float]] = {
    "beta0": [0.33, 0.35, 0.37],
    "acoplamento_fome": [1.5, 1.8],
    "arrecadacao_base": [20000.0, 22000.0],
    "preco_med": [3.5, 4.0],
}


@dataclass(frozen=True)
class CriteriosCalibracao:
    """Faixas-alvo de equilíbrio do cenário padrão na especificação."""

    reativo_vitoria_min: float = 0.10
    reativo_vitoria_max: float = 0.65
    oraculo_vitoria_min: float = 0.80
    nivel3_vitoria_min: float = 0.65


def _converter_escalar_param(nome: str, texto: str) -> int | float:
    if nome not in TIPOS_CAMPOS_PARAMS:
        validos = ", ".join(sorted(TIPOS_CAMPOS_PARAMS))
        raise ValueError(f"Parâmetro desconhecido: {nome!r}. Válidos: {validos}")

    tipo = TIPOS_CAMPOS_PARAMS[nome]
    eh_int = tipo is int or tipo == "int"
    try:
        if eh_int:
            valor_f = float(texto)
            if not valor_f.is_integer():
                raise ValueError(f"Parâmetro inteiro {nome!r} recebeu float: {texto!r}")
            return int(valor_f)
        return float(texto)
    except ValueError as exc:
        raise ValueError(f"Valor inválido para {nome!r}: {texto!r}") from exc


def interpretar_substituicoes(pares: list[str] | tuple[str, ...] | None) -> dict[str, int | float]:
    """Converte argumentos ``chave=valor`` em dicionário tipado para ``Params``."""
    if not pares:
        return {}
    resultado: dict[str, int | float] = {}
    for item in pares:
        if "=" not in item:
            raise ValueError(
                f"Formato inválido em --param: {item!r}. Use chave=valor (ex.: beta0=0.30)."
            )
        chave, valor_str = item.split("=", 1)
        chave = chave.strip()
        valor_str = valor_str.strip()
        if not chave or not valor_str:
            raise ValueError(f"Formato inválido em --param: {item!r}. Use chave=valor.")
        resultado[chave] = _converter_escalar_param(chave, valor_str)
    return resultado


def interpretar_grade(pares: list[str] | tuple[str, ...] | None) -> dict[str, list[int | float]]:
    """Converte argumentos ``chave=v1,v2,...`` em grade de busca para calibração."""
    if not pares:
        return {}
    grade: dict[str, list[int | float]] = {}
    for item in pares:
        if "=" not in item:
            raise ValueError(
                f"Formato inválido em --grade: {item!r}. Use chave=v1,v2 (ex.: beta0=0.28,0.31)."
            )
        chave, valores_str = item.split("=", 1)
        chave = chave.strip()
        partes = [p.strip() for p in valores_str.split(",") if p.strip()]
        if not chave or not partes:
            raise ValueError(
                f"Lista vazia de valores em --grade: {item!r}. Use chave=v1,v2."
            )
        grade[chave] = [_converter_escalar_param(chave, p) for p in partes]
    return grade


def gerar_combinacoes_grade(
    grade: dict[str, list[int | float]] | None,
) -> list[dict[str, int | float]]:
    """Gera o produto cartesiano de uma grade de parâmetros."""
    if not grade:
        return [{}]
    chaves = list(grade.keys())
    listas = [grade[c] for c in chaves]
    return [dict(zip(chaves, prod, strict=True)) for prod in product(*listas)]


def verificar_economia_obras(cidade: Cidade, params: Params) -> dict[str, float | bool]:
    """Checa regras estruturais de obras e manutenção na cidade."""
    custos_obra = [
        custo_construcao(cidade, params, "deposito", idx)
        for idx in range(len(cidade.regioes))
    ]
    manutencoes = [
        custo_manutencao_regiao(cidade, params, "deposito", idx)
        for idx in range(len(cidade.regioes))
    ]
    menor_obra = float(min(custos_obra)) if custos_obra else 0.0
    soma_duas_menores = (
        float(sum(sorted(custos_obra)[:2])) if len(custos_obra) >= 2 else menor_obra
    )
    soma_todas_obras = float(sum(custos_obra) * 2.0)  # depósito + posto em cada região
    maior_manut = float(max(manutencoes)) if manutencoes else 0.0

    # Obra cara o bastante para não caber em todas as regiões no início
    nao_cabe_todas_inicio = float(params.saldo_inicial) < soma_todas_obras
    return {
        "menor_custo_obra": menor_obra,
        "soma_duas_menores_obras": soma_duas_menores,
        "soma_todas_obras": soma_todas_obras,
        "maior_manutencao_regiao": maior_manut,
        "obra_exige_poupar_turno": menor_obra > float(params.arrecadacao_base),
        "nao_cabe_todas_no_inicio": nao_cabe_todas_inicio,
    }


def resumir_rodada_calibracao(
    resumos_episodios: list[dict[str, Any]],
    cidade: Cidade,
    params: Params,
    *,
    substituicoes: dict[str, int | float] | None = None,
    criterios: CriteriosCalibracao | None = None,
) -> dict[str, Any]:
    """Agrega métricas por prefeito e calcula um score de qualidade de calibração."""
    crit = CriteriosCalibracao() if criterios is None else criterios
    df = pd.DataFrame(resumos_episodios)
    if df.empty:
        raise ValueError("resumos_episodios não pode ser vazio.")

    metricas_prefeitos: dict[str, dict[str, float]] = {}
    for nome_pref, grupo in df.groupby("prefeito"):
        fins = grupo["fim"].value_counts(normalize=True).to_dict()
        metricas_prefeitos[str(nome_pref)] = {
            "taxa_vitoria": float(grupo["venceu"].mean()),
            "turnos_medios": float(grupo["turnos"].mean()),
            "infectados_acumulados_medios": float(grupo["infectados_acumulados"].mean()),
            "fome_maxima_media": float(grupo["fome_maxima"].mean()),
            "saldo_final_medio": float(grupo["saldo_final"].mean()),
            "obras_medias": float(grupo["obras"].mean()),
            "taxa_fim_fome": float(fins.get("fome", 0.0)),
            "taxa_fim_infectados": float(fins.get("infectados", 0.0)),
            "taxa_fim_saldo": float(fins.get("saldo", 0.0)),
            "taxa_fim_tempo": float(fins.get("tempo", 0.0)),
        }

    vit_r = metricas_prefeitos.get("reativo", {}).get("taxa_vitoria")
    vit_g = metricas_prefeitos.get("guloso", {}).get("taxa_vitoria")
    vit_o = metricas_prefeitos.get("oraculo", {}).get("taxa_vitoria")
    vit_n3 = metricas_prefeitos.get("nivel3", {}).get("taxa_vitoria")

    inf_r = metricas_prefeitos.get("reativo", {}).get("infectados_acumulados_medios")
    inf_o = metricas_prefeitos.get("oraculo", {}).get("infectados_acumulados_medios")
    inf_n3 = metricas_prefeitos.get("nivel3", {}).get("infectados_acumulados_medios")

    reativo_na_faixa = (
        True
        if vit_r is None
        else (crit.reativo_vitoria_min <= vit_r <= crit.reativo_vitoria_max)
    )
    oraculo_na_faixa = True if vit_o is None else (vit_o >= crit.oraculo_vitoria_min)
    nivel3_na_faixa = True if vit_n3 is None else (vit_n3 >= crit.nivel3_vitoria_min)
    hierarquia_ok = True
    if vit_r is not None and vit_o is not None:
        hierarquia_ok = hierarquia_ok and (vit_o > vit_r)
    if vit_r is not None and vit_n3 is not None:
        hierarquia_ok = hierarquia_ok and (vit_n3 >= vit_r)
    if inf_r is not None and inf_o is not None:
        hierarquia_ok = hierarquia_ok and (inf_o < inf_r)

    eco_obras = verificar_economia_obras(cidade, params)
    equilibrado = (
        reativo_na_faixa
        and oraculo_na_faixa
        and nivel3_na_faixa
        and hierarquia_ok
        and bool(eco_obras["nao_cabe_todas_no_inicio"])
    )

    # Score contínuo para ordenar candidatos numa varredura (maior é melhor)
    alvo_reativo = 0.5 * (crit.reativo_vitoria_min + crit.reativo_vitoria_max)
    score = 0.0
    if vit_o is not None:
        score += 3.0 * vit_o
    if vit_n3 is not None:
        score += 2.0 * vit_n3
    if vit_r is not None:
        score -= 2.5 * abs(vit_r - alvo_reativo)
        if not reativo_na_faixa:
            score -= 1.5
    if vit_g is not None and vit_o is not None and vit_g > vit_o:
        score -= 0.5
    if vit_r is not None and vit_o is not None:
        score += 1.5 * max(0.0, vit_o - vit_r)
    if inf_r is not None and inf_n3 is not None and inf_r > 1.0:
        reducao_n3 = (inf_r - inf_n3) / inf_r
        score += 0.5 * max(-1.0, min(1.0, reducao_n3))
    if equilibrado:
        score += 2.0

    linha: dict[str, Any] = {}
    if substituicoes:
        for k, v in substituicoes.items():
            linha[f"param_{k}"] = v

    for pref in ("reativo", "guloso", "oraculo", "nivel3"):
        if pref not in metricas_prefeitos:
            continue
        m = metricas_prefeitos[pref]
        linha[f"{pref}_taxa_vitoria"] = m["taxa_vitoria"]
        linha[f"{pref}_turnos_medios"] = m["turnos_medios"]
        linha[f"{pref}_infectados_acum"] = m["infectados_acumulados_medios"]
        linha[f"{pref}_fome_maxima"] = m["fome_maxima_media"]
        linha[f"{pref}_saldo_final"] = m["saldo_final_medio"]
        linha[f"{pref}_obras_medias"] = m["obras_medias"]

    linha.update(eco_obras)
    linha["reativo_na_faixa"] = reativo_na_faixa
    linha["oraculo_na_faixa"] = oraculo_na_faixa
    linha["nivel3_na_faixa"] = nivel3_na_faixa
    linha["hierarquia_ok"] = hierarquia_ok
    linha["cenario_equilibrado"] = equilibrado
    linha["score_calibracao"] = round(float(score), 4)
    return linha


def formatar_relatorio_calibracao(resumo_calibracao: dict[str, Any]) -> str:
    """Formata um resumo legível no terminal para inspeção rodada a rodada."""
    linhas = ["--- Diagnóstico de Calibração ---"]
    chaves_param = [k for k in resumo_calibracao if k.startswith("param_")]
    if chaves_param:
        partes = [f"{k.removeprefix('param_')}={resumo_calibracao[k]}" for k in chaves_param]
        linhas.append("Parâmetros testados: " + ", ".join(partes))

    for pref in ("reativo", "guloso", "nivel3", "oraculo"):
        chave_v = f"{pref}_taxa_vitoria"
        if chave_v not in resumo_calibracao:
            continue
        vit = resumo_calibracao[chave_v] * 100.0
        turnos = resumo_calibracao[f"{pref}_turnos_medios"]
        inf = resumo_calibracao[f"{pref}_infectados_acum"]
        fome = resumo_calibracao[f"{pref}_fome_maxima"]
        obras = resumo_calibracao[f"{pref}_obras_medias"]
        linhas.append(
            f"  {pref:8s} | vitória: {vit:5.1f}% | turnos: {turnos:4.1f} | "
            f"inf_acum: {inf:8.1f} | fome_máx: {fome:.3f} | obras: {obras:.2f}"
        )

    status = "APROVADO (equilibrado)" if resumo_calibracao["cenario_equilibrado"] else "AJUSTAR"
    linhas.append(
        f"Status: {status} | score={resumo_calibracao['score_calibracao']:.3f} | "
        f"reativo_ok={resumo_calibracao['reativo_na_faixa']} | "
        f"oraculo_ok={resumo_calibracao['oraculo_na_faixa']} | "
        f"nivel3_ok={resumo_calibracao['nivel3_na_faixa']}"
    )
    return "\n".join(linhas)


def salvar_params_yaml(params: Params, caminho: Path = CAMINHO_PADRAO) -> None:
    """Salva uma instância de ``Params`` em arquivo YAML preservando a estrutura."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    dados = asdict(params)
    with open(caminho, "w", encoding="utf-8") as arq:
        yaml.safe_dump(dados, arq, sort_keys=False, allow_unicode=True)


def carregar_params_com_overrides(
    caminho: Path = CAMINHO_PADRAO,
    substituicoes: dict[str, int | float] | None = None,
) -> Params:
    """Carrega ``Params`` aplicando substituições tipadas."""
    ov = {} if substituicoes is None else substituicoes
    return carregar_params(caminho=caminho, **ov)
