from dataclasses import dataclass
from typing import Literal

import numpy as np

from .cidade import Cidade
from .params import Params
from .state import CityState

TipoInstalacao = Literal["deposito", "posto"]
TIPOS_INSTALACAO: tuple[TipoInstalacao, ...] = ("deposito", "posto")

_TOL = 1e-9


@dataclass(frozen=True)
class ResultadoConstrucao:
    tipo: TipoInstalacao
    regiao: str
    indice_regiao: int
    bairro_mediana: str
    custo: float


def _validar_tipo(tipo: str) -> TipoInstalacao:
    if tipo not in TIPOS_INSTALACAO:
        raise ValueError(f"Tipo de instalação inválido: {tipo!r}. Use {TIPOS_INSTALACAO}.")
    return tipo  # type: ignore[return-value]


def _indice_e_nome_regiao(cidade: Cidade, regiao: str | int) -> tuple[int, str]:
    n_regioes = len(cidade.regioes)
    if isinstance(regiao, bool):
        raise ValueError(f"Identificador de região inválido: {regiao!r}")
    if isinstance(regiao, (int, np.integer)):
        idx = int(regiao)
        if not (0 <= idx < n_regioes):
            raise ValueError(f"Índice de região fora dos limites: {idx} (esperado 0..{n_regioes - 1})")
        return idx, str(cidade.regioes[idx])
    if isinstance(regiao, str):
        if regiao not in cidade.regioes:
            raise ValueError(f"Região desconhecida: {regiao!r}. Regiões válidas: {list(cidade.regioes)}")
        return list(cidade.regioes).index(regiao), regiao
    raise ValueError(f"Tipo inválido para região: {type(regiao).__name__}")


def populacao_regiao(cidade: Cidade, regiao: str | int) -> float:
    idx, _ = _indice_e_nome_regiao(cidade, regiao)
    return float(cidade.pop[cidade.regiao == idx].sum())


def custo_construcao(cidade: Cidade, params: Params, tipo: str, regiao: str | int) -> float:
    _validar_tipo(tipo)
    return float(params.base_obra + params.obra_por_hab * populacao_regiao(cidade, regiao))


def custo_manutencao_regiao(cidade: Cidade, params: Params, tipo: str, regiao: str | int) -> float:
    _validar_tipo(tipo)
    return float(params.base_manut + params.manut_por_hab * populacao_regiao(cidade, regiao))


def custo_manutencao_turno(state: CityState, cidade: Cidade) -> float:
    total = 0.0
    for tipo in TIPOS_INSTALACAO:
        for idx in np.flatnonzero(getattr(state, tipo)):
            total += custo_manutencao_regiao(cidade, state.params, tipo, int(idx))
    return float(total)


def _preparar_construcao(
    state: CityState, cidade: Cidade, tipo: str, regiao: str | int
) -> tuple[TipoInstalacao, int, str, float]:
    tipo_valido = _validar_tipo(tipo)
    idx, nome_reg = _indice_e_nome_regiao(cidade, regiao)
    if getattr(state, tipo_valido)[idx]:
        raise ValueError(f"Região {nome_reg!r} já possui {tipo_valido}.")

    custo = custo_construcao(cidade, state.params, tipo_valido, idx)
    if float(state.saldo) + _TOL < custo:
        raise ValueError(
            f"Saldo insuficiente para construir {tipo_valido} em {nome_reg!r}: "
            f"saldo={state.saldo:.2f}, custo={custo:.2f}."
        )
    return tipo_valido, idx, nome_reg, custo


def pode_construir(
    state: CityState, cidade: Cidade, tipo: str, regiao: str | int
) -> tuple[bool, str | None]:
    try:
        _preparar_construcao(state, cidade, tipo, regiao)
    except ValueError as exc:
        return False, str(exc)
    return True, None


def construir_instalacao(
    state: CityState,
    cidade: Cidade,
    tipo: str,
    regiao: str | int,
    *,
    debitar_saldo: bool = True,
) -> ResultadoConstrucao:
    tipo_valido, idx, nome_reg, custo = _preparar_construcao(state, cidade, tipo, regiao)
    getattr(state, tipo_valido)[idx] = True
    if debitar_saldo:
        state.saldo = max(0.0, float(state.saldo) - custo)

    return ResultadoConstrucao(
        tipo=tipo_valido,
        regiao=nome_reg,
        indice_regiao=idx,
        bairro_mediana=local_instalacao(cidade, idx),
        custo=custo,
    )


def opcoes_construcao_disponiveis(
    state: CityState, cidade: Cidade, *, apenas_com_saldo: bool = False
) -> list[tuple[TipoInstalacao, str, float]]:
    opcoes: list[tuple[TipoInstalacao, str, float]] = []
    for tipo in TIPOS_INSTALACAO:
        vetor = getattr(state, tipo)
        for idx, nome_reg in enumerate(cidade.regioes):
            if vetor[idx]:
                continue
            custo = custo_construcao(cidade, state.params, tipo, idx)
            if not apenas_com_saldo or float(state.saldo) + _TOL >= custo:
                opcoes.append((tipo, str(nome_reg), custo))
    return opcoes


def local_instalacao(cidade: Cidade, regiao: str | int) -> str:
    idx, _ = _indice_e_nome_regiao(cidade, regiao)
    return str(cidade.ids[int(cidade.mediana[idx])])


def duracao_seguranca_regiao(state: CityState, cidade: Cidade, regiao: str | int) -> int:
    idx, _ = _indice_e_nome_regiao(cidade, regiao)
    p = state.params
    return int(p.duracao_seguranca_dep if state.deposito[idx] else p.duracao_seguranca)


def regioes_com_instalacao(state: CityState, cidade: Cidade, tipo: str) -> frozenset[str]:
    tipo_valido = _validar_tipo(tipo)
    return frozenset(str(cidade.regioes[int(i)]) for i in np.flatnonzero(getattr(state, tipo_valido)))


def regioes_com_deposito(state: CityState, cidade: Cidade) -> frozenset[str]:
    return regioes_com_instalacao(state, cidade, "deposito")


def regioes_com_posto(state: CityState, cidade: Cidade) -> frozenset[str]:
    return regioes_com_instalacao(state, cidade, "posto")


def origens_postos_ativos(state: CityState, cidade: Cidade) -> list[int]:
    return [cidade.prefeitura] + [int(cidade.mediana[int(i)]) for i in np.flatnonzero(state.posto)]


def distancia_posto_mais_proximo(state: CityState, cidade: Cidade) -> np.ndarray:
    origens = origens_postos_ativos(state, cidade)
    return cidade.D[: cidade.n, origens].min(axis=1).astype(float)
