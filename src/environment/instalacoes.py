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


def custo_manutencao_turno(estado: CityState, cidade: Cidade) -> float:
    total = 0.0
    for tipo in TIPOS_INSTALACAO:
        for idx in np.flatnonzero(getattr(estado, tipo)):
            total += custo_manutencao_regiao(cidade, estado.params, tipo, int(idx))
    return float(total)


def _preparar_construcao(
    estado: CityState, cidade: Cidade, tipo: str, regiao: str | int
) -> tuple[TipoInstalacao, int, str, float]:
    tipo_valido = _validar_tipo(tipo)
    idx, nome_reg = _indice_e_nome_regiao(cidade, regiao)
    if getattr(estado, tipo_valido)[idx]:
        raise ValueError(f"Região {nome_reg!r} já possui {tipo_valido}.")

    custo = custo_construcao(cidade, estado.params, tipo_valido, idx)
    if float(estado.saldo) + _TOL < custo:
        raise ValueError(
            f"Saldo insuficiente para construir {tipo_valido} em {nome_reg!r}: "
            f"saldo={estado.saldo:.2f}, custo={custo:.2f}."
        )
    return tipo_valido, idx, nome_reg, custo


def pode_construir(
    estado: CityState, cidade: Cidade, tipo: str, regiao: str | int
) -> tuple[bool, str | None]:
    try:
        _preparar_construcao(estado, cidade, tipo, regiao)
    except ValueError as exc:
        return False, str(exc)
    return True, None


def construir(
    estado: CityState,
    cidade: Cidade,
    tipo: str,
    regiao: str | int,
    *,
    debitar_saldo: bool = True,
) -> ResultadoConstrucao:
    tipo_valido, idx, nome_reg, custo = _preparar_construcao(estado, cidade, tipo, regiao)
    getattr(estado, tipo_valido)[idx] = True
    if debitar_saldo:
        estado.saldo = max(0.0, float(estado.saldo) - custo)

    return ResultadoConstrucao(
        tipo=tipo_valido,
        regiao=nome_reg,
        indice_regiao=idx,
        bairro_mediana=local_instalacao(cidade, idx),
        custo=custo,
    )


def opcoes_construcao_disponiveis(
    estado: CityState, cidade: Cidade, *, apenas_com_saldo: bool = False
) -> list[tuple[TipoInstalacao, str, float]]:
    opcoes: list[tuple[TipoInstalacao, str, float]] = []
    for tipo in TIPOS_INSTALACAO:
        vetor = getattr(estado, tipo)
        for idx, nome_reg in enumerate(cidade.regioes):
            if vetor[idx]:
                continue
            custo = custo_construcao(cidade, estado.params, tipo, idx)
            if not apenas_com_saldo or float(estado.saldo) + _TOL >= custo:
                opcoes.append((tipo, str(nome_reg), custo))
    return opcoes


def local_instalacao(cidade: Cidade, regiao: str | int) -> str:
    idx, _ = _indice_e_nome_regiao(cidade, regiao)
    return str(cidade.ids[int(cidade.mediana[idx])])


def duracao_seguranca_regiao(estado: CityState, cidade: Cidade, regiao: str | int) -> int:
    idx, _ = _indice_e_nome_regiao(cidade, regiao)
    p = estado.params
    return int(p.duracao_seguranca_dep if estado.deposito[idx] else p.duracao_seguranca)


def regioes_com_instalacao(estado: CityState, cidade: Cidade, tipo: str) -> frozenset[str]:
    tipo_valido = _validar_tipo(tipo)
    return frozenset(str(cidade.regioes[int(i)]) for i in np.flatnonzero(getattr(estado, tipo_valido)))


def regioes_com_deposito(estado: CityState, cidade: Cidade) -> frozenset[str]:
    return regioes_com_instalacao(estado, cidade, "deposito")


def regioes_com_posto(estado: CityState, cidade: Cidade) -> frozenset[str]:
    return regioes_com_instalacao(estado, cidade, "posto")


# Alias temporário de compatibilidade até a branch da P4 atualizar test_economia.py.
construir_instalacao = construir
