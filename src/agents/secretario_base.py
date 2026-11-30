from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import Generic, Self, TypeVar

import numpy as np

from src.environment.cidade import Cidade, ID_PREFEITURA
from src.environment.params import Params

from .propostas import (
    ALGORITMOS_BUSCA_VALIDOS,
    AlgoritmoBusca,
    ObservacaoBase,
    PropostaBase,
    ResultadoExecucaoBase,
)

TObs = TypeVar("TObs", bound=ObservacaoBase)
TProp = TypeVar("TProp", bound=PropostaBase)
TAloc = TypeVar("TAloc")
TExec = TypeVar("TExec", bound=ResultadoExecucaoBase)


class SecretarioBase(ABC, Generic[TObs, TProp, TAloc, TExec]):
    """
    Classe base dos secretários (Alimentação e Saúde).

    Ciclo por turno (conforme 'Ordem de um turno' na especificação):
      1-2. observar(obs)   -> registra a observação parcial e atualiza estimativas
      3.   propor()        -> calcula e retorna a proposta para o prefeito
      5.   executar(aloc)  -> monta rotas e executa ações dentro da verba recebida
    """

    def __init__(
        self,
        cidade: Cidade,
        params: Params,
        algoritmo_busca: AlgoritmoBusca = "astar",
    ) -> None:
        self.cidade: Cidade = cidade
        self.params: Params = params
        self._algoritmo_busca: AlgoritmoBusca = "astar"
        self.definir_algoritmo_busca(algoritmo_busca)

        self.ultima_observacao: TObs | None = None
        self.ultima_proposta: TProp | None = None
        self.ultimo_resultado: TExec | None = None

    @property
    def algoritmo_busca(self) -> AlgoritmoBusca:
        return self._algoritmo_busca

    def definir_algoritmo_busca(self, algoritmo: AlgoritmoBusca) -> None:
        """Define o algoritmo de busca escolhido na interface (bfs, ucs ou astar)."""
        if algoritmo not in ALGORITMOS_BUSCA_VALIDOS:
            raise ValueError(
                f"Algoritmo de busca inválido: {algoritmo!r}. "
                f"Use um de: {sorted(ALGORITMOS_BUSCA_VALIDOS)}."
            )
        self._algoritmo_busca = algoritmo

    # ------------------------------------------------------------------
    # Utilitários sobre o grafo de `Cidade`
    # ------------------------------------------------------------------

    def _indice_regiao(self, regiao: int | str) -> int:
        if isinstance(regiao, (int, np.integer)):
            idx = int(regiao)
            if not (0 <= idx < len(self.cidade.regioes)):
                raise IndexError(f"Índice de região inválido: {idx}")
            return idx
        return self.cidade.regioes.index(regiao)

    def bairros_da_regiao(self, regiao: int | str) -> list[str]:
        """Retorna os IDs dos bairros pertencentes à região informada."""
        idx_regiao = self._indice_regiao(regiao)
        indices = np.flatnonzero(self.cidade.regiao == idx_regiao)
        return [self.cidade.ids[int(i)] for i in indices]

    def origem_para_regiao(self, regiao: int | str, tem_instalacao: bool) -> str:
        """
        Retorna o nó de origem das rotas da região:
        o bairro mediana caso haja instalação (depósito/posto), ou a prefeitura.
        """
        if tem_instalacao:
            idx_regiao = self._indice_regiao(regiao)
            idx_bairro = int(self.cidade.mediana[idx_regiao])
            return self.cidade.ids[idx_bairro]
        return ID_PREFEITURA

    # ------------------------------------------------------------------
    # Ciclo de turno (Template Methods)
    # ------------------------------------------------------------------

    def observar(self, observacao: TObs) -> None:
        """Passos 1 e 2 do turno: recebe observação parcial e atualiza estado interno."""
        self.ultima_observacao = observacao
        self._atualizar_estado(observacao)

    def _atualizar_estado(self, observacao: TObs) -> None:
        """
        Hook opcional para atualização de estado interno/estimativas.
        Ex.: o Secretário da Saúde sobrescreve para atualizar I_hat_i.
        """
        return None

    def propor(self) -> TProp:
        """Passo 3 do turno: gera proposta com base na última observação."""
        if self.ultima_observacao is None:
            raise RuntimeError(
                "Não é possível gerar proposta antes de chamar observar()."
            )
        proposta = self._propor(self.ultima_observacao)
        self.ultima_proposta = proposta
        return proposta

    def executar(self, alocacao: TAloc) -> TExec:
        """Passo 5 do turno: executa ações com a verba alocada pelo prefeito."""
        if self.ultima_observacao is None:
            raise RuntimeError(
                "Não é possível executar antes de chamar observar()."
            )
        resultado = self._executar(alocacao, self.ultima_observacao)
        self.ultimo_resultado = resultado
        return resultado

    @abstractmethod
    def _propor(self, observacao: TObs) -> TProp:
        """Implementação específica da geração de proposta de cada secretário."""

    @abstractmethod
    def _executar(self, alocacao: TAloc, observacao: TObs) -> TExec:
        """Implementação específica da execução de cada secretário."""

    # ------------------------------------------------------------------
    # Ciclo de vida do episódio e clonagem para o Planejador
    # ------------------------------------------------------------------

    def resetar(self) -> None:
        """Reinicia o estado interno entre episódios/seeds."""
        self.ultima_observacao = None
        self.ultima_proposta = None
        self.ultimo_resultado = None
        self._resetar_estado_interno()

    def _resetar_estado_interno(self) -> None:
        # Para as subclasses limparem memória
        return None

    def clonar(
        self,
        nova_cidade: Cidade | None = None,
        novos_params: Params | None = None,
    ) -> Self:
        copia = copy.copy(self)
        if nova_cidade is not None:
            copia.cidade = nova_cidade
        if novos_params is not None:
            copia.params = novos_params
        copia.ultima_observacao = copy.deepcopy(self.ultima_observacao)
        copia.ultima_proposta = copy.deepcopy(self.ultima_proposta)
        copia.ultimo_resultado = copy.deepcopy(self.ultimo_resultado)
        copia._clonar_estado_interno(self)
        return copia

    def _clonar_estado_interno(self, origem: Self) -> None:
        # Hook para subclasses duplicarem coleções/arrays mutáveis próprios
        return None
