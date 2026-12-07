# Prefeito IA

**Disciplina:** Introdução à Inteligência Artificial  
**Semestre:** 2026.2  
**Professor:** André Fonseca
**Turma:** [T0X]

## Integrantes do Grupo
* Gabrielle de Vasconcelos Borja 20230035757
* Matheus Vinícius Silva Freire de Castro 20240032730
* Theo Henrique da Silva Borges 20240027641
* Victor Aguiar Gomes 20230035372

## Descrição do Projeto
[Descreva aqui em 1 ou 2 parágrafos a proposta do projeto e as tecnologias utilizadas para seu desenvolvimento]

## Como Funciona
 
### Os agentes
 
| Agente | O que faz |
|---|---|
| Secretário da Saúde | Estima os infectados a partir dos casos notificados, pede verba por região e distribui as doses |
| Secretário da Alimentação | Escolhe os bairros, calcula as cestas e monta a rota de entrega com custo mínimo |
| Prefeito reativo | Atende primeiro o mínimo da fome e manda o resto para a saúde, sem planejar |
| Prefeito guloso | Igual ao reativo, mas constrói a obra com menor tempo de retorno do investimento (*payback*) |
| Prefeito oráculo | Conhece os parâmetros reais e simula o futuro em cópias do ambiente antes de decidir; serve de referência |
| Prefeito nível 3 | Planeja como o oráculo, mas estima por regressão os parâmetros da doença que não conhece |
 
### Um turno
 
1. Os secretários observam a cidade, atualizam as estimativas e enviam as propostas.
2. O prefeito divide a verba e decide se constrói alguma obra.
3. Os secretários executam: entregam as cestas e aplicam as doses.
4. A cidade evolui: contágio, cura, fim da imunidade, fome e economia (arrecadação cai com o caos).
5. O ambiente verifica vitória ou derrota e registra o turno no histórico.
 
Os parâmetros do jogo (contágio, preços, limites de derrota, número de turnos) ficam em `config/default.yaml`.
 
## Guia de Instalação e Execução
 
### 1. Instalação das Dependências
 
É preciso ter o **Python 3.10 ou superior**. Clone o repositório e instale as bibliotecas do `requirements.txt`:
 
```bash
# Clone o repositório
git clone https://github.com/gabrielleborja/PrefeitoIA.git
 
# Entre na pasta do projeto
cd PrefeitoIA
 
# Instale as dependências
pip install -r requirements.txt
```
 
### 2. Como Executar
 
Todos os comandos são rodados a partir da raiz do projeto.
 
**Testes automáticos**
 
```bash
pytest
```
 
**Experimentos:** roda os quatro prefeitos em várias seeds e salva os resultados em CSV.
 
```bash
# Rodada completa: 4 prefeitos x 30 seeds na cidade real (3 a 4 minutos)
python -m src.experiments.run
 
# Rodada rápida, para conferir
python -m src.experiments.run --seeds 2
 
# Escolhendo prefeitos e cidade
python -m src.experiments.run --prefeitos reativo guloso --cidade data/cidade_teste.json
```
 
Os resultados ficam na pasta `resultados/`:
 
* `episodios.csv`: uma linha por prefeito e seed, com o motivo do fim, se venceu, infectados acumulados, fome máxima, saldo final, gastos efetivos, obras e, para o nível 3, os parâmetros estimados.
* `turnos.csv`: uma linha por turno, com fome por região, gastos efetivos, manutenção, custo das obras, rotas e erros de estimação do nível 3.

`gasto_total` inclui alimentação, saúde, manutenção e construções. `verba_alimentacao` e `verba_saude` registram os valores alocados pelo prefeito, que podem ser maiores que os gastos efetivos.

**Análises da T30:** compara os quatro prefeitos nas mesmas seeds, calcula regret
contra o oráculo, varia o acoplamento da fome ao contágio, altera β₀ no meio do
episódio e compara BFS, UCS e A* nos pares de bairros com caminhos diferentes.

```bash
python -m src.experiments.analise --seeds 30 --saida resultados/t30
```

O script salva as tabelas de episódios, turnos, regret, fome regional, obras,
erros do nível 3, varredura de `c`, mudança de β₀ e buscas na pasta escolhida,
além de quatro gráficos HTML e um `manifesto.json` com parâmetros e hashes das entradas.
O regret é a soma assinada de infectados do agente menos infectados do oráculo
apenas nos turnos observados por ambos; resultados negativos são possíveis.
No experimento de β₀ há dois oráculos: o padrão recebe o parâmetro real
atualizado e a variante `oraculo_fixo` continua planejando com o valor inicial.
Uma "região crítica" é uma região acima do limite de fome enquanto a média da
cidade permanece dentro dele. É um indicador de disparidade, não de intenção.
Os resultados e limites de interpretação da rodada com 30 seeds estão em
[`docs/analise_t30.md`](docs/analise_t30.md).
O Nível 3 usa um turno de aquecimento antes de planejar. Para comparar com a
configuração anterior de três turnos nas mesmas seeds, execute
`python -m src.experiments.ajuste_nivel3 --seeds 60`.
 
Para ver quantas vezes cada prefeito terminou de cada jeito:
 
```bash
python -c "import pandas as pd; e = pd.read_csv('resultados/episodios.csv'); print(pd.crosstab(e['prefeito'], e['fim']))"
```

**Interface**:

## Estrutura dos Arquivos
 
* `src/environment/`: o ambiente. Estado da cidade, dinâmica da doença e da fome, notificação, instalações, economia e o loop do turno (`ambiente.py`).
* `src/agents/`: os secretários, os quatro prefeitos e o planejador usado pelo oráculo e pelo nível 3.
* `src/algorithms/`: busca em grafos (BFS, UCS, A\*), rotas de entrega e a regressão do nível 3.
* `src/experiments/`: o script de experimentos (`run.py`).
* `config/`: parâmetros do jogo (`default.yaml`).
* `data/`: as cidades em JSON. `cidade_real.json` é a cidade do jogo; `cidade_teste.json` é uma cidade de 3 bairros usada nos testes.
* `tests/`: testes automáticos (pytest).
* `notebooks/`: análises dos experimentos.
* `assets/`: imagens e gráficos de resultados.


## Estrutura dos Arquivos

[Descreva brevemente a organização das pastas]

  * `src/`: Código-fonte da aplicação ou scripts de processamento.
  * `notebooks/`: Análises exploratórias, testes e prototipagem.
  * `data/`: Datasets utilizados (se o tamanho permitir o upload).
  * `assets/`: Imagens, logos ou gráficos de resultados.

## Resultados e Demonstração

### Interface:
![interface](images/Interface.png)

Interface Web do Projeto
<!-- [Adicione prints da aplicação em execução ou gráficos com os resultados do modelo/agente. Se for uma aplicação Web, coloque um print da interface.] -->

### Aplicação em execução:
Abaixo estão anexadas imagens de um dos testes em execução, onde a configuração escolhida foi:
- **Prefeito:** Oráculo
- **Prioridade de saúde:** Mais infectados
- **Seed:** 0
- **Algoritmo de Busca:** A*

![execucao1](images/execucao01.png)
Acima, notamos que o prefeito está com dificuldades para lidar com a fome. Mas note que abaixo:

![execucao2](images/execucao02.png)
O prefeito está quase erradicando a doença na cidade, no mesmo turno em que passa dificuldades com a fome.

## Referências

* **Dados:** O projeto não utiliza dataset externo; os cenários são simulados sobre o grafo sintético próprio definido em `data/cidade_real.json` e parametrizado em `config/default.yaml`.
* **Agentes Inteligentes e Busca em Grafos (BFS, UCS e A\*):** RUSSELL, Stuart; NORVIG, Peter. *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson, 2020.
* **Modelagem Epidemiológica Compartimental (SIRS):** KERMACK, W. O.; MCKENDRICK, A. G. *A Contribution to the Mathematical Theory of Epidemics*. Proceedings of the Royal Society of London A, 1927.
* **Estimação Online com Fator de Esquecimento (Mínimos Quadrados Ponderados / RLS):** LJUNG, Lennart. *System Identification: Theory for the User* (2nd ed.). Prentice Hall, 1999.
* **Estatística Experimental (Intervalo de Wilson e Bootstrap):** WILSON, E. B. *Probable Inference, the Law of Succession, and Statistical Inference*. JASA, 1927; EFRON, B. *Bootstrap Methods: Another Look at the Jackknife*. Annals of Statistics, 1979.
* **Documentações das bibliotecas utilizadas:**
  * [NetworkX](https://networkx.org/documentation/stable/) — modelagem do grafo da cidade
  * [NumPy](https://numpy.org/doc/) — simulação numérica e regressão
  * [Pandas](https://pandas.pydata.org/docs/) — consolidação e análise dos experimentos
  * [Streamlit](https://docs.streamlit.io/) — interface interativa da simulação
  * [Plotly](https://plotly.com/python/) — visualização do mapa e dos gráficos
  * [pytest](https://docs.pytest.org/) — suíte de testes automatizados
