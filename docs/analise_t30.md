# T30 — Análise dos prefeitos, cenários e buscas

## Recorte e reprodução

Resultados obtidos na cidade real (13 bairros, 4 regiões) com as seeds 0–29,
`config/default.yaml` calibrado (`β₀ = 0,35`, `c = 1,8`) e busca A* nas rotas dos
agentes. Cada prefeito recebeu o mesmo estado inicial para uma dada seed. A
simulação é determinística depois da inicialização.
O Nível 3 usa um turno de aquecimento antes de planejar; a configuração anterior
usava três. A comparação das duas configurações aparece abaixo.

```bash
python -m src.experiments.analise --seeds 30 --saida resultados/t30
```

O comando gera os CSVs auditáveis, um `manifesto.json` com as seeds, parâmetros
e hashes da cidade e configuração, e quatro gráficos HTML em `resultados/t30/`:
[vitórias](../resultados/t30/vitorias.html),
[acoplamento](../resultados/t30/acoplamento.html),
[mudança de β₀](../resultados/t30/mudanca_beta.html) e
[buscas](../resultados/t30/buscas.html). Essa pasta é ignorada pelo Git; execute
o comando para recriar os arquivos.

**Definições usadas:**

- Taxa de vitória: vitórias / 30. O intervalo de 95% usa a fórmula de Wilson.
- Turnos até erradicação: média apenas dos episódios vencedores.
- Infectados acumulados: soma dos infectados reais ao fim de cada turno até o
  encerramento do episódio. Episódios mais curtos acumulam menos turnos.
- Gasto total: gastos efetivos de alimentação e saúde, manutenção e construção.
  Verba alocada não é tratada como gasto.
- Regret: `Σ (I_agente,t − I_oráculo,t)` nos turnos que ambos os episódios
  observaram na mesma seed. O sinal pode ser negativo; o número de turnos
  comparados também é registrado. O fim antecipado limita a interpretação.
- Desigualdade de fome: maior menos menor fome regional, com fome regional
  ponderada pela população. “Região crítica” significa fome regional acima do
  limite de 40% enquanto a média da cidade ainda não o ultrapassou. É um proxy
  de disparidade, sem inferir intenção do agente.
- Intervalos das diferenças pareadas: bootstrap com 20.000 reamostragens das 30
  seeds, gerador fixo em 42. Expressam incerteza dentro deste conjunto de seeds.

## Cenário calibrado: quatro prefeitos × 30 seeds

| Prefeito | Vitórias | IC 95% | Derrotas por doença / fome / prazo | Turnos até vitória |
|---|---:|---:|---:|---:|
| Reativo | 13/30 (43,3%) | 27,4–60,8% | 15 / 1 / 1 | 24,4 |
| Guloso | 0/30 (0%) | 0–11,4% | 30 / 0 / 0 | — |
| Oráculo | 28/30 (93,3%) | 78,7–98,2% | 2 / 0 / 0 | 15,9 |
| Nível 3 | 29/30 (96,7%) | 83,3–99,4% | 1 / 0 / 0 | 15,7 |

| Prefeito | Infectados acumulados médios | Gasto total médio | Regret médio | Turnos comparados médios | Maior lacuna regional média |
|---|---:|---:|---:|---:|---:|
| Reativo | 36.961 | R$ 348.346 | +5.428 | 14,4 | 34,1 p.p. |
| Guloso | 42.486 | R$ 67.448 | +35.613 | 3,1 | 14,8 p.p. |
| Oráculo | 15.299 | R$ 307.949 | 0 | 16,0 | 20,3 p.p. |
| Nível 3 | 11.028 | R$ 298.034 | −2.719 | 15,4 | 21,5 p.p. |

O Nível 3 venceu uma seed a mais que o oráculo: venceram juntos em 28, o Nível 3
venceu sozinho em 1 e ambos perderam em 1. A diferença pareada de vitória foi
+3,3 pontos percentuais, com intervalo bootstrap de 0 a +10 pontos. O gasto do
Nível 3 foi R$ 9.915 menor em média, com intervalo de −R$ 17.736 a −R$ 2.696.
Seu regret médio de −2.719 tem intervalo de −6.112 a −610. A amostra sugere
melhor custo e menor carga de doença neste cenário, mas uma vitória de diferença
em 30 seeds não demonstra superioridade geral.

### Ajuste de aquecimento do Nível 3

Foram testadas, sem mudar o ambiente, configurações de 0, 1, 2 e 3 turnos de
aquecimento, diferentes horizontes e pesos do planejador, e um limiar menor de
detecção. O ganho mais consistente veio de planejar após **um** turno, quando o
regressor já fez sua primeira atualização. Com zero turnos, o agente planejava
com β₀ inicial de 0,20 e `c` inicial de 0,50; com três, mantinha a política
reativa mesmo depois de estimar bem os parâmetros no turno 2.

```bash
python -m src.experiments.ajuste_nivel3 --seeds 60
```

Esse comando compara as duas durações nas mesmas 60 seeds e salva os episódios
em `resultados/t30/ajuste_nivel3.csv` para inspeção por seed.

| Seeds | Cenário | Vitórias com 3 turnos | Vitórias com 1 turno |
|---|---|---:|---:|
| 0–29 | Estável | 28/30 | 29/30 |
| 0–29 | β₀ de 0,35 para 0,55 no turno 6 | 23/30 | 27/30 |
| 30–59 (validação) | Estável | 25/30 | 28/30 |
| 30–59 (validação) | Mesma mudança de β₀ | 24/30 | 25/30 |

Nos dois conjuntos, a configuração com um turno ganhou seeds que a anterior
perdia, sem novas derrotas nesses cenários: no total, 57 contra 53 vitórias no
cenário estável e 52 contra 47 sob a mudança de β₀. Na varredura estável de `c` com
seeds 0–29, as vitórias do Nível 3 passaram de 22 para 23 em `c = 2,7` e de
15 para 17 em `c = 3,6`; em `c = 0` e `0,9`, permaneceram 30/30.
Reduzir só o limiar de mudança de regime de 2,5 para 2,0 fez o detector
reconhecer o choque nas 30 seeds, mas não aumentou as vitórias. Por isso, esse
limiar não foi alterado no código do agente.

Na validação **30–59**, Nível 3 e oráculo venceram exatamente as mesmas seeds:
28/30 no cenário estável e 25/30 sob a mudança de β₀. O Nível 3 teve 13.190
infectados acumulados médios contra 13.460 do oráculo no cenário estável, e
18.579 contra 18.804 sob a mudança; os intervalos bootstrap pareados de 95%
para ambas as diferenças incluem zero. Gastou R$ 4.134 e R$ 3.592 a mais em
média, respectivamente, também com intervalos que incluem zero. Assim, a
vitória adicional e as diferenças de custo e doença observadas em 0–29 **não
comprovam que o Nível 3 seja melhor que o oráculo em geral**.

O guloso construiu **um depósito na região Verde no primeiro turno de todas as
30 seeds**, ao custo de R$ 44.000 de um saldo inicial de R$ 50.000. Perdeu os
30 episódios por doença, em 3,1 turnos em média. O registro mostra a sequência
obra–orçamento apertado–derrota, mas não isola causalmente a obra: seria preciso
comparar o mesmo agente com a construção desativada.

### Estimação e fome regional

O Nível 3 começou com erro absoluto médio de 0,150 em β₀ e 1,300 em `c` no
turno 1. No turno 2, após a primeira atualização, os erros caíram para 0,0011
e 0,0253; no turno 6 eram 0,0013 e 0,0279. Os erros por turno estão em
`erros_nivel3.csv`.

| Prefeito | Fome média Azul | Laranja | Verde | Vermelha | Seeds com alguma região crítica |
|---|---:|---:|---:|---:|---:|
| Reativo | 41,6% | 31,5% | 35,3% | 33,4% | 29/30 |
| Guloso | 19,8% | 18,5% | 20,0% | 18,4% | 1/30 |
| Oráculo | 9,2% | 9,0% | 9,7% | 8,7% | 2/30 |
| Nível 3 | 9,1% | 8,7% | 9,4% | 9,0% | 2/30 |

As médias acima incluem somente os turnos observados: as derrotas muito
precoces do guloso tornam sua fome média artificialmente baixa frente a
episódios mais longos. A série completa por seed e região está em
`fome_regioes.csv`; o turno e a ordem das obras estão em `obras.csv` e
`ordem_obras` de `episodios.csv`.

## Variação do acoplamento da fome ao contágio (`c`)

Foram repetidas as mesmas 30 seeds em cada valor; apenas `c` mudou.

| `c` | Reativo | Guloso | Oráculo | Nível 3 |
|---:|---:|---:|---:|---:|
| 0,0 | 30/30 | 0/30 | 30/30 | 30/30 |
| 0,9 | 29/30 | 0/30 | 30/30 | 30/30 |
| 1,8 | 13/30 | 0/30 | 28/30 | 29/30 |
| 2,7 | 0/30 | 0/30 | 23/30 | 23/30 |
| 3,6 | 0/30 | 0/30 | 17/30 | 17/30 |

| `c` | Fração média de turnos com região crítica: Reativo | Oráculo | Nível 3 |
|---:|---:|---:|---:|
| 0,0 | 36,0% | 0% | 0% |
| 0,9 | 46,2% | 0% | 0% |
| 1,8 | 61,0% | 3,3% | 1,7% |
| 2,7 | 48,8% | 5,3% | 10,0% |
| 3,6 | 35,2% | 7,9% | 15,8% |

O reativo perde capacidade de vencer entre os pontos amostrados `c = 0,9` e
`c = 1,8`; a grade não localiza um limiar exato. Oráculo e Nível 3 resistem
melhor, mas também pioram acima de `c = 1,8`. **Não apareceu um valor único em
que os agentes “deixam de sacrificar” regiões.** O reativo já apresenta o proxy
de região crítica em todas as 30 seeds com `c = 0`; sua fração cai nos maiores
valores de `c` porque os episódios terminam mais cedo, reduzindo os turnos em
que a fome pode ser observada. Os dados completos estão nos CSVs
`acoplamento_episodios.csv` e `acoplamento_turnos.csv`.
O Nível 3 melhorou em vitórias nos valores altos de `c`, mas passou mais turnos
com alguma região crítica que o oráculo; essa é uma troca importante ao avaliar
uma possível mudança futura da política.

## Mudança de β₀ no meio do episódio

β₀ real sobe de **0,35 para 0,55 antes do turno 6**. O oráculo padrão vê os
parâmetros reais atualizados no `ContextoTurnoPrefeito`; para testar a hipótese
de modelo desatualizado, `oraculo_fixo` usa o β₀ inicial apenas no planejamento.
O estado real do ambiente muda para todos os agentes. Todos os 30 episódios de
cada política chegaram ao turno da mudança.

| Política | Vitórias | Derrotas por doença / fome | Infectados acumulados médios | Regret médio vs oráculo atualizado |
|---|---:|---:|---:|---:|
| Oráculo atualizado | 27/30 | 3 / 0 | 17.088 | 0 |
| Oráculo com modelo fixo | 27/30 | 3 / 0 | 16.144 | +3 |
| Nível 3 | 27/30 | 3 / 0 | 17.046 | −4.016 |

O oráculo fixo **não piorou na taxa de vitória** nessa intervenção. Suas
alocações diferiram do oráculo atualizado em apenas um turno compartilhado de
uma seed; nenhuma causa final mudou. Assim, a hipótese de que manter β₀ antigo
prejudicaria o oráculo não foi confirmada nesse cenário e nessa grade.

O Nível 3 ainda não acompanha rapidamente a mudança: erro médio absoluto em
β₀ de 0,199 no turno 6, 0,205 no turno 9 e cerca de 0,15–0,17 nos turnos
17–24, entre os episódios ainda ativos. O sinal `mudanca_regime` não foi
ativado em nenhum dos 30 episódios. Apesar disso, planejar mais cedo elevou
suas vitórias sob o choque de 23/30 para 27/30. O resultado não comprova que
o agente tenha detectado a alteração; o detector continua sendo uma limitação.

## Busca no grafo da cidade

Dos **78 pares não ordenados de bairros**, 18 produziram caminhos diferentes.
Nesses 18 pares, BFS retornou sempre um caminho mais caro; UCS e A* retornaram
o mesmo custo mínimo. Os tempos são medianas de 20 execuções por par e
algoritmo, sujeitos a ruído por estarem na escala de microssegundos.
Os caminhos entre bairros podem passar pelo nó da prefeitura `P`.

| Algoritmo | Custo médio do caminho | Excesso médio vs UCS | Nós expandidos médios | Tempo mediano médio |
|---|---:|---:|---:|---:|
| BFS | 726,37 | +197,19 | 11,00 | 3 μs |
| UCS | 529,18 | 0 | 10,28 | 8 μs |
| A* | 529,18 | 0 | 4,50 | 6 μs |

A* expandiu cerca de **56% menos nós que UCS** nesses pares, preservando o
custo ótimo. BFS minimiza saltos, não a distância ponderada: de `R2` a `V4`,
por exemplo, seu caminho custa 627,98 contra 388,94 para UCS/A*. O CSV
`buscas_pares.csv` contém os caminhos, custos, nós e tempos de cada par.

## Limites da interpretação

Os testes adicionais que isolam a regressão, variam a mudança de β₀ e comparam
decisões no mesmo estado estão em [Hipóteses do Nível 3](hipoteses_nivel3.md).
Eles mostram que, nos cenários testados, parâmetros estimados diferentes não
alteraram as decisões do Nível 3; por isso, a equivalência ao oráculo não pode
ser atribuída causalmente à regressão.

- São 30 seeds de uma única cidade e um conjunto calibrado de parâmetros;
  resultados não garantem o mesmo ranking em outros mapas ou calibrações.
- O regret usa o prefixo comum dos episódios. Derrotas precoces reduzem o
  horizonte comparado; ele deve ser lido junto com vitória e duração.
- Médias de turnos tardios usam somente episódios sobreviventes. A queda da
  fração de regiões críticas em `c` alto não demonstra melhora na distribuição.
- A varredura de `c` é discreta, então apenas delimita faixas de transição.
- O ajuste de aquecimento foi escolhido pelos resultados de 0–29 e verificado
  nas seeds 30–59 da mesma cidade. A validação reduz a chance de ajuste ao
  primeiro conjunto, mas não substitui testes em outros mapas e calibrações.
- Tempos de busca na escala de microssegundos são exploratórios; custo do
  caminho e nós expandidos são as comparações mais estáveis.
