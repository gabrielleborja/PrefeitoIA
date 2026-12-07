# Hipóteses do Nível 3: inferência, choque e decisão

## Pergunta e método

A especificação pergunta quanto do desempenho do oráculo o Nível 3 recupera **ao
inferir o modelo** e em quantos turnos. A equivalência de vitórias, sozinha, não
separa o efeito da regressão do efeito do planejador. Por isso, os experimentos
abaixo mantêm seeds e estado inicial pareados e alteram apenas um componente por
vez. A simulação permanece determinística depois da inicialização.

```bash
python -m src.experiments.hipoteses_nivel3 --saida resultados/t30/hipoteses
```

O comando usa a cidade real, `config/default.yaml` (`β₀ = 0,35`, `c = 1,8`) e
gera `episodios.csv`, `turnos.csv`, `resumo.csv`, `pareado.csv`,
`sensibilidade.csv` e `manifesto.json` na pasta de saída. As seeds 30–59 são
usadas na ablação; as 30–39, na grade de choques e na comparação de decisões;
as 30–44, nas variações de mapa. O resumo pareado usa 10 mil reamostragens
bootstrap, com gerador fixo em 42, para diferenças contra o oráculo atualizado.
Esses intervalos descrevem somente a variabilidade das seeds usadas.

## 1. A regressão muda o desempenho?

Comparamos o Nível 3 atual a dois controles que preservam o mesmo planejador,
secretários e **um turno de aquecimento**, mas não atualizam os parâmetros:

- **Fixo inicial:** β₀ = 0,20, `c = 0,50`, α = 0,10, os palpites iniciais do Nível 3.
- **Fixo calibrado:** β₀ = 0,35, `c = 1,80`, α = 0,10. Este controle recebe os
  parâmetros iniciais reais por construção experimental; não representa um
  agente sob observabilidade parcial legítimo.

| Cenário, seeds 30–59 | Oráculo atualizado | Nível 3 | Fixo inicial | Fixo calibrado |
|---|---:|---:|---:|---:|
| Estável | 28/30 | 28/30 | 28/30 | 28/30 |
| β₀ de 0,35 para 0,55 antes do turno 6 | 25/30 | 25/30 | 25/30 | 25/30 |

Os três Níveis 3 tiveram **as mesmas ações, resultados por turno, vitórias,
infectados acumulados e gastos em todas as 60 seeds-cenário** (1.091 turnos do
Nível 3). A regressão efetivamente produziu estimativas diferentes: no segundo
turno estável, β̂₀ médio foi 0,351 no Nível 3 contra 0,200 no controle inicial,
e ĉ foi 1,776 contra 0,500. A diferença na informação disponível ao
planejador **não alterou a política escolhida nesses estados**. O parâmetro
estimado chegou ao simulador do planejador: na seed 30, no segundo turno, a
projeção de infectados após o passo escolhido foi 2.222 no Nível 3 e 1.206 no
controle inicial, embora a verba e a obra escolhidas fossem iguais. Portanto, o
teste não sustenta que a regressão causou a equivalência ao oráculo neste
recorte; tampouco prova que a regressão nunca será útil em outros estados.

## 2. O Nível 3 detecta e acompanha mudanças de β₀?

Testamos cinco intervenções, com 10 seeds pareadas em cada uma. O choque ocorre
antes da decisão do turno indicado. A notificação que permite ao Nível 3 inferir
o novo valor só chega no turno seguinte.

| Novo β₀ e turno | Detector acionado | Vitórias Nível 3 / oráculo atualizado |
|---|---:|---:|
| 0,55 no turno 4 | 0/10 | 8/10 / 8/10 |
| 0,55 no turno 6 | 0/10 | 9/10 / 9/10 |
| 0,55 no turno 10 | 10/10 | 10/10 / 10/10 |
| 0,25 no turno 6 | 0/10 | 10/10 / 10/10 |
| 0,75 no turno 6 | 10/10 | 0/10 / 0/10 |

Nos dois cenários com detecção, o sinal apareceu no primeiro turno em que o
agente poderia observar o efeito do choque. A qualidade da reestimação variou:
após o choque para 0,75 no turno 6, β̂₀ médio no turno 7 foi 0,736; após o
choque para 0,55 no turno 10, foi 0,400 no turno 11 e aproximou-se gradualmente
do valor real. Nas mudanças menores e precoces, o detector não acionou. Em
todos os cinco cenários, o Nível 3 e o controle calibrado congelado produziram
trajetórias idênticas; detectar o choque **não mudou o resultado da política**
nessa grade. O oráculo com β₀ antigo também teve as mesmas ações e resultados
que o atualizado nas 50 seeds-cenário.

## 3. β₀ altera a decisão no mesmo estado?

Para cada choque acima, comparamos o oráculo atualizado e o oráculo com β₀
antigo **sobre o mesmo estado real e a mesma observação dos secretários**, nos
quatro primeiros turnos após a intervenção. Foram 199 estados compartilhados;
em todos, obra, verba de alimentação e verbas regionais de saúde foram iguais.
Uma comparação de episódios isolada poderia confundir esse efeito com
trajetórias que se separam; esta comparação no mesmo estado elimina essa fonte
de diferença. Os custos previstos dos candidatos podem variar com β₀, mas a
ação selecionada não mudou nos estados examinados.

## 4. O resultado resiste a topologia e calibração diferentes?

Criamos duas variantes determinísticas da cidade real: uma adiciona as duas
arestas ausentes mais curtas entre bairros; outra retira as duas arestas mais
longas entre bairros cuja remoção mantém o grafo conectado. População, regiões
e posições permanecem iguais. Para cada topologia, testamos `c = 1,2` e
`c = 2,7`, com seeds 30–44.

| Topologia e `c` | Oráculo | Nível 3 | Fixo inicial |
|---|---:|---:|---:|
| Mais densa, 1,2 | 15/15 | 15/15 | 15/15 |
| Mais esparsa, 1,2 | 15/15 | 15/15 | 15/15 |
| Mais densa, 2,7 | 12/15 | 12/15 | 12/15 |
| Mais esparsa, 2,7 | 12/15 | 12/15 | 12/15 |

O Nível 3 e o fixo inicial continuaram com trajetórias idênticas nos 60
episódios dessa etapa (851 turnos do Nível 3). Os mapas são perturbações da
mesma cidade, não cidades independentes; este teste avalia robustez a pequenas
mudanças de topologia e a dois valores de `c`, sem estabelecer generalização
ampla.

## Conclusão e limite da proposta original

Nesta implementação e nos estados examinados, **a inferência estima parâmetros,
mas não altera as decisões finais do Nível 3**. Assim, a pergunta central da
especificação ainda não recebeu uma demonstração causal favorável: o agente
recupera o desempenho do oráculo, mas o experimento indica que o planejador e
as demais regras explicam esse desempenho mesmo sem regressão. O detector
reage a mudanças maiores ou tardias, mas isso também não trouxe ganho de
política nos cenários testados.

O passo investigativo seguinte é registrar, para cada decisão, o custo previsto
do melhor e do segundo melhor perfil e variar β₀ no mesmo estado para localizar
o ponto em que a escolha muda. A verificação da projeção acima afasta uma falha
de passagem dos parâmetros nesse estado; falta entender por que a escolha
permanece igual apesar da mudança na projeção.
