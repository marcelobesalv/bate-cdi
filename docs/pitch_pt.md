# Pitch do projeto (para a conversa com o professor)

## Em uma frase

Vamos treinar redes neurais (MLP, LSTM e CNN 1D) para prever quais ações da B3 vão superar
a mediana do mercado no mês seguinte, comparar com regressão logística e gradient boosting,
e testar se o melhor modelo vira uma estratégia capaz de bater o CDI no fundo fictício da
nossa liga de finanças quantitativas.

## Ponto de partida (combinado com o professor)

Replicamos o modelo do artigo "Stock Price Prediction with PyTorch" (LSTM e GRU prevendo
o preço de amanhã de uma ação) em PETR4. O gráfico parece perfeito, mas o modelo perde
para a previsão mais simples possível, "amanhã = hoje" (erro de R$ 1,04 da LSTM e R$ 0,79
da GRU contra R$ 0,74), acerta a direção do movimento em só 49-50% dos dias e, quando
prevê retorno em vez de preço, não tem nenhum poder de previsão. Cada problema encontrado
virou uma decisão do projeto: prever retorno, não preço; horizonte de um mês; 100 ações
em vez de uma; desempenho relativo à mediana; e comparação com modelos simples.

## Versão de 1 minuto

- **Tarefa:** classificação binária. Para cada ação, a cada semana: o retorno dela nos
  próximos 21 pregões vai ficar acima da mediana das 100 ações mais líquidas da B3?
- **Dados:** séries históricas oficiais da B3 (COTAHIST), 2010 a 2026, cerca de 77 mil
  amostras. Ajustamos desdobramentos e trocas de ticker, e o universo é montado só com
  informação disponível em cada data (inclui empresas que saíram da bolsa, então não há
  viés de sobrevivência).
- **Modelos:** três sinais clássicos (momentum, reversão, baixa volatilidade), regressão
  logística e gradient boosting como referência; depois MLP nas mesmas 16 variáveis e
  LSTM / CNN 1D lendo direto a sequência dos últimos 60 pregões.
- **Pergunta de pesquisa:** deep learning aprende, a partir da sequência bruta de preços
  e volume, algo que as variáveis construídas à mão não capturam?
- **Avaliação:** divisão temporal (treino 2011-2021, validação 2022-2023, teste 2024-2026
  trancado até o fim), com um intervalo entre os períodos porque os rótulos se sobrepõem.
  Métricas: AUC e correlação de postos por data, precisão das 10 ações escolhidas e, por
  fim, uma carteira simulada com custos, comparada com o CDI e o Ibovespa.

## Primeiros resultados (validação, 2022-2023)

- **As redes que leem a sequência bruta foram os melhores modelos ajustados:** AUC de
  0,547 (LSTM) e 0,546 (CNN), contra cerca de 0,53 da regressão logística, do gradient
  boosting e da MLP. A LSTM teve a maior precisão nas 10 ações escolhidas (53,8%).
- **Mas o sinal mais simples, baixa volatilidade sem nenhum ajuste, teve AUC de 0,553.**
  As notas da LSTM têm correlação de 0,79 com esse sinal, e nenhuma diferença entre os
  modelos é estatisticamente significativa com só dois anos de validação.
- **O desenho do rótulo pesou mais que o modelo.** A primeira versão perguntava "a ação
  vai ficar no terço superior?". Isso premia volatilidade (ação volátil tem mais chance de
  cair nas duas pontas), e todos os modelos ficaram no acaso. Trocar para "acima da
  mediana" inverteu o sinal da regressão logística (correlação de -0,07 para +0,07).
- **Como estratégia, ninguém bateu o CDI (12,9% ao ano no período).** A melhor carteira
  (LSTM) rendeu 5,1% ao ano, contra -9,2% das 100 ações com pesos iguais e 7,7% do BOVA11.

## Próximos passos

Retreinar ano a ano (walk-forward) para ter mais anos de validação, testar uma função de
perda de ranking e ver se a sequência acrescenta algo além do sinal de baixa volatilidade.

## Perguntas para o professor

1. Os critérios do projeto final citados no lab da Sessão 21 (data augmentation só no
   treino, justificar transfer learning) valem para projetos de séries temporais? Em
   preços não há augmentation óbvia nem modelo pré-treinado natural.
2. Um resultado negativo bem documentado (deep learning não supera o baseline mais
   simples) é aceito?
3. Podemos usar o backtester do nosso fundo como parte da avaliação final?
