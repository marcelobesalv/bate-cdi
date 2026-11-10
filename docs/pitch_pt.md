# Pitch do projeto (para a conversa com o professor)

## Em uma frase

Vamos treinar redes neurais (MLP, LSTM e CNN 1D) para prever quais ações da B3 vão ficar
no terço de melhor retorno do mês seguinte, comparar com regressão logística e gradient
boosting, e testar se o melhor modelo vira uma estratégia capaz de bater o CDI no fundo
fictício da nossa liga de finanças quantitativas.

## Versão de 1 minuto

- **Tarefa:** classificação binária. Para cada ação, a cada semana: ela vai terminar os
  próximos 21 pregões no terço de maior retorno entre as 100 ações mais líquidas da B3?
- **Dados:** séries históricas oficiais da B3 (COTAHIST), 2017 a 2026 (queremos estender
  para 2010), cerca de 42 mil amostras. Ajustamos desdobramentos e trocas de ticker, e o
  universo é montado só com informação disponível em cada data (inclui empresas que
  saíram da bolsa, então não há viés de sobrevivência).
- **Modelos:** três sinais clássicos (momentum, reversão, baixa volatilidade), regressão
  logística e gradient boosting como referência; depois MLP nas mesmas 16 variáveis e
  LSTM / CNN 1D lendo direto a sequência dos últimos 60 pregões.
- **Pergunta de pesquisa:** deep learning aprende, a partir da sequência bruta de preços
  e volume, algo que as variáveis construídas à mão não capturam?
- **Avaliação:** divisão temporal (treino 2018-2021, validação 2022-2023, teste 2024-2026
  trancado até o fim), com um intervalo entre os períodos porque os rótulos se sobrepõem.
  Métricas: AUC e correlação de postos por data, precisão das 10 ações escolhidas e, por
  fim, uma carteira simulada com custos, comparada com o CDI e o Ibovespa.
- **Por que é difícil (e interessante):** retorno de ação é quase ruído. Um AUC de 0,52
  a 0,55 fora da amostra já seria um bom resultado, e é bem possível que a LSTM não
  ganhe da regressão logística. As duas respostas são resultados válidos, desde que a
  avaliação seja honesta.

## O que já está pronto

- Pipeline de dados testado (parser conferido contra o do fundo, teste automático de que
  nenhuma variável enxerga o futuro).
- Modelos de referência e uma primeira versão das redes (MLP, LSTM, CNN 1D) treinados.
  Primeiro resultado, na validação: nenhum modelo tem poder de previsão ainda (AUC entre
  0,498 e 0,507), porque o que funcionou em 2018-2021 (ações mais voláteis ganhando) se
  inverteu em 2022-2023. Com só quatro anos de treino isso era esperado; o próximo passo
  é estender os dados até 2010 e retreinar ao longo do tempo (walk-forward).

## Perguntas para o professor

1. Os critérios do projeto final citados no lab da Sessão 21 (data augmentation só no
   treino, justificar transfer learning) valem para projetos de séries temporais? Em
   preços não há augmentation óbvia nem modelo pré-treinado natural.
2. Um resultado negativo bem documentado (deep learning não supera o baseline) é aceito?
3. Podemos usar o backtester do nosso fundo como parte da avaliação final?
