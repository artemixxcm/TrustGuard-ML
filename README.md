# TrustGuard-ML

Projeto de detecção de fraudes financeiras utilizando Machine Learning, Feature Engineering, balanceamento de dados, XGBoost e explicabilidade com SHAP.

## Sobre o projeto

O objetivo deste projeto é identificar transações bancárias suspeitas a partir de um dataset público de fraudes em cartão de crédito.

Como o dataset possui muito mais transações normais do que fraudulentas, foi necessário aplicar técnicas para lidar com o desbalanceamento das classes e avaliar o modelo com métricas mais adequadas, como Recall, Precision e F1-Score.

## Tecnologias utilizadas

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- SHAP
- Joblib


## Análise e evolução do modelo


### 1. Entendimento do problema

O dataset utilizado possui duas classes:

- `0`: transação normal
- `1`: transação fraudulenta

Ao analisar a distribuição das classes, foi possível perceber um forte desbalanceamento:

- Transações normais: 284.315
- Transações fraudulentas: 492

Isso significa que a maior parte dos dados representa transações normais. Em problemas de fraude, esse cenário é comum, mas exige cuidado porque um modelo pode ter alta acurácia apenas prevendo quase tudo como normal.

### 2. Por que a acurácia não era suficiente?

Como as fraudes representam uma parte muito pequena da base, a acurácia sozinha poderia passar uma falsa sensação de bom desempenho.

Por isso, além da acurácia, também foram utilizadas métricas como:

- **Precision**: das transações previstas como fraude, quantas realmente eram fraude.
- **Recall**: das fraudes reais, quantas o modelo conseguiu identificar.
- **F1-Score**: equilíbrio entre Precision e Recall.

Neste projeto, o **Recall** recebeu atenção especial, porque em detecção de fraude é importante reduzir o número de fraudes que passam despercebidas.

### 3. Feature Engineering

Foram criadas novas variáveis para ajudar o modelo a aprender melhor os padrões das transações:

- `hour`: hora aproximada da transação.
- `night_transaction`: indica se a transação ocorreu de madrugada.
- `amount_log`: transformação logarítmica do valor da transação.
- `high_amount`: indica se o valor está acima da média.

Essas variáveis tornam os dados mais informativos e ajudam o modelo a capturar comportamentos suspeitos.

### 4. Balanceamento dos dados

Após identificar o desbalanceamento, foi aplicada a técnica de **UnderSampling**.

A ideia foi reduzir a quantidade de transações normais para equilibrar com a quantidade de fraudes.

Antes:

- Classe 0: 284.315
- Classe 1: 492

Depois:

- Classe 0: 492
- Classe 1: 492

Com isso, o modelo passou a ter uma base mais equilibrada para aprender os padrões das duas classes.

### 5. Treinamento do modelo

O projeto utilizou modelos de classificação para prever se uma transação é normal ou fraudulenta.

Foram utilizados:

- Random Forest
- XGBoost

O XGBoost foi utilizado por ser um modelo forte para dados tabulares e problemas de classificação.

### 6. Ajuste de hiperparâmetros

Para melhorar o desempenho do modelo, foi aplicado o `GridSearchCV`.

O GridSearch testa diferentes combinações de parâmetros do modelo e escolhe a melhor configuração com base em uma métrica.

Neste projeto, a métrica escolhida foi o **Recall**, pois o objetivo principal era aumentar a capacidade do modelo de identificar fraudes reais.

### 7. Importância das variáveis

O gráfico abaixo mostra quais variáveis tiveram maior influência nas decisões do modelo.

![Importância das variáveis](reports/figures/feature_importance.png)

A variável `V14` apareceu como uma das mais importantes para o modelo. Isso indica que ela teve forte influência na separação entre transações normais e fraudulentas.

Como as variáveis `V1` a `V28` são anonimizadas no dataset original, não é possível saber exatamente o significado real de cada uma, mas é possível entender sua relevância estatística para o modelo.

### 8. Explicabilidade com SHAP

Além da importância das variáveis, também foi utilizado SHAP para interpretar melhor as decisões do modelo.

![SHAP Summary](reports/figures/shap_summary.png)

O SHAP ajuda a responder:

> Quais variáveis empurraram a previsão para fraude ou para normal?

No gráfico SHAP:

- Cada ponto representa uma transação.
- As cores indicam valores altos ou baixos da variável.
- A posição no eixo horizontal mostra o impacto na previsão.

Isso torna o modelo mais interpretável e reduz o efeito de “caixa preta”, algo importante em projetos de IA aplicada a riscos financeiros.

## Conclusão

O projeto evoluiu em etapas:

1. Primeiro, foi identificado o forte desbalanceamento do dataset.
2. Depois, foram criadas novas variáveis com Feature Engineering.
3. Em seguida, os dados foram balanceados com UnderSampling.
4. O modelo foi treinado e avaliado com métricas adequadas.
5. O XGBoost foi otimizado com ajuste de hiperparâmetros.
6. Por fim, foi aplicada explicabilidade com SHAP.

Com isso, o projeto demonstra um pipeline completo de Machine Learning para detecção de fraudes financeiras, utilizando boas práticas de organização de código, avaliação de modelos e interpretabilidade.