# Plano de ação para reprodutibilidade e rastreabilidade

## Objetivo

Criar uma base de MLOps que permita rastrear, reproduzir, comparar, promover e monitorar os modelos de previsão de churn do projeto.

Cada modelo treinado deverá ter registrado:

- versão exata dos dados utilizados;
- commit do código;
- versão das dependências;
- features e transformações;
- hiperparâmetros;
- seed e divisão dos dados;
- métricas;
- threshold de decisão;
- pipeline completo de inferência;
- artefatos de avaliação.

## Fase 1 - Baseline e organização

### Entregas

- Confirmar a versão oficial dos dados em `data/processed/Customer_Churn_Final_Features.csv`.
- Tornar o pipeline em `src/pipelines/training_pipeline.py` o fluxo oficial de treinamento.
- Manter o notebook `notebooks/03_modeling.ipynb` como ambiente exploratório.
- Fazer com que o treinamento oficial possa ser executado por um comando documentado.

### Critério de conclusão

Um único comando gera o modelo, a metadata e as métricas sem depender de execução manual de células no notebook.

## Fase 2 - Versionamento dos dados com DVC

### Entregas

- Inicializar o DVC no projeto.
- Versionar inicialmente:
  - dataset bruto;
  - dataset final utilizado na modelagem.
- Criar `dvc.yaml` para tornar reproduzíveis as transformações e a geração dos datasets derivados.
- Configurar um armazenamento remoto compartilhado, como S3 ou Azure Blob.
- Impedir que os arquivos grandes de dados sejam adicionados ao Git.

### Critério de conclusão

Uma revisão anterior pode ser restaurada com o Git, o DVC e o comando `dvc checkout`.

## Fase 3 - Integração do MLflow

### Entregas

- Adicionar `mlflow` ao projeto e atualizar `uv.lock`.
- Criar `src/experiments/experiment_tracker.py`.
- Criar o experimento `Customer_Churn_Prediction`.
- Integrar os candidatos registrados em `src/models/candidates.py`.
- Registrar para cada execução:
  - commit SHA do Git;
  - versão e hash do dataset;
  - lista de features;
  - transformações aplicadas;
  - hiperparâmetros;
  - random seed;
  - índice ou descrição dos splits;
  - threshold;
  - modelo ou pipeline completo;
  - matriz de confusão;
  - curva ROC e Precision-Recall;
  - versão das dependências.

### Métricas mínimas

- accuracy;
- precision;
- recall;
- F1;
- ROC-AUC;
- PR-AUC;
- log loss;
- Brier score.

### Critério de conclusão

Todas as execuções podem ser comparadas no MLflow UI e recuperadas posteriormente.

## Fase 4 - Pipeline completo de pré-processamento e modelo

### Entregas

- Encapsular em um único `Pipeline` do Scikit-learn:
  - feature engineering;
  - imputação;
  - encoding;
  - scaling;
  - modelo final.
- Adaptar o treinamento oficial em `src/pipelines/training_pipeline.py`.
- Evitar salvar separadamente scaler e estimador para inferência.
- Atualizar o registro de modelo para salvar o pipeline completo.

### Critério de conclusão

O artefato recuperado aceita dados brutos com o mesmo contrato usado no treinamento e produz os mesmos tipos de transformação.

## Fase 5 - Validação experimental rigorosa

### Entregas

- Usar divisão temporal ou validação cruzada estratificada adequada ao projeto.
- Reservar um conjunto de teste final que não participe da seleção ou ajuste do modelo.
- Não usar o mesmo conjunto de teste repetidamente para escolher candidatos.
- Registrar os índices ou critérios dos splits.
- Comparar os candidatos oficiais:
  - DummyPrior;
  - LogisticRegression;
  - RandomForest;
  - GradientBoosting;
  - HistGradientBoosting.
- Avaliar modelos além da accuracy.
- Definir o threshold operacional com base no recall, na precision e na capacidade da ação de retenção.

### Critério de conclusão

O resultado final é obtido em dados que não foram usados para seleção do modelo.

## Fase 6 - Registro e promoção de modelos

### Entregas

- Evoluir `src/models/registry.py` para integrar identificadores do MLflow.
- Associar cada modelo promovido ao:
  - commit Git;
  - versão DVC;
  - versão do ambiente;
  - threshold;
  - métricas;
  - definição do conjunto de teste.
- Diferenciar os estados:
  - Development;
  - Staging;
  - Production;
  - Archived.
- Em versões recentes do MLflow, utilizar aliases e tags quando aplicável.
- Implementar rollback para a versão anterior.
- Registrar a versão efetivamente utilizada em cada previsão.

### Critério de conclusão

O modelo em produção é identificável, recuperável e substituível sem reprocessamento manual.

## Fase 7 - Testes e CI

### Entregas

- Criar testes unitários e de integração para:
  - ausência de leakage;
  - contrato de features;
  - paridade treino-inferência;
  - métricas mínimas;
  - integridade do pipeline serializado;
  - recuperação do modelo por versão.
- Criar uma rotina oficial de treinamento e avaliação em script.
- Executar lint, testes e treinamento oficial em GitHub Actions ou CI equivalente.
- Bloquear merges que removam metadados ou alterem o contrato sem atualizar os testes.

### Critério de conclusão

Uma execução limpa e aprovada gera um candidato reproduzível e disponível para staging.

## Fase 8 - Monitoramento e ciclo de vida

### Entregas

- Monitorar:
  - drift das features;
  - drift da distribuição das probabilidades;
  - recall, precision e F1 quando houver labels reais;
  - mudança no threshold;
  - taxa de eventos previstos;
  - falhas de ingestão e inferência;
  - versão do modelo utilizada.
- Definir limites de degradação.
- Definir o processo formal de retraining e aprovação.
- Não realizar retreinamento automático sem validação humana.
- Manter os dados e artefatos antigos para auditoria e rollback.

### Critério de conclusão

O sistema gera alertas antes que o modelo desatualizado afetar decisões.

## Ordem de implementação recomendada

1. Integração inicial do MLflow.
2. Versionamento DVC do dataset.
3. Pipeline completo com pré-processamento e modelo.
4. Registro automático de todos os candidatos.
5. Testes de reprodução e ausência de leakage.
6. Model Registry e processo de promoção.
7. CI/CD e monitoramento.

Essa sequência permite iniciar o MLOps sem infraestrutura em nuvem. O MLflow pode começar com armazenamento local e ser evoluído posteriormente para backend remoto e armazenamento compartilhado de artefatos.
