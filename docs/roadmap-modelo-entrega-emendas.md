# Roadmap: modelo de previsao da entrega final de emendas

## 1. Objetivo do projeto

Construir um modelo que estime, para cada emenda, a probabilidade de ela chegar ao destino final dentro de um prazo definido.

O produto inicial deve responder:

> Dadas as informacoes disponiveis ate uma data de corte, qual a probabilidade de a emenda atingir o destino final ate o prazo acordado?

O modelo deve apoiar priorizacao e acompanhamento. Ele nao deve ser usado como prova de irregularidade nem substituir a validacao administrativa, financeira ou de campo.

## 1.1 O que a tabela atual permite afirmar

A tabela `public.emendas` possui valores de empenho, liquidacao, pagamento e restos a pagar, alem de dimensoes como ano, UF, municipio, funcao, programa e acao. Ela nao possui, entretanto, campos que comprovem diretamente:

- entrega fisica do bem ou servico;
- recebimento pelo municipio ou beneficiario;
- ordem bancaria vinculada ao destino final;
- prestacao de contas aprovada;
- data de conclusao ou termo de recebimento.

Por isso, `valor_pago > 0` nao deve ser chamado de entrega final. Pagamento e evidencia de execucao financeira, nao evidencia suficiente de que o recurso produziu o resultado esperado no destino.

## 1.2 Definicao recomendada para a primeira versao

Adotar duas variaveis diferentes:

### Alvo principal: entrega final comprovada

Uma emenda `entregou` quando houver, em uma fonte complementar, evidencia de conclusao e recebimento do objeto no destino informado, dentro do horizonte definido. Exemplos de evidencia aceitavel:

- termo de recebimento definitivo;
- obra ou objeto marcado como concluido em sistema oficial;
- prestacao de contas aprovada com identificacao do destino;
- registro administrativo de atendimento ou entrega ao beneficiario.

Sem uma dessas evidencias, o registro deve permanecer `nao comprovado` ou `censurado`, conforme o prazo de observacao. Nao deve ser convertido automaticamente em `nao entregou`.

### Proxy temporario: execucao financeira suficiente

Enquanto a fonte de entrega nao estiver integrada, usar um proxy separado, por exemplo:

```text
proxy_execucao = 1 quando:
        valor_empenhado > 0
        e valor_pago / valor_empenhado >= 0.90
        e a emenda nao estiver cancelada segundo a regra da fonte
```

O percentual de 90% e um ponto inicial para discussao, nao uma verdade do negocio. Deve ser calibrado com especialistas e analisado por tipo de emenda. Para uma emenda de obra, por exemplo, pagar 90% pode nao significar que a obra foi concluida; para uma transferencia direta, a interpretacao pode ser diferente.

## 1.3 Como representar o estado da emenda

Recomenda-se nao usar somente uma coluna binaria. Criar inicialmente:

| Campo | Valores sugeridos | Interpretacao |
|---|---|---|
| `status_financeiro` | `sem_empenho`, `empenhada`, `liquidada`, `paga`, `cancelada` | Execucao orcamentaria observada. |
| `status_entrega` | `entregue`, `nao_entregue`, `nao_comprovado`, `censurado` | Resultado fisico ou administrativo observado. |
| `evidencia_entrega` | fonte e identificador do evento | Rastreabilidade da classificacao. |
| `as_of_date` | data | Data limite das informacoes usadas na previsao. |
| `delivery_due_date` | data | Prazo final para considerar a entrega. |

Para treinar o modelo, usar apenas `entregue` e `nao_entregue` depois que o prazo tiver terminado e a regra de evidencia estiver aprovada. Usar `censurado` para emendas cujo prazo ainda nao terminou e `nao_comprovado` para casos sem evidencia suficiente, evitando transforma-los em negativos por conveniencia.

## 1.4 Decisao pratica

A recomendacao e iniciar o desenvolvimento com o objetivo mais honesto que a tabela suporta:

> Prever a probabilidade de a emenda atingir um nivel definido de execucao financeira ate 12 meses apos a data de corte.

Esse primeiro modelo pode ser entregue como `modelo de risco de nao execucao financeira`. O nome `modelo de entrega final` somente deve ser usado depois da integracao de uma fonte que registre conclusao ou recebimento do objeto.

## 2. Decisoes que precisam ser fechadas primeiro

Antes do treinamento, o time precisa definir por escrito:

- O que significa `chegar ao destino final`.
- Qual e o destino: municipio, unidade executora, programa, acao ou beneficiario.
- Qual evento comprova a entrega final.
- Qual prazo sera usado: por exemplo, 12, 18 ou 24 meses apos a emenda.
- Em que momento uma emenda deixa de estar observavel: cancelada, sem informacao, suspensa ou ainda em execucao.
- Qual acao sera tomada quando o risco for alto.

Sem essas decisoes, nao existe um alvo confiavel. Pagamento pode ser um indicador de execucao, mas nao necessariamente comprova que o bem ou servico chegou ao beneficiario final.

## 3. Hipotese inicial de rotulagem

Usar uma regra de negocio versionada, sujeita a validacao com especialistas:

- `1` (`entregou`): existe evidencia de entrega final ate o prazo de observacao.
- `0` (`nao_entregou`): o prazo terminou sem evidencia de entrega final, ou a emenda foi cancelada/devolvida conforme regra aprovada.
- `censurado`: ainda nao atingiu o prazo de observacao ou nao possui informacao suficiente para concluir.

O primeiro modelo deve ser treinado apenas com registros `0` e `1`. Registros censurados nao devem ser tratados automaticamente como negativos.

Para uma primeira versao, se a fonte nao tiver evento de entrega, criar um **proxy operacional** explicitamente nomeado, por exemplo:

```text
proxy_execucao = 1 se valor_pago > 0 e valor_pago / valor_empenhado >= limiar
```

Esse proxy nao deve ser apresentado como entrega final. Ele serve apenas para validar o pipeline enquanto uma fonte de evidencia final e integrada.

## 4. Fases do roadmap

### Fase 0 - Definicao do problema e governanca

**Entregas**

- Documento de definicao do alvo e do prazo.
- Dicionario de dados das fontes.
- Identificacao do responsavel pela rotulagem.
- Regras para dados ausentes, cancelamentos e casos censurados.
- Definicao de uso permitido, uso proibido e fluxo de revisao humana.

**Criterio de aceite**

O time consegue classificar manualmente uma amostra de casos com concordancia documentada. Divergencias de rotulo ficam registradas e resolvidas antes do treino.

### Fase 1 - Integracao e qualidade dos dados

**Entregas**

- Tabela historica de emendas no PostgreSQL.
- Chave de negocio estavel para uma emenda e seu destino.
- Campos de data: empenho, liquidacao, pagamento, cancelamento, entrega e atualizacoes.
- Tabela de eventos, quando disponivel, em vez de somente um retrato atual.
- Validacoes de unicidade, tipos, valores negativos, datas impossiveis e consistencia financeira.
- Relatorio de cobertura por ano, UF, funcao e tipo de emenda.

**Observacao importante**

A tabela atual possui 88.993 registros e 25 colunas, mas apresenta alta ausencia em `localidade` e ausencia parcial em `sigla_uf_gasto`. Tambem existem valores financeiros extremos e pelo menos um valor negativo em restos a pagar. Esses casos precisam ser investigados, nao simplesmente removidos.

**Criterio de aceite**

Uma execucao reproduzivel gera uma tabela validada, um relatorio de qualidade e uma lista de excecoes. Nenhuma correcao silenciosa e permitida.

### Fase 2 - Construcao do conjunto supervisionado

**Entregas**

- Data de corte (`as_of_date`) para cada observacao.
- Janela de previsao e janela de observacao definidas.
- Rotulo criado somente com informacoes posteriores ao corte.
- Dataset em formato longitudinal, com uma linha por emenda e data de corte.
- Indicador de censura.
- Amostra rotulada manualmente para auditoria.

**Regra contra leakage**

Toda feature usada no momento da previsao deve estar disponivel em ou antes de `as_of_date`. Valores pagos, liquidacoes, cancelamentos ou eventos de entrega posteriores ao corte nao podem aparecer nas entradas daquele registro.

**Divisao recomendada**

Usar divisao temporal, e nao apenas `train_test_split` aleatorio:

- treino: anos ou cortes mais antigos;
- validacao: periodo imediatamente seguinte;
- teste: periodo mais recente, mantido intocado.

Tambem avaliar agrupamento por identificador de emenda para impedir que observacoes do mesmo caso aparecam em conjuntos diferentes.

**Criterio de aceite**

O dataset possui documentacao de origem de cada feature, proporcao de positivos, proporcao de censurados e verificacao automatizada de leakage.

### Fase 3 - Analise exploratoria e baselines

**Entregas**

- EDA do alvo por ano, UF, funcao, tipo e faixa de valor.
- Analise de missingness e categorias `Sem informacao`.
- Baseline de classe majoritaria.
- Baseline logistico ou regra simples baseada em execucao financeira.
- Comparacao de desempenho por subgrupos.

**Metricas principais**

Como o uso sera de priorizacao, nao depender de acuracia. Medir:

- PR-AUC, especialmente se a classe positiva for rara;
- ROC-AUC como referencia complementar;
- recall e precision no ponto de operacao;
- precision@K para a lista de maior risco;
- recall@K para capacidade operacional fixa;
- Brier score e curva de calibracao;
- matriz de confusao por threshold;
- desempenho por ano, UF, funcao e tipo de emenda.

**Criterio de aceite**

O modelo candidato supera o baseline em uma metrica definida previamente e nao apresenta degradacao inaceitavel nos principais subgrupos.

### Fase 4 - Engenharia de atributos e treinamento

**Atributos candidatos**

- idade da emenda na data de corte;
- dias desde empenho, liquidacao e pagamento;
- razao pago/empenhado e liquidado/empenhado, calculadas somente ate o corte;
- valor empenhado e faixas de valor;
- existencia e idade de restos a pagar;
- tipo de emenda;
- funcao, subfuncao, programa e acao;
- UF e municipio, com tratamento explicito de ausentes;
- historico agregado por orgao, UF ou funcao, calculado apenas no passado;
- quantidade de alteracoes e eventos anteriores, quando houver fonte historica.

**Abordagem inicial**

Comparar um modelo interpretavel, como regressao logistica, com um modelo de arvores, como HistGradientBoosting ou LightGBM se for aprovado pelo projeto. Comecar com scikit-learn para manter alinhamento com a base existente.

**Boas praticas**

- Pipeline unico de preprocessing e modelo.
- Imputacao e encoding ajustados somente no treino.
- Pesos de classe ou threshold quando houver desbalanceamento.
- Reprodutibilidade com seed, metadata e versao das features.
- Explicacoes locais e globais, sem transformar correlacao em causalidade.

**Criterio de aceite**

O artefato salvo inclui o preprocessing, o modelo, a lista de features, a janela temporal, a definicao do alvo, as metricas e o threshold escolhido.

### Fase 5 - Validacao de negocio e teste piloto

**Entregas**

- Revisao dos casos de maior e menor risco por especialistas.
- Analise de falsos positivos e falsos negativos.
- Teste retrospectivo simulando decisoes feitas no passado.
- Definicao da capacidade de atendimento por periodo.
- Piloto com uma fila de acompanhamento, sem automatizar sancoes ou bloqueios.

**Criterios de aceite**

- O ranking ajuda a encontrar casos prioritarios dentro da capacidade da equipe.
- O threshold e justificado por custo de erro e capacidade operacional.
- Casos sensiveis possuem revisao humana obrigatoria.
- Nao ha evidencia de discriminacao indevida por UF, municipio ou grupo administrativo.

### Fase 6 - Implantacao no projeto existente

**Arquitetura proposta**

```text
PostgreSQL: emendas + eventos + labels
        |
        v
Pipeline de features temporal
        |
        v
Treinamento versionado -> models/emendas/<versao>/
        |
        v
API FastAPI /predict-entrega
        |
        v
Dashboard Streamlit + fila de acompanhamento
```

**Integracao com o repositorio**

- Criar um contrato de features separado do contrato de churn.
- Criar pipeline oficial em `src/pipelines/` para treino e inferencia.
- Criar registro de modelo e metadata em uma pasta de versao propria.
- Adicionar schemas e router especificos na API.
- Reutilizar o padrao existente de `/model-info`, health check e monitoramento.
- Manter o notebook como exploratorio; o treinamento de producao deve ser executavel por script.
- Adicionar testes unitarios, de contrato, de paridade treino-inferencia e de ausencia de leakage.

**Resposta minima sugerida**

```json
{
  "emenda_id": "...",
  "as_of_date": "2026-01-31",
  "probabilidade_entrega": 0.78,
  "classe": "baixo_risco",
  "horizonte_dias": 365,
  "modelo_versao": "v1",
  "requer_revisao": false
}
```

### Fase 7 - Monitoramento e ciclo de vida

**Monitorar**

- drift das features;
- drift da taxa de positivos;
- cobertura e atraso dos labels;
- calibracao da probabilidade;
- precision@K e recall@K quando o label fechar;
- desempenho por subgrupo;
- taxa de revisao humana e mudanca de decisao;
- falhas de ingestao e atraso das fontes.

**Regras de operacao**

- Nao retreinar automaticamente sem validacao.
- Reavaliar threshold quando mudar a capacidade operacional.
- Registrar versao do modelo em cada previsao.
- Manter rollback para a versao anterior.
- Reavaliar o alvo se a definicao administrativa de entrega mudar.

## 5. Primeiro experimento recomendado

Para reduzir risco e obter um resultado mensuravel:

1. Escolher um horizonte de 12 meses.
2. Definir um proxy temporario de execucao, separado do conceito de entrega final.
3. Criar cortes mensais para os registros de 2014 a 2024.
4. Treinar uma regressao logistica e um HistGradientBoosting.
5. Fazer split temporal, reservando 2024 como teste.
6. Medir PR-AUC, recall@K, precision@K e calibracao.
7. Inspecionar os 50 casos de maior risco e os 50 de menor risco.
8. Decidir se a fonte atual e suficiente ou se e obrigatoria uma fonte de eventos de entrega.

## 6. Estrutura de arquivos sugerida

```text
docs/roadmap-modelo-entrega-emendas.md
configs/emendas_delivery.yaml
src/business/emendas_delivery/
  __init__.py
  feature_contract.py
  labeling.py
  validation.py
src/pipelines/emendas_delivery_training.py
src/pipelines/emendas_delivery_inference.py
scripts/train_emendas_delivery.py
scripts/evaluate_emendas_delivery.py
models/emendas_delivery/v1/
  pipeline.joblib
  metadata.json
tests/test_emendas_delivery_features.py
tests/test_emendas_delivery_labeling.py
tests/test_emendas_delivery_pipeline.py
```

## 7. Riscos e mitigacoes

| Risco | Mitigacao |
|---|---|
| Pagamento tratado como entrega final | Separar proxy financeiro de label de entrega e integrar evidencia final. |
| Vazamento de dados posteriores ao corte | Dataset temporal e teste automatizado de disponibilidade das features. |
| Muitos casos sem conclusao | Usar censura, janela de observacao e relatorio de cobertura. |
| Mudanca de regra administrativa | Versionar o label e o horizonte; manter relabeling reproduzivel. |
| Classe desbalanceada | PR-AUC, ranking @K, pesos de classe e threshold operacional. |
| Outliers financeiros | Investigar origem, usar transformacoes robustas e preservar rastreabilidade. |
| Bias territorial ou institucional | Metricas por subgrupo, revisao humana e limites de uso. |
| Modelo sem utilidade operacional | Definir capacidade da equipe e avaliar impacto no piloto. |

## 8. Definicao de pronto da primeira versao

A V1 somente deve ser considerada pronta quando:

- o alvo e o horizonte estiverem aprovados;
- as fontes e regras de rotulagem estiverem documentadas;
- o split temporal estiver implementado;
- nao houver leakage conhecido;
- o modelo superar o baseline no teste temporal;
- a calibracao e o desempenho por subgrupo forem reportados;
- houver pipeline reproducivel e metadata versionada;
- a API retornar a versao do modelo e a data de corte;
- existir monitoramento de drift e atraso de labels;
- o uso estiver limitado a priorizacao com revisao humana;
- rollback e reprocessamento estiverem testados.
