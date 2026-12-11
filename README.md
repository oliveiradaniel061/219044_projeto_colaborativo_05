# Projeto Colaborativo 05: previsão de consumo de energia elétrica residencial (HUE)

Projeto final da disciplina **219044 – Introdução à Ciência de Dados** (Prof. Leonardo Goliatt, UFJF).

> **Status:** dados baixados e diagnosticados; pipeline completo funcionando (marcos T13/T14).
> A pergunta de pesquisa e as escolhas padrão abaixo ainda serão fechadas na proposta (T08–T12).

## Objetivo (provisório)

Prever, com **24 horas de antecedência**, o consumo horário de energia elétrica de cada
residência. O modelo deve funcionar também em **casas que ele nunca viu no treino**,
que é a situação de uma distribuidora ou comercializadora ao aplicar um mesmo modelo
a clientes novos.

O estudo compara, com a mesma validação e sem vazamento:

- duas previsões ingênuas, usadas como referência: consumo da mesma hora no dia anterior,
  e média da mesma hora nos últimos 7 dias;
- modelos clássicos otimizados: Ridge, Random Forest, MLP, XGBoost, LightGBM e CatBoost;
- um *tabular foundation model*: TabPFN, opcional.

## Integrantes

| Nome | Papel | Contato |
|---|---|---|
| _a preencher_ | Líder | |
| _a preencher_ | Especialista de Dados | |
| _a preencher_ | Especialista de Modelagem / Redator | |

Especialista internacional: _a definir_. Um candidato natural é o autor do dataset, Stephen Makonin.

## Dados

**HUE – Hourly Usage of Energy Dataset for Buildings in British Columbia**, versão 5.0 (05/06/2020).

- **Dataset:** Makonin, S. Harvard Dataverse. DOI [10.7910/DVN/N3HGRN](https://doi.org/10.7910/DVN/N3HGRN).
- **Artigo:** Makonin, S. (2019). *HUE: The hourly usage of energy dataset for buildings in British
  Columbia.* Data in Brief, 23, 103744. DOI [10.1016/j.dib.2019.103744](https://doi.org/10.1016/j.dib.2019.103744).
- **Licença:** **CC-BY 4.0** (citação obrigatória do artigo acima).
- **Conteúdo:** consumo horário (kWh) de **28 residências** clientes da BC Hydro (região de
  Vancouver e Victoria, Canadá), de 2012 a 2020, quase sempre com cerca de 3 anos por casa.
  Também traz o clima horário das estações YVR e WYJ, feriados e uma tabela-resumo das casas
  (tipo, orientação, unidades de aluguel, veículo elétrico, sistema de aquecimento e refrigeração).
- **Privacidade:** os dados foram doados pelos próprios clientes e anonimizados pelo autor.
  Este repositório não contém dados pessoais.

Os arquivos originais (cerca de 15 MB) estão versionados em `data/raw/`. Para baixá-los
de novo direto do Dataverse:

```bash
python read_data.py --download
```

O `Solar.csv` do dataset é **simulado** (PVWatts) e não é usado.

### Diagnóstico (gerado por `read_data.py`)

- **Volume:** 610.949 horas com leitura e 5.131 horas sem leitura. A cobertura por casa vai
  de 88,1% (casa 16) a 99,9%.
- **Horário de verão:** 71 horas duplicadas nas mudanças de horário. Cada duplicata é
  substituída pela média, e as horas que faltam viram ausentes.
- **Clima:** ausências abaixo de 0,3% em cada estação.
- **Casa 7:** não tem as características descritas na tabela-resumo (tipo, região, HVAC).
  Esses campos são imputados dentro de cada fold, e o clima usado é o da estação YVR.
- **Alvo:** média de 0,85 kWh/h, mediana de 0,56 kWh/h e máximo de 14,5 kWh/h. É uma
  distribuição assimétrica, com picos.

Detalhes por casa em `results/tables/data_diagnostics_houses.csv`.

## Estrutura

```
.
├── README.md
├── requirements.txt
├── read_data.py          # 1. baixa (opcional), valida e diagnostica os dados → data/processed/
├── run_models.py         # 2. validação cruzada aninhada de todos os modelos
├── analyze_results.py    # 3. tabelas-resumo, skill, testes estatísticos e figuras
├── data/
│   ├── raw/              # arquivos originais do HUE (Dataverse v5.0)
│   └── processed/        # tabela de modelagem (gerada, não versionada)
├── notebooks/            # exploração (usa as mesmas funções de src/)
├── src/hue/              # código reutilizável
│   ├── config.py         #   caminhos, DOIs, horizonte, colunas
│   ├── data.py           #   leitura, horário de verão, metadados, variáveis com defasagem
│   ├── validation.py     #   folds por casa, temporais e combinados
│   ├── models.py         #   previsões ingênuas, pré-processamento, modelos e espaços de busca
│   ├── metrics.py        #   RMSE, MAE, R², nRMSE
│   └── stats.py          #   IC e teste t corrigidos (Nadeau & Bengio, 2003), Holm
├── results/
│   ├── figures/
│   └── tables/
└── tests/                # pytest: leitura, horas, defasagens, folds, pré-processamento, estatística
```

## Instalação

Requer Python 3.10 ou mais recente.

```bash
git clone https://github.com/oliveiradaniel061/219044_projeto_colaborativo_05.git
cd 219044_projeto_colaborativo_05
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

O TabPFN é opcional: descomente a linha correspondente em `requirements.txt`. Ele precisa
de PyTorch, baixa os pesos do modelo no primeiro uso, e uma GPU é recomendada.

## Execução

```bash
python read_data.py
python run_models.py
python analyze_results.py
```

Para um teste rápido de que tudo funciona (cerca de 1 minuto):

```bash
python read_data.py && python run_models.py --quick && python analyze_results.py
```

Testes:

```bash
python -m pytest tests
```

Todos os scripts aceitam `--help`. Principais opções:

| Script | Opção | Efeito |
|---|---|---|
| `read_data.py` | `--download` | baixa os arquivos do Harvard Dataverse para `data/raw/` |
| | `--horizon 24` (padrão) | antecedência da previsão, em horas; nenhuma defasagem é menor que ela |
| | `--weather observed` (padrão) | clima da hora prevista; aproxima uma previsão do tempo perfeita |
| | `--weather lagged` | só o clima já conhecido no momento da previsão |
| | `--weather none` | sem clima |
| `run_models.py` | `--cv house` (padrão) | 5 folds por casa: as casas de teste nunca aparecem no treino |
| | `--cv temporal` | mesmas casas, período posterior (5 blocos de tempo por casa, em ordem) |
| | `--cv house_temporal` | casas novas **e** período posterior ao do treino |
| | `--models ...` | roda só os modelos indicados |
| | `--n-iter 20` | candidatos de hiperparâmetros por modelo e fold (mesmo orçamento para todos) |
| | `--search-rows`, `--max-train-rows` | linhas usadas na busca e no ajuste final (custo computacional) |
| | `--quick` | teste rápido com 20 mil linhas |
| `analyze_results.py` | `--metric rmse` | métrica de ordenação e dos testes |
| | `--reference` | previsão ingênua usada no *skill score* |

## Desenho experimental (como o vazamento é evitado)

1. **Unidade de independência: a casa.** Leituras horárias da mesma casa são fortemente
   autocorrelacionadas. Na validação padrão (`house`), nenhuma casa aparece no treino e no
   teste do mesmo fold, nem na busca de hiperparâmetros.
2. **Só informação disponível no momento da previsão.** As defasagens do consumo têm no mínimo
   o horizonte (24 h, 48 h e 168 h), e as médias móveis terminam 24 h antes da hora prevista.
   Um teste automático verifica isso. O clima "observado" aproxima uma previsão meteorológica
   perfeita, o que é uma limitação declarada; a opção `--weather lagged` remove essa hipótese.
3. **Pré-processamento dentro do fold.** Imputação, padronização e *one-hot* fazem parte do
   `Pipeline` e são ajustados só no treino.
4. **Validação aninhada.** A busca de hiperparâmetros (`RandomizedSearchCV`, RMSE, CV interna
   agrupada por casa) usa apenas o treino do fold externo.
5. **Comparação justa.** Todos os modelos usam os mesmos folds, a mesma métrica de busca e o
   mesmo número de candidatos. Tempo, hardware, versões e memória ficam em `run_metadata.json`.
6. **Estatística.** Os resultados aparecem como média, desvio e IC de 95% corrigido. O
   *skill score* é calculado contra a previsão ingênua, e as comparações usam o teste t
   corrigido de Nadeau & Bengio (2003) com ajuste de Holm.
7. **Interpretação.** A importância por permutação mede importância **preditiva**, não efeito causal.

## Saídas

| Arquivo | Conteúdo |
|---|---|
| `results/tables/data_diagnostics.json` | resumo: volume, ausências, horário de verão, clima, alvo |
| `results/tables/data_diagnostics_houses.csv` | período, cobertura, ausências, zeros e picos por casa |
| `results/tables/house_metadata.csv` | tabela-resumo das casas, com indicadores de aquecimento e refrigeração |
| `results/tables/fold_metrics.csv` | métricas, hiperparâmetros e tempos por modelo e fold |
| `results/tables/house_metrics.csv` | métricas por modelo, fold e casa |
| `results/tables/summary_metrics.csv` / `.md` | média ± desvio, IC 95% e skill por modelo |
| `results/tables/stat_tests.csv` | testes contra o melhor modelo |
| `results/tables/computational_cost.csv` | custo computacional por modelo |
| `results/tables/house_summary.csv` | erro por casa: melhor modelo × referência ingênua |
| `results/tables/importance_summary.csv` | importância por permutação |
| `results/figures/*.png` | desempenho por modelo, importância e custo × desempenho |

## Resultados preliminares (11/12/2026)

Configuração: previsão com 24 h de antecedência, clima observado, validação `house`
(5 folds, casas de teste nunca vistas no treino). O orçamento foi reduzido: 8 candidatos
por modelo, busca em 15 mil linhas e ajuste final em 60 mil linhas por fold. Rodou numa CPU
de 2 núcleos, sem GPU. Comando:

```bash
python run_models.py --cv house --n-iter 8 --search-rows 15000 --max-train-rows 60000 --perm-rows 5000 --n-jobs 2
```

| Modelo | RMSE (kWh) | MAE (kWh) | R² | Skill vs. lag 24 h |
|---|---|---|---|---|
| Ridge | 0,617 ± 0,098 | 0,365 ± 0,041 | 0,484 | 0,219 |
| Ingênuo: média da mesma hora em 7 dias | 0,627 ± 0,101 | 0,361 ± 0,054 | 0,466 | 0,206 |
| Random Forest | 0,629 ± 0,106 | 0,356 ± 0,048 | 0,471 | 0,204 |
| CatBoost | 0,634 ± 0,110 | 0,360 ± 0,046 | 0,464 | 0,197 |
| LightGBM | 0,636 ± 0,114 | 0,362 ± 0,046 | 0,461 | 0,196 |
| XGBoost | 0,640 ± 0,111 | 0,366 ± 0,046 | 0,454 | 0,190 |
| MLP | 0,673 ± 0,102 | 0,398 ± 0,031 | 0,389 | 0,146 |
| Ingênuo: mesma hora do dia anterior | 0,790 ± 0,129 | 0,424 ± 0,056 | 0,144 | 0 |

Leitura inicial:

- **Nenhum modelo aprendido supera de forma significativa a previsão ingênua "média da
  mesma hora nos últimos 7 dias"**: diferença de 0,01 kWh, p = 0,34 após Holm. Todos superam
  com folga o "mesmo horário de ontem".
- **A variável mais importante** é justamente a média da mesma hora em 7 dias. Clima e
  características da casa contribuem pouco, como mostra
  `results/figures/permutation_importance.png`.
- O consumo horário de **uma única casa** é dominado pelo comportamento dos moradores, como
  banho, forno e lavadora, o que limita o que dá para prever. Essa é uma pergunta de
  pesquisa em si; veja as pendências.

Esses números ainda não são finais: o orçamento de busca foi pequeno e o TabPFN ainda não rodou.

## Pendências

- [ ] Fechar a pergunta de pesquisa e as hipóteses (T08). Os resultados preliminares sugerem
      três caminhos: (a) a partir de quantas casas agregadas o ML passa a superar a previsão
      ingênua; (b) prever picos de consumo em vez da média; (c) usar o histórico curto da
      própria casa como contexto (TabPFN in-context) em vez de um modelo global.
- [ ] Decidir a validação principal (`house`, `temporal` ou `house_temporal`) e o modo de clima.
- [ ] Rodar o TabPFN (e/ou TabICL) nos mesmos folds.
- [ ] Adicionar SHAP à análise de sensibilidade.
- [ ] Escolher a licença do código (ex.: MIT) e arquivar uma versão com DOI (Zenodo) para o FAIR.
- [ ] Preencher os integrantes e as contribuições (CRediT).

## Licença

Dados: CC-BY 4.0 (Makonin, 2019). Código: _a definir_.
