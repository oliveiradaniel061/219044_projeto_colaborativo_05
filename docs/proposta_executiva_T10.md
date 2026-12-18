# Proposta Executiva — Previsão de consumo para baterias residenciais (ECD-UY)

18/12/2026

**Equipe E05** (219044 – Introdução à Ciência de Dados, UFJF, Prof. Leonardo Goliatt): Matheus Tobias Mendonça (líder), Daniel de Oliveira Silva (dados), Caian Dutra de Jesus (modelagem).

## Problema e lacuna

No Uruguai, a ponta (18h–22h dos dias úteis) custa cerca de 5 vezes a madrugada, e desde 2023 uma bateria residencial só pode injetar na rede até 30% do consumo anual, ao preço spot. A bateria passa a render só o que a casa consome. Por isso, é preciso prever o consumo de cada casa para decidir quanto reservar para a ponta e quantos kW um grupo de baterias pode prometer na véspera.

O último estudo sobre baterias no Uruguai concluiu que prever era desnecessário, mas usou um perfil típico e as regras de 2019 (Hashmi et al., 2020). Revisões recomendam avaliar previsões residenciais pela aplicação (Haben et al., 2021), e os modelos tabulares de base TabPFN e TabICLv2 quase não foram testados em energia (Hollmann et al., 2025; Qu et al., 2026). **Contribuição:** comparar modelos clássicos e de base pela decisão que orientam (economia na conta e kW garantidos), com milhares de casas reais e código aberto aplicável ao Brasil.

## Dados

ECD-UY (Chavat et al., 2022): consumo a cada 15 min de 110.953 clientes uruguaios, 2019–2020, licença CC0 ([artigo](https://doi.org/10.1038/s41597-022-01122-x), [dados](https://doi.org/10.6084/m9.figshare.c.5428608)). Amostra: 4.273 casas com ≥ 95% das horas válidas no inverno de 2020, em 1.548.208 linhas (casa × hora de ponta). A unidade independente é a casa. Foram excluídos 9.677 clientes não residenciais; 97% dos dias-casa estão completos.

## Pergunta e hipóteses

Quantos kW uma frota de baterias que não exporta consegue garantir, na véspera, para a ponta? E quanto TabPFN e TabICLv2 acrescentam aos modelos clássicos otimizados, quando a previsão é avaliada pela decisão, e não só pelo erro?

- **H1:** prever o consumo de cada casa faz a bateria economizar bem mais do que uma regra fixa.
- **H2:** os modelos de base são tão bons quanto os melhores clássicos para essa decisão.
- **H3:** juntar casas reduz a importância da previsão, mas ela segue relevante em grupos do tamanho de um transformador.
- **H4:** casas em tarifa por horário concentram menos consumo na ponta (comparação descritiva).

## Validação e métricas

Cada linha é uma casa numa hora de ponta, só com variáveis conhecidas 24 h antes (defasagens, média de 7 dias, calendário, tarifa, potência; temperatura a incluir). As casas são divididas em 5 grupos: treino em 4 no início do período, teste no 5º em dias posteriores, com hiperparâmetros ajustados só no treino. Comparamos duas referências ingênuas, Ridge, Random Forest, MLP, XGBoost, LightGBM, CatBoost, TabPFN e TabICLv2 por RMSE, MAE e R² (teste t corrigido; Nadeau e Bengio, 2003), pela economia de uma bateria simulada sem exportação e pelos kW garantidos com 95% de confiança em grupos de 1 a milhares de casas.

## Resultados preliminares

No inverno de 2020, sem temperatura e sem os modelos de base:

- **H1:** com bateria de 5 kWh, uma previsão simples (média da ponta em 5 dias úteis) aumenta a economia em 16% sobre a melhor regra fixa; a perfeita, em 22%.
- **H3:** uma bateria garante sozinha 0,16 kW na ponta; acima de 200 casas, cerca de 0,52 kW por casa.
- **H2:** o CatBoost tem o menor RMSE, sem diferença significativa para a média de 7 dias (p = 0,75); o Ridge erra mais e promete kW demais.

## Especialista e próximos passos

O convite foi enviado em 18/12/2026 ao Prof. Sergio Nesmachnow (UdelaR), coautor da ECD-UY, com três checkpoints e coautoria. Depois da aprovação: painel completo com temperatura (a margem de maio e junho falhou em julho), TabPFN e TabICLv2 nas mesmas divisões e o código no [repositório](https://github.com/oliveiradaniel061/219044_projeto_colaborativo_05). A bateria é simulada: o estudo mede o potencial, não o comportamento real.

## Referências

BibTeX em [`referencias.bib`](referencias.bib).

- Chavat, J.; Nesmachnow, S.; Graneri, J.; Alvez, G. (2022). ECD-UY, detailed household electricity consumption dataset of Uruguay. *Scientific Data*, 9, 21. [doi:10.1038/s41597-022-01122-x](https://doi.org/10.1038/s41597-022-01122-x)
- Chavat, J. P.; Nesmachnow, S.; Graneri, J.; Alvez, G. (2022). ECD-UY: Detailed household electricity consumption dataset of Uruguay (dados). figshare. [doi:10.6084/m9.figshare.c.5428608](https://doi.org/10.6084/m9.figshare.c.5428608)
- Hashmi, M. U.; Horta, J.; Kiedanski, D. et al. (2020). Energy storage applications for low voltage consumers in Uruguay. arXiv:2002.04192. [doi:10.48550/arXiv.2002.04192](https://doi.org/10.48550/arXiv.2002.04192)
- Haben, S.; Arora, S.; Giasemidis, G.; Voss, M.; Vukadinović Greetham, D. (2021). Review of low voltage load forecasting: Methods, applications, and recommendations. *Applied Energy*, 304, 117798. [doi:10.1016/j.apenergy.2021.117798](https://doi.org/10.1016/j.apenergy.2021.117798)
- Hollmann, N. et al. (2025). Accurate predictions on small data with a tabular foundation model. *Nature*, 637, 319–326. [doi:10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6)
- Qu, J.; Holzmüller, D.; Varoquaux, G. et al. (2026). TabICLv2: A better, faster, scalable, and open tabular foundation model. arXiv:2602.11139. [doi:10.48550/arXiv.2602.11139](https://doi.org/10.48550/arXiv.2602.11139)
- Nadeau, C.; Bengio, Y. (2003). Inference for the Generalization Error. *Machine Learning*, 52, 239–281. [doi:10.1023/A:1024068626366](https://doi.org/10.1023/A:1024068626366)
