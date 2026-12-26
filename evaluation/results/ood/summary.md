# OOD family-holdout round — summary

## Generalization gap (champion seen-family vs holdout unseen-family)

| family | pipeline | n_AI | champ AUC | holdout AUC | gap | champ rec@5% | holdout rec@5% |
|---|---|---|---|---|---|---|---|
| GLM (Zhipu) | deepseek-branch | 5000 | 0.896 | 0.895 | **+0.001** | 53.5% | 57.8% |
| GLM (Zhipu) | multifamily | 249 | 0.904 | 0.904 | **+0.001** | 58.2% | 64.7% |
| GLM (Zhipu) | multipipeline | 150 | 0.862 | 0.890 | **-0.028** | 43.3% | 60.0% |
| GLM (Zhipu) | multifamily | 245 | 0.949 | 0.952 | **-0.004** | 71.8% | 78.0% |
| GLM (Zhipu) | multipipeline | 300 | 0.920 | 0.930 | **-0.010** | 55.7% | 65.7% |
| GLM (Zhipu) | multifamily | 247 | 0.947 | 0.943 | **+0.004** | 71.7% | 76.5% |
| GLM (Zhipu) | multipipeline | 150 | 0.965 | 0.978 | **-0.013** | 77.3% | 88.7% |
| Kimi (Moonshot) | deepseek-branch | 5000 | 0.896 | 0.879 | **+0.017** | 53.5% | 50.1% |
| Kimi (Moonshot) | multifamily | 249 | 0.904 | 0.888 | **+0.016** | 58.2% | 53.0% |
| Kimi (Moonshot) | multipipeline | 150 | 0.862 | 0.842 | **+0.019** | 43.3% | 41.3% |
| Kimi (Moonshot) | multifamily | 245 | 0.949 | 0.929 | **+0.020** | 71.8% | 64.1% |
| Kimi (Moonshot) | multipipeline | 300 | 0.920 | 0.900 | **+0.020** | 55.7% | 51.7% |
| Kimi (Moonshot) | multifamily | 247 | 0.947 | 0.928 | **+0.019** | 71.7% | 66.4% |
| Kimi (Moonshot) | multipipeline | 150 | 0.965 | 0.964 | **+0.000** | 77.3% | 79.3% |
| DeepSeek | deepseek-branch | 5000 | 0.896 | 0.880 | **+0.016** | 53.5% | 50.7% |
| DeepSeek | multifamily | 249 | 0.904 | 0.891 | **+0.013** | 58.2% | 55.0% |
| DeepSeek | multipipeline | 150 | 0.862 | 0.876 | **-0.014** | 43.3% | 46.0% |
| DeepSeek | multifamily | 245 | 0.949 | 0.935 | **+0.014** | 71.8% | 67.3% |
| DeepSeek | multipipeline | 300 | 0.920 | 0.911 | **+0.009** | 55.7% | 56.0% |
| DeepSeek | multifamily | 247 | 0.947 | 0.927 | **+0.020** | 71.7% | 69.6% |
| DeepSeek | multipipeline | 150 | 0.965 | 0.979 | **-0.014** | 77.3% | 85.3% |

## Frozen-benchmark pooled survival

| model | pooled AUC | rec@1% FPR | rec@5% FPR |
|---|---|---|---|
| champion (pools_b) | 0.936 | 8.0% | 64.0% |
| holdout-glm | 0.933 | 6.6% | 66.2% |
| holdout-moonshot | 0.931 | 9.5% | 57.1% |
| holdout-deepseek | 0.930 | 6.6% | 58.2% |
