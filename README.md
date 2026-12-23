# Bank Income Prediction — Hybrid Ensemble

## Project Overview

A machine learning project focused on predicting bank customers'
income using financial, transactional, demographic, and alternative data.

The main objective is to minimize Weighted Mean Absolute Error (WMAE),
with particular attention to high-income customers.

## Dataset

- 76,786 observations
- 224 initial columns
- Data period: January–June 2024
- Approximately 41.66% missing values
- Target variable: customer income

A chronological split was used for model evaluation:

| Dataset | Period | Observations |
|---|---|---:|
| Training | January–April 2024 | 44,379 |
| Validation | May 2024 | 16,193 |
| Test | June 2024 | 16,214 |

## Methodology

1. Exploratory data analysis
2. Data preprocessing and duplicate feature detection
3. Feature engineering
4. Analysis of potential target leakage
5. Baseline model development
6. CatBoost and LightGBM comparison
7. Hyperparameter tuning
8. High-income customer classification
9. Financial group segmentation
10. Hybrid ensemble development
11. Temporal validation and test evaluation
12. SHAP-based model interpretation

## Feature Engineering

The full model uses 288 features, including 73 engineered features.

Feature engineering includes:

- Income aggregation across multiple data sources
- Income dynamics and stability indicators
- Banking turnover features
- Relative financial indicators
- Credit history features
- Employment and geographical indicators
- Financial information availability indicators

## Hybrid Ensemble Architecture

The proposed architecture combines:

- A global LightGBM regression model
- Three specialized financial group regressors
- A high-income customer classifier
- A specialized Tail Expert regressor

The final prediction is obtained through adaptive soft gating.

```mermaid
flowchart TD
    A[Customer Features] --> B[Global LightGBM]
    A --> C[Financial Group Routing]
    A --> D[High-Income Classifier]
    A --> E[Tail Expert]

    C --> F[Group 1 Regressor]
    C --> G[Group 2 Regressor]
    C --> H[Group 3 Regressor]

    B --> I[Adaptive Ensemble]
    F --> I
    G --> I
    H --> I
    D --> I
    E --> I

    I --> J[Income Prediction]
```

## Evaluation Metric

Weighted Mean Absolute Error:

$$
\mathrm{WMAE} =
\frac{\sum_{i=1}^{n} w_i |y_i-\hat{y}_i|}
{\sum_{i=1}^{n} w_i}
$$

## Experimental Results

### Test Performance

| Model | Full WMAE | Restricted WMAE |
|---|---:|---:|
| Optimized LightGBM | 61,737.09 | 64,915.81 |
| Tail Expert Ensemble | 61,178.50 | 64,706.36 |
| Financial Group Ensemble | 61,177.82 | 64,233.10 |
| **Hybrid Ensemble** | **60,795.22** | **64,019.50** |

### Best Model Performance

| Metric | Full Hybrid Ensemble |
|---|---:|
| WMAE | 60,795.22 RUB |
| MAE | 35,616.00 RUB |
| RMSE | 71,326.45 RUB |
| R² | 0.569 |

The full Hybrid Ensemble reduced test WMAE by 1.53%
compared with the optimized LightGBM baseline.

## Key Findings

- Weighted LightGBM outperformed the evaluated CatBoost baselines
  in terms of validation WMAE.
- Financial group specialization improved overall prediction quality.
- Soft gating performed better than hard switching in the experiments.
- The hybrid architecture improved WMAE across the evaluated
  April, May, and June periods.
- Customers earning over 300,000 RUB accounted for approximately
  50.55% of the total weighted test error.
- SHAP analysis identified banking turnover, credit limits,
  income estimates, and demographic variables as important predictors.

## Limitations

- High-income prediction remains challenging.
- The restricted feature experiment does not guarantee
  complete absence of target leakage.
- The statistical significance of the improvement was not established.
- The use of demographic variables requires additional fairness analysis.
- The underlying dataset is not publicly distributed.

## Repository Structure

```text
Bank-Income-Prediction/
├── notebooks/
│   └── Task_4.ipynb
├── reports/
├── requirements.txt
├── README.md
└── .gitignore
```

## Technologies

Python, Pandas, NumPy, Scikit-learn, CatBoost, LightGBM,
SHAP, Matplotlib, Seaborn and Jupyter Notebook.

## Data Privacy

The original banking dataset and trained model artifacts are excluded
from this repository due to data privacy considerations.

The notebook is provided for methodological and educational purposes.
Reproducing the numerical results requires authorized access
to the original dataset.

## Author

Zhanna Novikova

Applied Mathematics and Informatics  
Saint Petersburg State University
