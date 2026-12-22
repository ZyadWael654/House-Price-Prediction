# House Price Prediction Using Machine Learning

This study predicts residential sale prices in Ames, Iowa and measures how three choices affect the error across six regression models. It compares a five-feature subset with all 79 predictors, raw prices with log-transformed prices, and keeping two unusual sales with excluding them from training.

[Jupyter notebook](House_Price_Prediction.ipynb) · [Research paper](House_Price_Prediction_Research_Paper.pdf) · [Results](results/) · [Figures](figures/)

## Dataset

The labeled Ames Housing file has 1,460 sales and 81 columns. The target is `SalePrice` in US dollars. The `Id` column identifies each sale. The five-feature subset uses `OverallQual`, `GrLivArea`, `GarageCars`, `GarageArea`, and `YearBuilt`. [Ames Housing competition data](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)

## Models and evaluation

- Median baseline, Ridge, Random Forest, Gradient Boosting, XGBoost, and LightGBM.
- Numeric median imputation and categorical one-hot encoding are fitted within each training fold. Ridge also standardizes numeric predictors.
- The full study uses 48 configurations and the same 15 validation folds for each configuration. The folds come from three repetitions of five-fold cross-validation with seed 42. The two unusual sales can be excluded from training while preserving the same validation rows.
- Model scores include RMSE and MAE in dollars, R², and RMSLE. Paired comparisons use the Nadeau–Bengio correction with Holm adjustment for multiple tests.

## Results

The reference condition uses the raw sale price and keeps all training observations. The table reports repeated cross-validation scores.

| Model | Five-feature mean RMSE | All-feature RMSE (mean ± SD) | All-feature mean R² |
| --- | ---: | ---: | ---: |
| Gradient Boosting | $34,251 | $26,788 ± $6,810 | 0.877 |
| LightGBM | $34,463 | $27,416 ± $5,322 | 0.875 |
| XGBoost | $34,103 | $27,485 ± $7,008 | 0.871 |
| Random Forest | $35,575 | $29,865 ± $5,394 | 0.853 |
| Ridge | $39,897 | $32,539 ± $9,547 | 0.816 |
| Median baseline | $81,255 | $81,255 ± $5,257 | -0.052 |

With all predictors, mean RMSE fell by 16.1%–21.8% across the four tree ensembles. Gradient Boosting had the lowest mean RMSE in the reference condition at $26,788.

![Mean RMSE with five and 79 predictors, with error bars showing fold-level standard deviation](figures/fig1_models_by_features.png)

[Full results for 48 configurations](results/table_all_configs.csv) · [Paired factor comparisons](results/table_factor_effects.csv)

The tables and figures in this repository were regenerated on Windows with Python 3.12. Some scores, particularly individual XGBoost folds, differ from the earlier results recorded in the supplied paper. The feature-set conclusion holds in the rerun.

## Reproduce the study

1. Clone the repository and enter its root.

   ```bash
   git clone https://github.com/ZyadWael654/House-Price-Prediction.git
   cd House-Price-Prediction
   ```
2. Create and activate a Python 3.12 virtual environment.

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS or Linux, use `source .venv/bin/activate` after creating the environment.

3. Install the pinned dependencies and place the labeled CSV at `data/train.csv`. See the [data setup](data/README.md) for the download link and file checksum.

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Regenerate the fold scores, tables, and five report figures.

   ```bash
   python run_all.py --workers 4
   ```

   Omit `--workers 4` for a single worker. The run trains hundreds of models and can take several minutes.

5. Start JupyterLab and open `House_Price_Prediction.ipynb`. Use **Run All Cells** to reproduce the exploratory plots, reference comparison, and split-sensitivity analysis. The notebook reads the included full-study tables and figures.

   ```bash
   python -m jupyter lab
   ```

## Project files

| File or folder | Contents |
| --- | --- |
| [House_Price_Prediction.ipynb](House_Price_Prediction.ipynb) | Data exploration, model evaluation, and interpretation |
| [House_Price_Prediction_Research_Paper.pdf](House_Price_Prediction_Research_Paper.pdf) | Supplied project proposal and research paper |
| [run_all.py](run_all.py) | Cross-platform entry point for the full study |
| [run_experiments.py](run_experiments.py) | Model definitions, preprocessing, and repeated cross-validation |
| [results/](results/) | Fold scores, summary tables, and statistical comparisons |
| [figures/](figures/) | Reference model comparison, factor effects, outlier sensitivity, and SHAP plots |

## Authors

Muhamed Ali Fouad and Zeyad Wael Almahdy
