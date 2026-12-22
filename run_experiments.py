"""
Factorial comparison study on the Ames Housing data (Kaggle train.csv).

Factors:
  features : F5 (5 hand-picked features) | FULL (all 79 predictors, cleaned in-pipeline)
  target   : raw SalePrice | log1p(SalePrice)
  outliers : keep | drop 2 known GrLivArea>4000 low-price houses from TRAINING folds only
Models: Median baseline, Ridge, RandomForest, GradientBoosting, XGBoost, LightGBM
Evaluation: RepeatedKFold(5 folds x 3 repeats, seed 42). The evaluation rows of every
fold are identical across all configurations (outliers are only removed from training
rows), so results are paired and directly comparable. All imputation/encoding is fitted
inside the training fold (no leakage).

Usage: python run_experiments.py <data.csv> <out_dir> [chunk_index n_chunks]
"""
import sys, os, time, warnings
import numpy as np, pandas as pd
from itertools import product
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")
SEED = 42
F5 = ["OverallQual", "GrLivArea", "GarageCars", "GarageArea", "YearBuilt"]

# In Ames, NA in these columns means "feature absent", not "unknown" (data documentation)
NA_MEANS_NONE = ["Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
                 "BsmtFinType2", "FireplaceQu", "GarageType", "GarageFinish",
                 "GarageQual", "GarageCond", "PoolQC", "Fence", "MiscFeature", "MasVnrType"]


def preprocessor(use_full, scale):
    if not use_full:
        return ColumnTransformer([("num", Pipeline([
            ("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])),
            F5)])
    num = Pipeline([("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else []))
    cat = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="None")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([
        ("num", num, make_column_selector(dtype_include=np.number)),
        ("cat", cat, make_column_selector(dtype_exclude=np.number))])


def make_model(name):
    if name == "Median baseline":
        return DummyRegressor(strategy="median"), False
    if name == "Ridge":
        return Ridge(alpha=10.0), True
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=1), False
    if name == "Gradient Boosting":
        return GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3,
                                         subsample=0.8, random_state=SEED), False
    if name == "XGBoost":
        return XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
                            colsample_bytree=0.8, random_state=SEED, n_jobs=1, verbosity=0), False
    if name == "LightGBM":
        return LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=8, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.8, random_state=SEED,
                             n_jobs=1, verbose=-1), False
    raise ValueError(name)


MODELS = ["Median baseline", "Ridge", "Random Forest", "Gradient Boosting", "XGBoost", "LightGBM"]
CONFIGS = list(product(["F5", "FULL"], ["raw", "log"], ["keep", "drop"], MODELS))


def run(data_path, out_dir, chunk=0, n_chunks=1):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(data_path)
    for c in NA_MEANS_NONE:
        df[c] = df[c].fillna("None")  # semantic NA (documented), not statistical imputation
    y = df["SalePrice"].values
    X_all = df.drop(columns=["SalePrice", "Id"])
    # the 2 documented outliers (De Cock, 2011): GrLivArea > 4000 and low price
    out_mask = ((df["GrLivArea"] > 4000) & (df["SalePrice"] < 300000)).values
    assert out_mask.sum() == 2
    splits = list(RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(X_all))

    mine = [c for i, c in enumerate(CONFIGS) if i % n_chunks == chunk]
    rows = []
    sensitivity = []
    for feats, target, outl, mname in mine:
        t0 = time.time()
        X = X_all[F5] if feats == "F5" else X_all
        for fold, (tr, te) in enumerate(splits):
            if outl == "drop":
                tr = tr[~out_mask[tr]]
            model, scale = make_model(mname)
            pipe = Pipeline([("pre", preprocessor(feats == "FULL", scale)), ("m", model)])
            ytr = np.log1p(y[tr]) if target == "log" else y[tr]
            pipe.fit(X.iloc[tr], ytr)
            pred = pipe.predict(X.iloc[te])
            if target == "log":
                pred = np.expm1(pred)
            pred = np.clip(pred, 1.0, None)
            rmse = np.sqrt(mean_squared_error(y[te], pred))
            r2 = r2_score(y[te], pred)
            rows.append(dict(features=feats, target=target, outliers=outl, model=mname, fold=fold,
                             RMSE=rmse,
                             MAE=mean_absolute_error(y[te], pred),
                             R2=r2,
                             RMSLE=np.sqrt(mean_squared_error(np.log1p(y[te]), np.log1p(pred)))))
            if feats == "FULL" and target == "raw" and mname != "Median baseline":
                clean = ~out_mask[te]
                sensitivity.append(dict(
                    model=mname, outliers=outl, fold=fold, has_out=not clean.all(),
                    RMSE_all=rmse, RMSE_clean=np.sqrt(mean_squared_error(y[te][clean], pred[clean])),
                    R2_all=r2, R2_clean=r2_score(y[te][clean], pred[clean]),
                ))
        print(f"{feats:4s} {target:3s} {outl:4s} {mname:18s} {time.time()-t0:5.1f}s", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"cv_results_chunk{chunk}.csv"), index=False)
    if sensitivity:
        pd.DataFrame(sensitivity).to_csv(
            os.path.join(out_dir, f"sensitivity_chunk{chunk}.csv"), index=False,
        )


if __name__ == "__main__":
    a = sys.argv
    run(a[1], a[2], int(a[3]) if len(a) > 3 else 0, int(a[4]) if len(a) > 4 else 1)
