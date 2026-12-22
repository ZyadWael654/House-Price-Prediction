"""Corrected paired tests for outlier handling on clean test rows + SHAP for the best model."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import shap
from sklearn.pipeline import Pipeline
import run_experiments as E
from statistical_tests import holm, nb_test

r = pd.read_csv("results/sensitivity_folds.csv")
rows = []
for m in r.model.unique():
    a = r[(r.model == m) & (r.outliers == "drop")].sort_values("fold").RMSE_clean.values
    b = r[(r.model == m) & (r.outliers == "keep")].sort_values("fold").RMSE_clean.values
    mean, t, p, ci = nb_test(a - b)
    rows.append(dict(model=m, rmse_keep=b.mean(), rmse_drop=a.mean(), diff=mean,
                     rel_pct=100 * mean / b.mean(), t=t, p=p, ci_low=ci[0], ci_high=ci[1]))
t = pd.DataFrame(rows)
t["p_holm"] = holm(t["p"])
t.round(4).to_csv("results/table_outlier_clean_eval.csv", index=False)
print(t.round(4).to_string(index=False))

# Fig 4: outlier handling evaluated on clean rows
fig, ax = plt.subplots(figsize=(7, 3.8)); w = .38; ms = list(t.model)
ax.bar(np.arange(len(ms)) - w/2, t.rmse_keep, w, label="Keep outliers in training")
ax.bar(np.arange(len(ms)) + w/2, t.rmse_drop, w, label="Drop 2 outliers from training")
ax.set_xticks(range(len(ms))); ax.set_xticklabels(ms, rotation=15, ha="right"); ax.set_ylim(15000, None)
ax.set_ylabel("RMSE ($) on clean test rows"); ax.legend(); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig("figures/fig4_outlier_clean_eval.png", dpi=200); plt.close()

# SHAP on best model (Gradient Boosting, all features, raw target, keep) fitted on all data
df = pd.read_csv("data/train.csv")
for c in E.NA_MEANS_NONE: df[c] = df[c].fillna("None")
y = df.SalePrice.values; X = df.drop(columns=["SalePrice", "Id"])
model, _ = E.make_model("Gradient Boosting")
pipe = Pipeline([("pre", E.preprocessor(True, False)), ("m", model)]).fit(X, y)
Xt = pipe.named_steps["pre"].transform(X)
names = [n.split("__", 1)[1] for n in pipe.named_steps["pre"].get_feature_names_out()]
sv = shap.TreeExplainer(pipe.named_steps["m"]).shap_values(Xt)
imp = pd.Series(np.abs(sv).mean(0), index=names).sort_values(ascending=False)
imp.head(20).round(1).to_csv("results/shap_top20.csv", header=["mean_abs_shap"])
print("\nTop-15 mean |SHAP| ($):\n", imp.head(15).round(0).to_string())
plt.figure(figsize=(7, 5)); shap.summary_plot(sv, pd.DataFrame(Xt, columns=names), max_display=15, show=False)
plt.tight_layout(); plt.savefig("figures/fig5_shap_summary.png", dpi=200); plt.close()
