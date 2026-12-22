"""Aggregate CV results, run Nadeau-Bengio corrected paired t-tests, make figures/tables."""
import numpy as np, pandas as pd, os
from statistical_tests import holm, nb_test
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, OUT = "results", "results"
FIG = "figures"
os.makedirs(FIG, exist_ok=True)
d = pd.read_csv(f"{R}/cv_results_all.csv")
KEY = ["features", "target", "outliers", "model"]


# ---- Table 1: all 48 configurations --------------------------------------
g = d.groupby(KEY)
t1 = g.agg(**{f"{m}_mean": (m, "mean") for m in ["RMSE", "MAE", "R2", "RMSLE"]},
           **{f"{m}_sd": (m, "std") for m in ["RMSE", "MAE", "R2", "RMSLE"]}).reset_index()
t1.round(4).to_csv(f"{OUT}/table_all_configs.csv", index=False)

# ---- Table 2: best configuration per model --------------------------------
best = t1.loc[t1.groupby("model")["RMSE_mean"].idxmin()].sort_values("RMSE_mean")
best.round(4).to_csv(f"{OUT}/table_best_per_model.csv", index=False)

# ---- Table 3: main effect of each factor (paired, per model) --------------
MODELS = [m for m in d.model.unique() if m != "Median baseline"]
levels = {"features": ("FULL", "F5"), "target": ("log", "raw"), "outliers": ("drop", "keep")}
rows = []
for factor, (a, b) in levels.items():
    for model in MODELS:
        for metric in ["RMSE", "RMSLE"]:
            sub = d[d.model == model]
            # average over the other factors within each fold -> one paired value per fold
            pa = sub[sub[factor] == a].groupby("fold")[metric].mean()
            pb = sub[sub[factor] == b].groupby("fold")[metric].mean()
            m, t, p, ci = nb_test((pa - pb).values)   # negative = level a is better
            rows.append(dict(factor=factor, contrast=f"{a} - {b}", model=model, metric=metric,
                             mean_diff=m, t=t, p=p, ci_low=ci[0], ci_high=ci[1],
                             rel_change_pct=100 * m / pb.mean(),
                             relative_ci_low=100 * ci[0] / pb.mean(),
                             relative_ci_high=100 * ci[1] / pb.mean()))
t3 = pd.DataFrame(rows)
# Holm correction within each metric
t3["p_holm"] = np.nan
for metric, idx in t3.groupby("metric").groups.items():
    t3.loc[idx, "p_holm"] = holm(t3.loc[idx, "p"])
t3.round(5).to_csv(f"{OUT}/table_factor_effects.csv", index=False)

# ---- Table 4: pairwise model comparison (FULL features, avg over target/outliers)
sub = d[d.features == "FULL"]
per = sub.groupby(["model", "fold"])["RMSE"].mean().unstack(0)
prow = []
for i, a in enumerate(MODELS):
    for b in MODELS[i + 1:]:
        m, t, p, ci = nb_test((per[a] - per[b]).values)
        prow.append(dict(model_a=a, model_b=b, mean_diff_RMSE=m, t=t, p=p, ci_low=ci[0], ci_high=ci[1]))
t4 = pd.DataFrame(prow)
t4["p_holm"] = holm(t4["p"])
t4.round(5).to_csv(f"{OUT}/table_pairwise_models.csv", index=False)

# ---- Figures --------------------------------------------------------------
plt.rcParams.update({"font.size": 10})
# Fig 1: model x features (reference setting: raw target, keep outliers)
ref = t1[(t1.target == "raw") & (t1.outliers == "keep")]
fig, ax = plt.subplots(figsize=(8, 4.2)); w = 0.38
order_m = ["Median baseline", "Ridge", "Random Forest", "Gradient Boosting", "XGBoost", "LightGBM"]
for j, (f, lab) in enumerate([("F5", "5 selected features"), ("FULL", "All features")]):
    r = ref[ref.features == f].set_index("model").loc[order_m]
    ax.bar(np.arange(len(order_m)) + (j - 0.5) * w, r.RMSE_mean, w, yerr=r.RMSE_sd, capsize=3, label=lab)
ax.set_xticks(range(len(order_m))); ax.set_xticklabels(order_m, rotation=20, ha="right")
ax.set_ylabel("RMSE ($)  mean ± SD over 15 folds"); ax.legend(); ax.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIG}/fig1_models_by_features.png", dpi=200); plt.close()

# Fig 2: factor effects forest plot (RMSE, % change)
fe = t3[t3.metric == "RMSE"].copy()
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, (factor, (a, b)) in zip(axes, levels.items()):
    TM = [m for m in MODELS if m != "Ridge"]
    s = fe[fe.factor == factor].set_index("model").loc[TM]
    y = np.arange(len(TM))
    ax.errorbar(s.rel_change_pct, y, xerr=[s.rel_change_pct - s.relative_ci_low, s.relative_ci_high - s.rel_change_pct], fmt="o", capsize=3)
    ax.axvline(0, color="k", lw=.8); ax.set_yticks(y); ax.set_yticklabels(TM)
    ax.set_title(f"{a} vs {b}"); ax.set_xlabel("RMSE change (%)  [<0 = first is better]"); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIG}/fig2_factor_effects.png", dpi=200); plt.close()

# Fig 3: RMSE vs RMSLE for the best config of every model
fig, ax = plt.subplots(figsize=(6, 4.2))
for _, r in best.iterrows():
    ax.scatter(r.RMSLE_mean, r.RMSE_mean, s=50)
    ax.annotate(r.model, (r.RMSLE_mean, r.RMSE_mean), textcoords="offset points", xytext=(5, 4), fontsize=8)
ax.set_xlabel("RMSLE (relative error)"); ax.set_ylabel("RMSE ($)"); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIG}/fig3_rmse_vs_rmsle.png", dpi=200); plt.close()

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print("BEST PER MODEL\n", best[KEY + ["RMSE_mean", "RMSE_sd", "MAE_mean", "R2_mean", "R2_sd", "RMSLE_mean"]].round(4).to_string(index=False))
print("\nFACTOR EFFECTS (RMSE)\n", t3[t3.metric == "RMSE"][["factor", "model", "mean_diff", "rel_change_pct", "p", "p_holm"]].round(4).to_string(index=False))
print("\nFACTOR EFFECTS (RMSLE)\n", t3[t3.metric == "RMSLE"][["factor", "model", "mean_diff", "rel_change_pct", "p", "p_holm"]].round(4).to_string(index=False))
print("\nPAIRWISE MODELS (FULL)\n", t4.round(4).to_string(index=False))
