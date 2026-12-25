"""Графики и внутренние проверки решения. Запуск: python checks.py"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler
from segment import NAMES, P, classify, load, merge_short

df = load()
y = merge_short(df, classify(df))
import os
os.makedirs("output", exist_ok=True)
fig_dir = "output/"

cols = {"Depth": "Глубина", "BitPosition": "Долото над забоем", "HL": "HL",
        "InletFlow": "Расход", "Turn_rotor": "Обороты ротора", "WedgePosition": "Клинья"}
fig, ax = plt.subplots(len(cols), 1, figsize=(12, 6.2), sharex=True)
for a, (c, name) in zip(ax, cols.items()):
    a.plot(df[c].values, lw=0.4, color="#2f4b66")
    a.set_ylabel(name, rotation=0, ha="right", va="center")
ax[-1].set_xlabel("номер строки")
plt.tight_layout()
plt.savefig(fig_dir + "signals.png", dpi=150)

colors = plt.get_cmap("tab10").colors[:9]
fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True, height_ratios=[3, 1.4])
ax[0].plot(df.BitPosition.values, color="black", lw=0.8)
ax[0].set_ylabel("Долото над забоем, м")
for k in range(9):
    ax[1].fill_between(np.arange(len(y)), 0, 1, where=y == k, color=colors[k], label=NAMES[k], lw=0)
ax[1].set_yticks([])
ax[1].legend(ncol=3, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=False)
plt.tight_layout()
plt.savefig(fig_dir + "segments.png", dpi=150)

day = df[(df.Time >= "2026-05-09 04:00") & (df.Time < "2026-05-09 10:00")]
fig, ax = plt.subplots(figsize=(12, 3.6))
ax.plot(day.Time, day.WedgePosition, color="#2f4b66", lw=1)
ax.axhline(0.85, color="black", ls="--", lw=0.8)
ax.axhline(0.5, color="gray", ls=":", lw=0.8)
ax.set_title("WedgePosition, 9 мая (пунктир: новый порог 0,85 и прежний 0,5)")
plt.tight_layout()
plt.savefig(fig_dir + "wedge.png", dpi=150)

# проверка 1: насколько разметка зависит от наших решений
def variant(min_sec=P["min_sec"], **kw):
    z = merge_short(df, classify(df, {**P, **kw}), min_sec)
    return adjusted_rand_score(y, z)
sens = {k: min(variant(**{k: P[k] * m}) for m in (0.7, 1.3))
        for k in ["rpm", "flow", "depth_step", "trip_delta", "speed"]}
sens["slips_0.5"] = variant(slips=0.5)
sens["slips_0.95"] = variant(slips=0.95)
sens["windows_x0.5_x2"] = min(variant(win=0.5), variant(win=2.0))
sens["min_sec_0"] = variant(min_sec=0)
sens["min_sec_120"] = variant(min_sec=120)
# проверка 2: сравнение с обычной кластеризацией GMM
feats = ["HL", "Load", "ManifoldPressure", "InletFlow", "Turn_rotor", "WedgePosition",
         "TravelingBlockPosition", "BitPosition", "ROP"]
X = RobustScaler(quantile_range=(5, 95)).fit_transform(df[feats])
gmm = GaussianMixture(9, covariance_type="diag", random_state=42, reg_covar=1e-4).fit(X[::10]).predict(X)

def stats(lab):
    n = 1 + int((np.diff(lab) != 0).sum())
    return {"segments": n, "median_len": float(np.median(np.diff(np.r_[0, np.flatnonzero(np.diff(lab)) + 1, len(lab)])))}

summary = df.assign(k=y).groupby("k")[["InletFlow", "Turn_rotor", "HL", "WedgePosition"]].median()
summary["share"] = pd.Series(y).value_counts(normalize=True)
summary.index = NAMES
res = {"sensitivity_ari": sens, "ari_vs_gmm": adjusted_rand_score(y, gmm),
       "rules": stats(y), "rules_no_merge": stats(classify(df)), "gmm": stats(gmm)}
sec = df.Time.diff().dt.total_seconds().clip(upper=10).fillna(5)
res["hours"] = (sec.groupby(y).sum() / 3600).round(1).tolist()
print(json.dumps(res, indent=2))
print(summary.round(3).to_string())
