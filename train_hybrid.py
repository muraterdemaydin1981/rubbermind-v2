"""Kullanım:  python train_hybrid.py rubbermind_clean_v2.csv
Her hedef için Ridge / ExtraTrees / RandomForest modellerini reçete-gruplu LOGO CV ile
karşılaştırır, en iyisini seçer, tüm veriyle eğitir ve uygulamanın dosyalarını üretir."""
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import RAW, make_features
from hybrid_model import HybridModel

csv = sys.argv[1] if len(sys.argv) > 1 else "rubbermind_clean_v2.csv"
df = pd.read_csv(csv)

missing = [c for c in RAW if c not in df.columns]
assert not missing, f"CSV'de eksik sütunlar: {missing}"
TARGETS = [c for c in df.columns if c not in RAW + ["comp_no", "recipe_group"]]

X_phr = df[RAW].astype(float)
X = make_features(X_phr)
groups = df["recipe_group"].values

factories = {
    "Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
    "ExtraTrees": ExtraTreesRegressor(300, random_state=0, n_jobs=-1),
    "RandomForest": RandomForestRegressor(300, random_state=0, n_jobs=-1),
}

report = {}
for name, m in factories.items():
    report[name] = {}
    for t in TARGETS:
        p = cross_val_predict(m, X.values, df[t].values, cv=LeaveOneGroupOut(), groups=groups)
        report[name][t] = r2_score(df[t], p)
report = pd.DataFrame(report)
report["best"] = report.idxmax(axis=1)
report["best_R2_LOGO"] = report[list(factories)].max(axis=1)
report.round(3).to_csv("cv_report.csv")
print(report.round(2).to_string())

models = {}
for t in TARGETS:
    m = clone(factories[report.loc[t, "best"]]).fit(X.values, df[t].values)
    if "n_jobs" in m.get_params():
        m.set_params(n_jobs=1)
    models[t] = m

joblib.dump(HybridModel(TARGETS, models), "rubber_model.pkl")
joblib.dump(RAW, "feature_columns.pkl")
joblib.dump(TARGETS, "target_columns.pkl")

# Uygulanabilirlik alanı: her reçetenin BAŞKA gruptaki en yakın reçeteye uzaklığı
D = cdist(X.values, X.values)
D[groups[:, None] == groups[None, :]] = np.inf
threshold = float(np.percentile(D.min(axis=1), 90))

# Varsayılan giriş: eğitim reçeteleri arasında medyana en yakın gerçek reçete
med = X.median().values
default_idx = int(np.argmin(np.linalg.norm(X.values - med, axis=1)))
defaults = {c: float(X_phr.iloc[default_idx][c]) for c in RAW}

joblib.dump({"X_phr": X_phr.values, "X_norm": X.values, "threshold": threshold,
             "feature_columns": RAW, "defaults": defaults}, "domain.pkl")
print(f"\nDomain threshold: {threshold:.2f}")
print("Kaydedildi: rubber_model.pkl, feature_columns.pkl, target_columns.pkl, domain.pkl, cv_report.csv")
