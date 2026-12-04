import joblib

from features import EPDM


def load_assets():
    model = joblib.load("rubber_model.pkl")

    feature_columns = list(joblib.load("feature_columns.pkl"))   # ham reçete sütunları (phr)
    target_columns = list(joblib.load("target_columns.pkl"))

    epdm_cols = [c for c in feature_columns if c in EPDM]
    other_cols = [c for c in feature_columns if c not in epdm_cols]

    return model, feature_columns, target_columns, epdm_cols, other_cols


def load_domain():
    """Eğitim reçetelerinin uygulanabilirlik alanı. Dosya yoksa None döner."""
    try:
        return joblib.load("domain.pkl")
    except FileNotFoundError:
        return None
