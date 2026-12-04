import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from features import make_features


def normalize_phr_recipe(recipe, feature_columns):
    """Ham phr reçetesi -> (phr tablosu, modelin kullandığı % kütle özellikleri, toplam phr)."""
    df_phr = pd.DataFrame([recipe]).reindex(columns=feature_columns, fill_value=0.0)
    total_phr = df_phr[feature_columns].sum(axis=1).iloc[0]
    df_feat = make_features(df_phr)
    return df_phr, df_feat, total_phr


def predict_recipe(model, recipe, feature_columns, target_columns):
    df_phr, df_feat, total_phr = normalize_phr_recipe(recipe, feature_columns)
    prediction = model.predict(df_feat)
    result_df = pd.DataFrame(prediction, columns=target_columns)
    return result_df, df_phr, df_feat, total_phr


def nearest_distance(X_feat, domain_X_norm):
    """Özellik uzayında, her satırın en yakın eğitim reçetesine uzaklığı."""
    X = np.atleast_2d(np.asarray(X_feat, dtype=float))
    return cdist(X, np.asarray(domain_X_norm, dtype=float)).min(axis=1)
