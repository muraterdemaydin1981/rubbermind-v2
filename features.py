import pandas as pd

# Kullanıcının girdiği ham reçete sütunları (phr)
EPDM = ["EPDM1", "EPDM2", "EPDM3", "EPDM4", "EPDM5"]
FILLERS = ["CB1", "CB2", "Oil", "White1", "White2"]
ACCEL = ["MBT80", "MBTS75", "PBS_R80", "ZBOP_ZDTP50", "ZBEC70", "CBS80", "TBzTD70", "TBBS75"]
OTHER_ACT = ["PEG", "Sasit", "Struktol_WB42_Deoflow_AP"]
RAW = EPDM + FILLERS + ["ZnO"] + OTHER_ACT + ["CaO", "S80"] + ACCEL

# Modelin gördüğü özellikler (% kütle)
FEATURES = EPDM + FILLERS + ["ZnO", "CaO", "other_act", "S_active", "accel"]

# Limitlerde kullanılan gruplar
ACTIVATOR_GROUP = ["ZnO", "PEG", "Sasit", "Struktol_WB42_Deoflow_AP", "CaO"]
CURE_GROUP = ["S80"] + ACCEL


def make_features(df_phr):
    """Ham phr tablosu -> modelin kullandığı % kütle özellikleri."""
    d = df_phr.reindex(columns=RAW, fill_value=0.0).astype(float)
    total = d.sum(axis=1).replace(0, 1.0)
    out = pd.DataFrame(index=d.index)
    for c in EPDM + FILLERS:
        out[c] = d[c] / total * 100
    out["ZnO"] = d["ZnO"] / total * 100
    out["CaO"] = d["CaO"] / total * 100
    out["other_act"] = d[OTHER_ACT].sum(axis=1) / total * 100
    out["S_active"] = 0.8 * d["S80"] / total * 100
    out["accel"] = d[ACCEL].sum(axis=1) / total * 100
    return out[FEATURES]
