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


# Arayüzde gösterilen hammadde adları
LABELS = {
    "EPDM1": "EPDM1 · N4570", "EPDM2": "EPDM2 · K9950C", "EPDM3": "EPDM3 · N4725",
    "EPDM4": "EPDM4 · N4545", "EPDM5": "EPDM5 · N4520",
    "CB1": "CB1 · Purex HS22", "CB2": "CB2 · N550",
    "Oil": "Yağ (Oil)",
    "White1": "White1 · Microns TC2", "White2": "White2 · Silitin N85",
    "ZnO": "ZnO Detamaso", "Sasit": "Stearik asit (Sasit)", "PEG": "PEG",
    "Struktol_WB42_Deoflow_AP": "Struktol WB 42 / Deoflow AP", "CaO": "CaO (nem tutucu)",
    "S80": "S 80 (kükürt)", "MBT80": "MBT 80", "MBTS75": "MBTS 75", "PBS_R80": "PBS-R 80",
    "ZBOP_ZDTP50": "ZBOP/ZDTP 50", "ZBEC70": "ZBEC 70", "CBS80": "CBS 80",
    "TBzTD70": "TBzTD 70", "TBBS75": "TBBS 75",
}

# Arayüzde gruplama
GROUPS = [
    ("Polimer", EPDM),
    ("Karbon siyahı", ["CB1", "CB2"]),
    ("Yağ", ["Oil"]),
    ("Beyaz dolgu", ["White1", "White2"]),
    ("Aktivatör ve katkılar", ["ZnO", "Sasit", "PEG", "Struktol_WB42_Deoflow_AP", "CaO"]),
    ("Kür sistemi", ["S80"] + ACCEL),
]
