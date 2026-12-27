import json
import os
import re
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# --- Cek & muat file konfigurasi JSON ---
required_json = ["metadata.json", "fe_artifacts.json", "dashboard_metrics.json"]
missing_json = [
    f for f in required_json if not os.path.exists(os.path.join(MODELS_DIR, f))
]
if missing_json:
    raise FileNotFoundError(
        f"File JSON belum lengkap di '{MODELS_DIR}': {missing_json}. "
        "Jalankan 'extract_models.py' terlebih dahulu."
    )

with open(os.path.join(MODELS_DIR, "metadata.json"), "r", encoding="utf-8") as f:
    META = json.load(f)
with open(os.path.join(MODELS_DIR, "fe_artifacts.json"), "r", encoding="utf-8") as f:
    FE_ART = json.load(f)
with open(os.path.join(MODELS_DIR, "dashboard_metrics.json"), "r", encoding="utf-8") as f:
    DASHBOARD = json.load(f)

N_SPLITS = int(META["n_splits"])
BASE_RATE = float(META["base_rate"])

# --- Load semua bobot model native SEKALI saat server start (CPU-only) ---
LGB_MODELS = []
CAT_MODELS = []
XGB_MODELS = []

for i in range(N_SPLITS):
    LGB_MODELS.append(lgb.Booster(model_file=os.path.join(MODELS_DIR, f"lgb_fold{i}.txt")))

    cm = CatBoostClassifier()
    cm.load_model(os.path.join(MODELS_DIR, f"cat_fold{i}.cbm"))
    CAT_MODELS.append(cm)

    xm = xgb.XGBClassifier(enable_categorical=True, device="cpu")
    xm.load_model(os.path.join(MODELS_DIR, f"xgb_fold{i}.json"))
    XGB_MODELS.append(xm)


# --- Profil ramah awam untuk tiap model ---
MODEL_PROFILES = {
    "LightGBM": {
        "name": "LightGBM",
        "alias": "Pencari Pola Cepat",
        "color": "#2563eb",
        "analogy": "Seperti pemeriksa berpengalaman yang langsung fokus menyelidiki kelompok karyawan paling rawan terlebih dahulu (pertumbuhan pohon leaf-wise).",
        "strength": "Cepat memproses pola tajam dan kombinasi kondisi ekstrem, misalnya lembur berat sekaligus gaji kecil.",
        "watch_out": "Terkadang lebih peka terhadap kasus langka sehingga angkanya bisa sedikit lebih tajam dari model lain.",
    },
    "CatBoost": {
        "name": "CatBoost",
        "alias": "Ahli Data Kategori",
        "color": "#d97706",
        "analogy": "Seperti juri yang mengajukan rangkaian pertanyaan seragam dan adil ke seluruh karyawan (pohon simetris).",
        "strength": "Sangat stabil membaca kolom berbentuk teks/pilihan seperti jabatan, departemen, dan status kerja.",
        "watch_out": "Waktu latihnya cenderung lebih lama, tetapi prediksinya biasanya mulus dan tidak mudah melebih-lebihkan risiko.",
    },
    "XGBoost": {
        "name": "XGBoost",
        "alias": "Penganalisis Bertahap",
        "color": "#0d9488",
        "analogy": "Seperti tim auditor yang memeriksa setiap lapisan kriteria secara rapi sebelum menyimpulkan (pertumbuhan pohon level-wise).",
        "strength": "Kuat menangkap keseimbangan antara faktor angka dan kategori dengan kontrol yang baik agar tidak mudah menghafal data.",
        "watch_out": "Kadang sedikit lebih berhati-hati sehingga nilainya berada di tengah-tengah saat sinyal risiko belum terlalu kuat.",
    },
    "LogOdds_Blend": {
        "name": "Log-Odds Blend",
        "alias": "Keputusan Gabungan (Rekomendasi)",
        "color": "#334155",
        "analogy": "Seperti musyawarah dari 3 ahli di atas di mana model yang paling terbukti akurat diberi suara lebih besar.",
        "strength": "Umumnya lebih stabil dan lebih terkalibrasi dibanding mengandalkan satu model saja.",
        "watch_out": "Karena merupakan rata-rata berbobot, nilainya tidak akan melampaui prediksi tertinggi atau terendah ketiga model.",
    },
}

# --- Kamus istilah interaktif untuk orang awam ---
GLOSSARY = [
    {
        "term": "Attrition",
        "category": "HR",
        "simple": "Karyawan keluar atau mengundurkan diri dari perusahaan.",
        "example": "Jika rata-rata attrition 16%, artinya sekitar 16 dari 100 karyawan tercatat keluar.",
    },
    {
        "term": "Probabilitas Risiko",
        "category": "Prediksi",
        "simple": "Perkiraan peluang (0%–100%) seorang karyawan memiliki kemiripan pola dengan karyawan yang keluar.",
        "example": "Skor 40% berarti pada 10 karyawan berprofil mirip, sekitar 4 orang berpotensi keluar—bukan berarti pasti resign.",
    },
    {
        "term": "ROC-AUC",
        "category": "Skor Model",
        "simple": "Kemampuan model mengurutkan mana karyawan yang lebih berisiko dibanding yang lebih betah (skala 0,50–1,00).",
        "example": "Skor 0,84 berarti dari 100 pasangan acak (1 keluar, 1 bertahan), model menempatkan yang keluar lebih tinggi sekitar 84 kali.",
    },
    {
        "term": "PR-AUC",
        "category": "Skor Model",
        "simple": "Skor ketepatan khusus untuk menangkap kelompok yang jumlahnya lebih sedikit (karyawan keluar).",
        "example": "Semakin jauh di atas rata-rata attrition asli, semakin efektif model menemukan kandidat yang benar-benar rawan.",
    },
    {
        "term": "LogLoss",
        "category": "Kalibrasi",
        "simple": "Seberapa meleset angka persen prediksi model dibanding kejadian nyata (makin kecil makin jujur).",
        "example": "Jika orang yang sebenarnya keluar ditebak hanya 5%, model mendapat penalti LogLoss besar.",
    },
    {
        "term": "Brier Score",
        "category": "Kalibrasi",
        "simple": "Rata-rata selisih kuadrat antara tebakan persen dan kenyataan 0 atau 1 (makin kecil makin baik).",
        "example": "Nilai di dekat 0 berarti tebakan persen sangat dekat dengan kenyataan di lapangan.",
    },
    {
        "term": "Threshold (Batas Risiko)",
        "category": "Keputusan",
        "simple": "Garis batas untuk mengubah angka persen menjadi label 'Perlu Dipantau' atau 'Aman'.",
        "example": "Kalau batasnya 30%, karyawan dengan skor 35% akan ditandai waspada; batas lebih rendah menangkap lebih banyak risiko tetapi menambah salah alarm.",
    },
    {
        "term": "Recall (Daya Tangkap)",
        "category": "Evaluasi",
        "simple": "Dari seluruh karyawan yang benar-benar keluar, berapa persen yang berhasil terdeteksi model?",
        "example": "Recall 70% artinya 7 dari 10 karyawan yang keluar berhasil terpantau lebih awal.",
    },
    {
        "term": "Precision (Ketepatan Alarm)",
        "category": "Evaluasi",
        "simple": "Dari seluruh karyawan yang diberi label waspada, berapa persen yang benar-benar keluar?",
        "example": "Precision 50% artinya separuh dari alarm yang berbunyi adalah kasus nyata, separuhnya tetap bertahan.",
    },
    {
        "term": "Salah Alarm (False Positive)",
        "category": "Evaluasi",
        "simple": "Karyawan sebenarnya betah, tetapi oleh sistem ikut ditandai berisiko keluar.",
        "example": "Tidak selalu merugikan—biasanya berujung obrolan evaluasi rutin—tetapi memakan waktu HR jika terlalu banyak.",
    },
    {
        "term": "Terlewat (False Negative)",
        "category": "Evaluasi",
        "simple": "Karyawan ternyata keluar, tetapi sebelumnya lolos dan terbaca aman oleh sistem.",
        "example": "Risiko utamanya adalah perusahaan tidak sempat melakukan pencegahan atau penawaran ulang.",
    },
    {
        "term": "5-Fold Cross-Validation",
        "category": "Validasi",
        "simple": "Data dibagi 5 bagian dan diuji bergantian agar skor tidak sekadar bagus karena kebetulan.",
        "example": "Setiap baris data dinilai oleh model yang belum pernah melihat baris tersebut sebelumnya (Out-of-Fold).",
    },
    {
        "term": "Log-Odds Blend",
        "category": "Model",
        "simple": "Cara menggabungkan opini beberapa model di skala rasio peluang agar angka akhirnya tetap akurat.",
        "example": "Lebih tahan terhadap tebakan ekstrem dibanding sekadar merata-rata secara kasar.",
    },
]


# --- Helper Feature Engineering (identik dengan Cell 3 Colab) ---
def clean_cat_series(s: pd.Series) -> pd.Series:
    st = s.astype(str).str.strip()
    valid = s.notna() & (st != "")
    return pd.Series(np.where(valid, st, "__MISSING__"), index=s.index)


def norm_group_key(s: pd.Series, is_num: bool) -> pd.Series:
    if is_num:
        num = pd.to_numeric(s, errors="coerce")
        return pd.Series(
            np.where(num.notna(), num.round(6).astype(str), "__MISSING__"),
            index=s.index,
        )
    return clean_cat_series(s)


def safe_div(num, den) -> np.ndarray:
    a = pd.to_numeric(num, errors="coerce").to_numpy(dtype=np.float64)
    b = pd.to_numeric(den, errors="coerce").to_numpy(dtype=np.float64)
    out = np.full(len(a), np.nan, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b) & (b > 0)
    np.divide(a, b, out=out, where=mask)
    return out.astype(np.float32)


def transform_features(df_in: pd.DataFrame, artifacts: dict) -> pd.DataFrame:
    raw_cols = artifacts["raw_feature_cols"]
    cat_set = set(artifacts["cat_features"])
    bool_set = set(artifacts["bool_cols"])
    kc = artifacts["key_cols"]

    out = df_in[raw_cols].copy()

    for c in raw_cols:
        if c in bool_set:
            if pd.api.types.is_bool_dtype(out[c]):
                out[c] = out[c].astype("Float32").to_numpy(
                    dtype=np.float32, na_value=np.nan
                )
            else:
                s_low = out[c].astype(str).str.strip().str.lower()
                out[c] = np.where(
                    out[c].isna(),
                    np.nan,
                    np.where(s_low.isin({"true", "1", "1.0", "yes", "ya"}), 1.0, 0.0),
                ).astype(np.float32)
        elif c not in cat_set:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float32)

    # 1. Rasio Kompensasi & Usia
    col_inc, col_age = kc.get("income"), kc.get("age")
    col_ten, col_work = kc.get("tenure"), kc.get("total_work")
    if col_inc and col_age:
        out["income_per_age"] = safe_div(out[col_inc], out[col_age])
    if col_inc and col_ten:
        out["income_per_tenure"] = safe_div(out[col_inc], out[col_ten].clip(lower=0) + 1.0)
    if col_inc and col_work:
        out["income_per_exp"] = safe_div(out[col_inc], out[col_work].clip(lower=0) + 1.0)

    # 2. Stagnasi Karier & Loyalitas
    col_role_yrs, col_promo = kc.get("role_years"), kc.get("promo")
    if col_ten and col_work:
        out["loyalty_ratio"] = safe_div(out[col_ten], out[col_work].clip(lower=0) + 1.0)
    if col_ten and col_role_yrs:
        out["years_before_current_role"] = (out[col_ten] - out[col_role_yrs]).astype(np.float32)
        out["role_stagnation_ratio"] = safe_div(out[col_role_yrs], out[col_ten].clip(lower=0) + 1.0)
    if col_ten and col_promo:
        out["promo_stagnation_ratio"] = safe_div(out[col_promo], out[col_ten].clip(lower=0) + 1.0)

    # 3. Indeks Kepuasan Positif (normalisasi 0-1) & Stress (terpisah)
    score_mm = artifacts.get("score_minmax", {})
    if len(score_mm) >= 2:
        scaled = {}
        for c, bounds in score_mm.items():
            s = pd.to_numeric(out[c], errors="coerce")
            span = max(bounds["max"] - bounds["min"], 1e-6)
            scaled[c] = ((s - bounds["min"]) / span).clip(0.0, 1.0)
        score_df = pd.DataFrame(scaled, index=out.index)
        out["overall_score_mean"] = score_df.mean(axis=1).astype(np.float32)
        out["overall_score_std"] = score_df.std(axis=1, ddof=0).astype(np.float32)
        out["overall_score_min"] = score_df.min(axis=1).astype(np.float32)

    stress_cols = artifacts.get("stress_cols", [])
    if stress_cols:
        out["stress_score_mean"] = out[stress_cols].mean(axis=1).astype(np.float32)

    # 4. Interaksi Beban Kerja (Lembur x Jarak / Pendapatan)
    col_ot, col_dist = kc.get("overtime"), kc.get("dist")
    if col_ot:
        ot_clean = clean_cat_series(out[col_ot]).str.lower()
        ot_flag = ot_clean.isin({"yes", "y", "1", "1.0", "true", "t", "ya"}).astype(np.int8)
        out["overtime_flag"] = ot_flag
        if col_dist:
            out["overtime_x_distance"] = (ot_flag * out[col_dist]).astype(np.float32)
        if col_inc:
            out["income_if_overtime"] = (out[col_inc] / (ot_flag + 1.0)).astype(np.float32)

    # 5. Selisih & Rasio Gaji terhadap rata-rata train
    g_inc = artifacts.get("global_income_mean")
    if col_inc and g_inc is not None:
        for prefix, info in artifacts.get("group_means", {}).items():
            keys = norm_group_key(out[info["col"]], is_num=info["is_num"])
            grp_mean = keys.map(info["map"]).fillna(g_inc).astype(np.float32)
            out[f"income_diff_{prefix}"] = (out[col_inc] - grp_mean).astype(np.float32)
            out[f"income_ratio_{prefix}"] = safe_div(out[col_inc], grp_mean)

    # 6. Frequency Encoding + konversi ke category
    for c in artifacts.get("cat_features", []):
        cleaned = clean_cat_series(out[c])
        out[f"{c}_freq"] = cleaned.map(artifacts["freq_maps"][c]).fillna(0.0).astype(np.float32)
        out[c] = pd.Categorical(cleaned, categories=artifacts["cat_categories"][c])

    if artifacts.get("feature_cols"):
        out = out[artifacts["feature_cols"]]
    return out


# --- Label, Kategori Tema & Penjelasan Fitur Ramah Awam ---
def humanize_label(name: str) -> str:
    special = {
        "income_per_age": "Rasio Gaji per Usia",
        "income_per_tenure": "Rasio Gaji per Masa Kerja",
        "income_per_exp": "Rasio Gaji per Pengalaman",
        "loyalty_ratio": "Rasio Loyalitas",
        "years_before_current_role": "Lama Kerja Sebelum Peran Ini",
        "role_stagnation_ratio": "Rasio Stagnasi Jabatan",
        "promo_stagnation_ratio": "Rasio Stagnasi Promosi",
        "overall_score_mean": "Rata-rata Kepuasan & Kesejahteraan",
        "overall_score_std": "Ketimpangan Antar Skor Kepuasan",
        "overall_score_min": "Skor Kepuasan Terendah",
        "stress_score_mean": "Rata-rata Indeks Stres",
        "overtime_flag": "Status Lembur (Aktif/Tidak)",
        "overtime_x_distance": "Beban Lembur × Jarak Rumah",
        "income_if_overtime": "Gaji Efektif Saat Lembur",
        "income_diff_role": "Selisih Gaji vs Rekan Sejabatan",
        "income_ratio_role": "Rasio Gaji vs Rekan Sejabatan",
        "income_diff_dept": "Selisih Gaji vs Rata-rata Divisi",
        "income_ratio_dept": "Rasio Gaji vs Rata-rata Divisi",
        "income_diff_level": "Selisih Gaji vs Rata-rata Level",
        "income_ratio_level": "Rasio Gaji vs Rata-rata Level",
    }
    if name in special:
        return special[name]
    if name.endswith("_freq"):
        base = name[:-5]
        return f"Frekuensi Kategori: {humanize_label(base)}"
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    s = s.replace("_", " ").strip()
    return s[:1].upper() + s[1:]


def classify_domain(name: str) -> str:
    low = name.lower()
    econ_kw = (
        "income", "salary", "pay", "wage", "rate", "stock", "hike", "bonus",
        "cost", "econom", "raise", "budget", "financial", "compensation", "earning",
    )
    culture_kw = (
        "satisfaction", "balance", "culture", "environment", "involvement",
        "relationship", "overtime", "stress", "wellness", "engagement",
        "manager", "recognition", "remote", "wlb", "worklife", "team",
        "support", "flex", "mental", "moral", "fairness", "burnout", "feedback",
    )
    if any(k in low for k in econ_kw):
        return "ekonomi"
    if any(k in low for k in culture_kw):
        return "budaya"
    return "profil"


def explain_feature(name: str) -> dict:
    raw_set = set(FE_ART.get("raw_feature_cols", []))
    is_engineered = name not in raw_set
    exact = {
        "income_per_age": "Membandingkan penghasilan terhadap usia. Angka rendah dibanding rekan seusia sering memicu keinginan mencari peluang lain.",
        "income_per_tenure": "Gaji dibagi lama bekerja di perusahaan (+1). Membantu menilai apakah kompensasi terasa sepadan dengan pengabdian.",
        "income_per_exp": "Gaji dibagi total pengalaman kerja (+1). Menunjukkan daya saing kompensasi terhadap jam terbang profesional.",
        "loyalty_ratio": "Porsi total karier seseorang yang dihabiskan di perusahaan ini. Angka kecil artinya cenderung lebih sering berpindah kerja.",
        "years_before_current_role": "Berapa tahun karyawan berada di perusahaan sebelum menduduki peran sekarang.",
        "role_stagnation_ratio": "Proporsi masa kerja yang dihabiskan di peran yang sama tanpa rotasi. Terlalu tinggi dapat mengindikasikan kejenuhan.",
        "promo_stagnation_ratio": "Proporsi masa kerja tanpa kenaikan jabatan sejak promosi terakhir.",
        "overall_score_mean": "Rata-rata gabungan dari seluruh skor kepuasan, keseimbangan kerja, dan penilaian positif (disamakan ke skala 0–1).",
        "overall_score_std": "Mengukur seberapa timpang nilai kepuasan. Misal puas dengan rekan kerja tetapi sangat tidak puas dengan lingkungan.",
        "overall_score_min": "Skor kepuasan paling buruk di antara aspek kerja — satu aspek yang jatuh sering menjadi pemicu utama keluar.",
        "stress_score_mean": "Rata-rata tingkat tekanan atau stres kerja yang dirasakan.",
        "overtime_flag": "Penanda apakah karyawan rutin lembur (1) atau tidak (0).",
        "overtime_x_distance": "Gabungan status lembur dengan jarak tempuh ke kantor. Lembur ditambah perjalanan jauh mempercepat kelelahan.",
        "income_if_overtime": "Gaji yang secara kasar dibandingkan dengan beban lembur — melihat apakah lembur sepadan secara finansial.",
        "income_diff_role": "Selisih gaji karyawan terhadap rata-rata gaji di jabatan yang sama (nilai minus berarti di bawah rata-rata rekan).",
        "income_ratio_role": "Rasio gaji terhadap rekan sejabatan (1,0 = setara rata-rata; di bawah 1,0 = di bawah rata-rata).",
        "income_diff_dept": "Selisih gaji terhadap rata-rata departemen/divisi tempat karyawan bekerja.",
        "income_ratio_dept": "Rasio gaji terhadap rata-rata departemen tempat karyawan bekerja.",
        "income_diff_level": "Selisih gaji terhadap rata-rata level jabatan yang sama.",
        "income_ratio_level": "Rasio gaji terhadap rata-rata level jabatan yang sama.",
    }
    if name in exact:
        return {"text": exact[name], "source": "Fitur Turunan (Hitungan Model)"}
    if name.endswith("_freq"):
        base_lbl = humanize_label(name[:-5])
        return {
            "text": f"Seberapa sering nilai '{base_lbl}' milik karyawan ini muncul di data (kelompok umum vs langka).",
            "source": "Fitur Turunan (Frekuensi Data)",
        }

    low = name.lower()
    if any(k in low for k in ("income", "salary", "pay", "wage", "earning")):
        txt = "Besaran penghasilan atau gaji karyawan — salah satu pertimbangan ekonomi paling utama saat bertahan atau pindah kerja."
    elif "hike" in low or "raise" in low or "bonus" in low:
        txt = "Persentase kenaikan gaji atau bonus yang diterima karyawan sebagai sinyal penghargaan finansial."
    elif "stock" in low:
        txt = "Kepemilikan hak saham atau insentif jangka panjang yang biasanya mengikat loyalitas karyawan."
    elif "rate" in low and ("hour" in low or "day" in low or "daily" in low or "month" in low):
        txt = "Tarif kompensasi berdasarkan jam, hari, atau bulan kerja."
    elif "overtime" in low:
        txt = "Apakah karyawan sering bekerja melebihi jam kerja normal — berkaitan erat dengan kelelahan kerja."
    elif "satisfaction" in low:
        txt = "Tingkat kepuasan karyawan pada aspek pekerjaan atau lingkungan terkait."
    elif "balance" in low or "wlb" in low:
        txt = "Keseimbangan antara tuntutan pekerjaan dan waktu kehidupan pribadi."
    elif "stress" in low or "burnout" in low:
        txt = "Tingkat tekanan psikologis atau kelelahan kerja yang dialami."
    elif "distance" in low or "commute" in low:
        txt = "Jarak tempuh antara tempat tinggal dan lokasi kerja yang memengaruhi energi serta biaya transportasi."
    elif "promotion" in low:
        txt = "Rentang waktu sejak kenaikan jabatan terakhir — terlalu lama dapat menurunkan motivasi."
    elif "tenure" in low or "company" in low or "years" in low:
        txt = "Durasi pengalaman atau masa pengabdian karyawan pada perusahaan/peran."
    elif "age" in low:
        txt = "Usia karyawan yang sering berkorelasi dengan fase karier dan kebutuhan stabilitas."
    elif "department" in low or "role" in low or "level" in low:
        txt = "Posisi, departemen, atau jenjang jabatan tempat karyawan berkarya."
    else:
        txt = f"Informasi '{humanize_label(name)}' yang digunakan model untuk mengenali pola perbedaan karyawan bertahan dan keluar."

    return {
        "text": txt,
        "source": "Fitur Turunan (Hitungan Model)" if is_engineered else "Data Asli Input Karyawan",
    }


def fmt_input_val(val) -> str:
    if val is None or val == "":
        return "0"
    try:
        num = float(val)
        return str(int(num)) if num.is_integer() else f"{num:.2f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return str(val)


def build_form_fields() -> list[dict]:
    bool_set = set(FE_ART.get("bool_cols", []))
    cat_set = set(FE_ART.get("cat_features", []))
    cat_cats = FE_ART.get("cat_categories", {})
    defaults = FE_ART.get("raw_defaults", {})
    score_mm = FE_ART.get("score_minmax", {})

    fields = []
    for col in FE_ART["raw_feature_cols"]:
        default_val = defaults.get(col, "")
        hint_info = explain_feature(col)
        bounds = score_mm.get(col)
        min_val = bounds["min"] if bounds else None
        max_val = bounds["max"] if bounds else None

        if col in bool_set:
            ftype = "bool"
            options = [
                {"value": "0", "label": "Tidak (0)"},
                {"value": "1", "label": "Ya (1)"},
            ]
            default_fmt = "1" if str(default_val).strip().lower() in ("1", "1.0", "true", "yes") else "0"
        elif col in cat_set:
            ftype = "select"
            raw_opts = cat_cats.get(col, [])
            options = [
                {"value": o, "label": "Tidak Diketahui" if o == "__MISSING__" else o}
                for o in raw_opts
            ]
            default_fmt = str(default_val)
        else:
            ftype = "number"
            options = []
            default_fmt = fmt_input_val(default_val)

        fields.append({
            "name": col,
            "label": humanize_label(col),
            "type": ftype,
            "default": default_fmt,
            "options": options,
            "domain": classify_domain(col),
            "hint": hint_info["text"],
            "min_val": min_val,
            "max_val": max_val,
        })
    return fields


def find_cat_option(col: str, target_words: tuple[str, ...]):
    if col in set(FE_ART.get("bool_cols", [])):
        if any(w in ("yes", "ya", "true", "1") for w in target_words):
            return "1"
        return "0"
    opts = FE_ART.get("cat_categories", {}).get(col, [])
    for o in opts:
        if o.strip().lower() in target_words:
            return o
    for o in opts:
        if any(w in o.strip().lower() for w in target_words):
            return o
    return None


def build_scenarios() -> list[dict]:
    """Membuat tombol skenario 1-klik secara aman berdasarkan kolom aktual dataset."""
    defaults = FE_ART.get("raw_defaults", {})
    kc = FE_ART.get("key_cols", {})
    score_mm = FE_ART.get("score_minmax", {})
    bool_set = set(FE_ART.get("bool_cols", []))
    cat_set = set(FE_ART.get("cat_features", []))

    def clean_dict(vals: dict) -> dict:
        out = {}
        for k, v in vals.items():
            if k in bool_set:
                out[k] = "1" if str(v).strip().lower() in ("1", "1.0", "true", "yes") else "0"
            elif k in cat_set:
                out[k] = str(v)
            else:
                out[k] = fmt_input_val(v)
        return out

    # Skenario 1: Profil Rata-rata
    scenarios = [
        {
            "id": "baseline",
            "title": "Profil Rata-Rata",
            "subtitle": "Gunakan nilai tengah/umum dari seluruh data karyawan sebagai titik awal.",
            "badge": "Pembanding",
            "values": clean_dict(defaults),
        }
    ]

    # Skenario 2: Tekanan Ekonomi & Lembur Tinggi
    high_risk = dict(defaults)
    col_inc = kc.get("income")
    if col_inc and isinstance(defaults.get(col_inc), (int, float)):
        base_inc = float(FE_ART.get("global_income_mean") or defaults[col_inc])
        high_risk[col_inc] = max(0, round(base_inc * 0.55))
    col_ot = kc.get("overtime")
    if col_ot:
        opt_yes = find_cat_option(col_ot, ("yes", "ya", "true", "1"))
        if opt_yes is not None:
            high_risk[col_ot] = opt_yes
    col_dist = kc.get("dist")
    if col_dist and isinstance(defaults.get(col_dist), (int, float)):
        high_risk[col_dist] = round(max(float(defaults[col_dist]) * 2.0, 20.0))
    for sc, b in score_mm.items():
        high_risk[sc] = b["min"]
    col_promo = kc.get("promo")
    if col_promo and isinstance(defaults.get(col_promo), (int, float)):
        high_risk[col_promo] = round(max(float(defaults[col_promo]) * 2.0, 5.0))
    scenarios.append({
        "id": "high_pressure",
        "title": "Gaji Rendah & Lembur Berat",
        "subtitle": "Simulasi kombinasi faktor ekonomi ketat, jam lembur aktif, dan kepuasan rendah.",
        "badge": "Uji Risiko Tinggi",
        "values": clean_dict(high_risk),
    })

    # Skenario 3: Kompensasi & Budaya Nyaman
    low_risk = dict(defaults)
    if col_inc and isinstance(defaults.get(col_inc), (int, float)):
        base_inc = float(FE_ART.get("global_income_mean") or defaults[col_inc])
        low_risk[col_inc] = round(base_inc * 1.55)
    if col_ot:
        opt_no = find_cat_option(col_ot, ("no", "tidak", "false", "0"))
        if opt_no is not None:
            low_risk[col_ot] = opt_no
    if col_dist and isinstance(defaults.get(col_dist), (int, float)):
        low_risk[col_dist] = round(max(1.0, float(defaults[col_dist]) * 0.4))
    for sc, b in score_mm.items():
        low_risk[sc] = b["max"]
    if col_promo and isinstance(defaults.get(col_promo), (int, float)):
        low_risk[col_promo] = 1
    scenarios.append({
        "id": "comfortable",
        "title": "Gaji Kuat & Budaya Nyaman",
        "subtitle": "Simulasi kompensasi di atas rata-rata, tanpa lembur, dan skor kepuasan optimal.",
        "badge": "Uji Risiko Rendah",
        "values": clean_dict(low_risk),
    })

    return scenarios


def analyze_drivers(row: dict) -> list[dict]:
    """Catatan transparan membandingkan input pengguna terhadap rata-rata/default data training."""
    drivers = []
    kc = FE_ART.get("key_cols", {})
    defaults = FE_ART.get("raw_defaults", {})
    score_mm = FE_ART.get("score_minmax", {})

    # 1. Pendapatan vs rata-rata data / grup jabatan
    col_inc = kc.get("income")
    if col_inc and col_inc in row:
        try:
            inc_val = float(row[col_inc])
            ref_label = "rata-rata seluruh karyawan"
            ref_val = float(FE_ART.get("global_income_mean") or defaults.get(col_inc, 0))
            role_info = FE_ART.get("group_means", {}).get("role")
            if role_info and role_info["col"] in row:
                rk = norm_group_key(pd.Series([row[role_info["col"]]]), is_num=role_info["is_num"]).iloc[0]
                if rk in role_info["map"]:
                    ref_val = float(role_info["map"][rk])
                    ref_label = f"rata-rata jabatan '{rk}'"

            if ref_val > 0:
                ratio = inc_val / ref_val
                diff_pct = (ratio - 1.0) * 100.0
                if ratio < 0.85:
                    drivers.append({
                        "domain": "ekonomi",
                        "status": "risiko",
                        "title": "Kompensasi di bawah rata-rata",
                        "detail": f"Nilai {humanize_label(col_inc)} ({inc_val:,.0f}) sekitar {abs(diff_pct):.0f}% lebih rendah dari {ref_label} ({ref_val:,.0f}).",
                    })
                elif ratio > 1.15:
                    drivers.append({
                        "domain": "ekonomi",
                        "status": "pelindung",
                        "title": "Kompensasi kompetitif",
                        "detail": f"Nilai {humanize_label(col_inc)} ({inc_val:,.0f}) sekitar {diff_pct:.0f}% di atas {ref_label} ({ref_val:,.0f}).",
                    })
        except (TypeError, ValueError):
            pass

    # 2. Lembur
    col_ot = kc.get("overtime")
    if col_ot and col_ot in row:
        s_ot = str(row[col_ot]).strip().lower()
        if s_ot in ("yes", "y", "1", "1.0", "true", "t", "ya"):
            drivers.append({
                "domain": "budaya",
                "status": "risiko",
                "title": "Lembur sedang aktif",
                "detail": "Karyawan dengan jam lembur rutin umumnya lebih rentan mengalami kelelahan kerja (burnout).",
            })
        elif s_ot in ("no", "n", "0", "0.0", "false", "f", "tidak"):
            drivers.append({
                "domain": "budaya",
                "status": "pelindung",
                "title": "Tidak ada lembur rutin",
                "detail": "Jam kerja terkendali membantu menjaga keseimbangan kerja dan kehidupan pribadi.",
            })

    # 3. Rata-rata kepuasan positif (skala 0-1)
    if score_mm:
        norm_scores = []
        low_names = []
        for sc, b in score_mm.items():
            try:
                v = float(row[sc])
                span = max(b["max"] - b["min"], 1e-6)
                ns = max(0.0, min(1.0, (v - b["min"]) / span))
                norm_scores.append(ns)
                if ns <= 0.35:
                    low_names.append(humanize_label(sc))
            except (TypeError, ValueError):
                pass
        if norm_scores:
            avg_ns = float(np.mean(norm_scores))
            if avg_ns <= 0.40:
                detail = f"Rata-rata indikator kepuasan berada di {avg_ns*100:.0f}% dari skala tertinggi."
                if low_names:
                    detail += f" Perlu perhatian khusus pada: {', '.join(low_names[:3])}."
                drivers.append({
                    "domain": "budaya",
                    "status": "risiko",
                    "title": "Indikator kepuasan kerja rendah",
                    "detail": detail,
                })
            elif avg_ns >= 0.72:
                drivers.append({
                    "domain": "budaya",
                    "status": "pelindung",
                    "title": "Indikator kepuasan kerja baik",
                    "detail": f"Rata-rata skor kepuasan mencapai {avg_ns*100:.0f}% dari skala tertinggi di data.",
                })

    # 4. Stagnasi promosi
    col_promo = kc.get("promo")
    if col_promo and col_promo in row and isinstance(defaults.get(col_promo), (int, float)):
        try:
            p_val = float(row[col_promo])
            p_def = float(defaults[col_promo])
            if p_val >= max(p_def + 2.0, 4.0):
                drivers.append({
                    "domain": "profil",
                    "status": "risiko",
                    "title": "Lama belum mendapat promosi",
                    "detail": f"Angka {humanize_label(col_promo)} ({p_val:g}) lebih tinggi dari nilai tengah data ({p_def:g}).",
                })
        except (TypeError, ValueError):
            pass

    # 5. Jarak tempuh
    col_dist = kc.get("dist")
    if col_dist and col_dist in row and isinstance(defaults.get(col_dist), (int, float)):
        try:
            d_val = float(row[col_dist])
            d_def = float(defaults[col_dist])
            if d_val >= max(d_def * 1.8, 15.0):
                drivers.append({
                    "domain": "profil",
                    "status": "risiko",
                    "title": "Jarak rumah relatif jauh",
                    "detail": f"Nilai {humanize_label(col_dist)} ({d_val:g}) cukup tinggi dibanding nilai tengah ({d_def:g}).",
                })
        except (TypeError, ValueError):
            pass

    if not drivers:
        drivers.append({
            "domain": "profil",
            "status": "info",
            "title": "Profil dekat dengan rata-rata data",
            "detail": "Tidak ada indikator ekstrem dibanding nilai tengah data training. Coba ubah gaji, lembur, atau skor kepuasan untuk melihat respons model.",
        })

    return drivers


def build_model_narratives(p_map: dict, p_final: float) -> dict:
    narratives = {}
    base_pct = BASE_RATE * 100.0
    for key in ("LightGBM", "CatBoost", "XGBoost"):
        pct = p_map[key] * 100.0
        diff = pct - (p_final * 100.0)
        ratio = pct / max(base_pct, 1e-6)
        if abs(diff) < 2.0:
            stance = "sejalan dengan keputusan gabungan"
        elif diff > 0:
            stance = f"sedikit lebih waspada (+{diff:.1f} poin dari gabungan)"
        else:
            stance = f"sedikit lebih tenang ({diff:.1f} poin dari gabungan)"

        narratives[key] = (
            f"{MODEL_PROFILES[key]['alias']} menilai peluang attrition sebesar {pct:.1f}% "
            f"({ratio:.1f}× rata-rata data), sehingga posisinya {stance}."
        )

    final_pct = p_final * 100.0
    w = META["blend_weights"]
    top_model = max(
        [("LightGBM", w["lgb"]), ("CatBoost", w["cat"]), ("XGBoost", w["xgb"])],
        key=lambda x: x[1],
    )
    narratives["LogOdds_Blend"] = (
        f"Hasil akhir {final_pct:.1f}% menggabungkan suara ketiga model secara berbobot, "
        f"dengan porsi terbesar pada {top_model[0]} ({top_model[1]*100:.1f}%)."
    )
    return narratives


def count_changed_fields(payload: dict) -> int:
    changed = 0
    defaults = FE_ART.get("raw_defaults", {})
    bool_set = set(FE_ART.get("bool_cols", []))
    cat_set = set(FE_ART.get("cat_features", []))
    for col in FE_ART["raw_feature_cols"]:
        val = payload.get(col)
        if val is None or (isinstance(val, str) and val.strip() == ""):
            continue
        dv = defaults.get(col)
        if col in bool_set:
            nv = "1" if str(val).strip().lower() in ("1", "1.0", "true", "yes") else "0"
            ndv = "1" if str(dv).strip().lower() in ("1", "1.0", "true", "yes") else "0"
            if nv != ndv:
                changed += 1
        elif col in cat_set:
            if str(val).strip() != str(dv).strip():
                changed += 1
        else:
            try:
                if abs(float(val) - float(dv)) > 1e-6:
                    changed += 1
            except (TypeError, ValueError):
                pass
    return changed


# --- Siapkan data dashboard terstruktur ---
FORM_FIELDS = build_form_fields()
SCENARIOS = build_scenarios()

FI_TAGGED = {}
THEME_SHARE = {}
for model_name, items in DASHBOARD.get("feature_importance_top15", {}).items():
    tagged = []
    totals = {"ekonomi": 0.0, "budaya": 0.0, "profil": 0.0}
    for it in items:
        dom = classify_domain(it["feature"])
        info = explain_feature(it["feature"])
        totals[dom] += float(it["importance_pct"])
        tagged.append({
            **it,
            "label": humanize_label(it["feature"]),
            "domain": dom,
            "explanation": info["text"],
            "source": info["source"],
        })
    FI_TAGGED[model_name] = tagged
    s_tot = sum(totals.values()) or 1.0
    THEME_SHARE[model_name] = {k: round(v / s_tot * 100.0, 1) for k, v in totals.items()}

DASHBOARD["feature_importance_top15"] = FI_TAGGED
DASHBOARD["theme_share_top15"] = THEME_SHARE


def predict_single(payload: dict) -> dict:
    row = {}
    for c in FE_ART["raw_feature_cols"]:
        val = payload.get(c)
        if val is None or (isinstance(val, str) and val.strip() == ""):
            row[c] = FE_ART["raw_defaults"][c]
        else:
            row[c] = val

    df_feat = transform_features(pd.DataFrame([row]), FE_ART)

    for te_name, info in META.get("te_maps", {}).items():
        key = "___".join(
            str(df_feat[c].iloc[0]).strip() if pd.notna(df_feat[c].iloc[0]) else "__MISSING__"
            for c in info["cols"]
        )
        df_feat[te_name] = np.float32(info["map"].get(key, info["global_mean"]))

    df_feat = df_feat[META["feature_cols"]]

    df_gb = df_feat.copy()
    df_cb = df_feat.copy()
    for c in META["cat_cols"]:
        s = df_feat[c].astype("object").where(df_feat[c].notna(), "__MISSING__").astype(str)
        df_gb[c] = pd.Categorical(s, categories=META["cat_categories"][c])
        df_cb[c] = s

    p_lgb = float(np.mean([m.predict(df_gb)[0] for m in LGB_MODELS]))
    p_cat = float(np.mean([m.predict_proba(df_cb)[0, 1] for m in CAT_MODELS]))
    p_xgb = float(np.mean([m.predict_proba(df_gb)[0, 1] for m in XGB_MODELS]))

    probs = np.clip([p_lgb, p_cat, p_xgb], 1e-6, 1.0 - 1e-6)
    logits = np.log(probs / (1.0 - probs))
    w = META["blend_weights"]
    z = w["lgb"] * logits[0] + w["cat"] * logits[1] + w["xgb"] * logits[2]
    p_final = float(1.0 / (1.0 + np.exp(-np.clip(z, -500, 500))))

    p_map = {"LightGBM": p_lgb, "CatBoost": p_cat, "XGBoost": p_xgb}
    spread_pct = (max(p_map.values()) - min(p_map.values())) * 100.0
    hi_m = max(p_map, key=p_map.get)
    lo_m = min(p_map, key=p_map.get)

    if spread_pct < 5.0:
        agreement = {
            "status": "agree",
            "title": "Ketiga model sangat sepakat",
            "detail": f"Selisih tebakan tertinggi ({hi_m}) dan terendah ({lo_m}) hanya {spread_pct:.1f} poin persen — sinyal pola data konsisten.",
        }
    elif spread_pct < 12.0:
        agreement = {
            "status": "moderate",
            "title": "Cukup sepakat (beda tipis)",
            "detail": f"{hi_m} sedikit lebih tinggi dari {lo_m} dengan selisih {spread_pct:.1f} poin persen. Gunakan nilai gabungan sebagai acuan utama.",
        }
    else:
        agreement = {
            "status": "split",
            "title": "Pendapat ketiga model berbeda cukup jauh",
            "detail": f"Selisih antara {hi_m} ({p_map[hi_m]*100:.1f}%) dan {lo_m} ({p_map[lo_m]*100:.1f}%) mencapai {spread_pct:.1f} poin. Profil seperti ini punya sinyal campuran, jadi perlu pemeriksaan manusia lebih teliti.",
        }

    th = META["risk_thresholds"]
    ratio_to_base = p_final / max(BASE_RATE, 1e-6)
    drivers = analyze_drivers(row)
    has_econ_risk = any(d["domain"] == "ekonomi" and d["status"] == "risiko" for d in drivers)
    has_culture_risk = any(d["domain"] == "budaya" and d["status"] == "risiko" for d in drivers)

    if p_final < th["low_max"]:
        level, badge = "Rendah", "low"
        headline = "Profil ini terlihat relatif aman dibanding rata-rata."
        advice = "Risiko keluar berada di bawah rata-rata data. Fokus pada menjaga konsistensi lingkungan kerja dan apresiasi berkala."
        actions = [
            "Pertahankan ritme kerja dan kejelasan komunikasi dengan atasan.",
            "Lakukan evaluasi rutin tahunan agar daya saing gaji tidak tertinggal.",
        ]
    elif p_final < th["medium_max"]:
        level, badge = "Sedang", "medium"
        headline = "Ada tanda awal risiko keluar yang patut dipantau."
        advice = "Peluang attrition sudah melampaui rata-rata. Sebaiknya mulai cek aspek imbalan dan kenyamanan kerja sebelum menjadi keputusan resign."
        actions = [
            "Jadwalkan sesi ngobrol ringan (1-on-1) untuk mengetahui hambatan harian.",
        ]
        if has_econ_risk:
            actions.append("Tinjau ulang paket gaji/bonus dibanding posisi serupa di perusahaan.")
        if has_culture_risk:
            actions.append("Kurangi beban lembur sementara dan perbaiki keseimbangan kerja.")
        if not (has_econ_risk or has_culture_risk):
            actions.append("Diskusikan peluang pengembangan karier atau rotasi peran dalam 6 bulan ke depan.")
    else:
        level, badge = "Tinggi", "high"
        headline = "Risiko tinggi — butuh perhatian prioritas."
        advice = "Profil ini sangat menyerupai pola karyawan yang akhirnya keluar pada data historis. Jangan tunda dialog evaluasi."
        actions = [
            "Prioritaskan pertemuan langsung antara atasan dan HR untuk menggali keluhan utama.",
        ]
        if has_econ_risk:
            actions.append("Susun penyesuaian kompensasi, insentif, atau jalur kenaikan gaji yang transparan.")
        if has_culture_risk:
            actions.append("Evaluasi distribusi tugas untuk memangkas lembur berlebih dan stres kerja.")
        actions.append("Gunakan fitur Simulasi What-If di bawah: coba naikkan gaji atau matikan lembur untuk melihat dampaknya pada skor.")

    return {
        "probability": round(p_final, 4),
        "probability_pct": round(p_final * 100, 2),
        "base_rate_pct": round(BASE_RATE * 100, 2),
        "ratio_to_base": round(ratio_to_base, 2),
        "risk_level": level,
        "risk_badge": badge,
        "headline": headline,
        "advice": advice,
        "action_steps": actions,
        "agreement": agreement,
        "drivers": drivers,
        "model_narratives": build_model_narratives(p_map, p_final),
        "thresholds": th,
        "changed_count": count_changed_fields(payload),
        "breakdown": {
            "LightGBM": round(p_lgb * 100, 2),
            "CatBoost": round(p_cat * 100, 2),
            "XGBoost": round(p_xgb * 100, 2),
            "LogOdds_Blend": round(p_final * 100, 2),
        },
    }


app = Flask(__name__)


@app.route("/")
def index():
    meta_summary = {
        "base_rate": META["base_rate"],
        "base_rate_pct": round(BASE_RATE * 100, 2),
        "n_splits": N_SPLITS,
        "total_raw_features": len(META["raw_feature_cols"]),
        "total_final_features": len(META["feature_cols"]),
        "risk_thresholds": META["risk_thresholds"],
        "lib_versions": META.get("lib_versions", {}),
    }
    return render_template(
        "index.html",
        meta_summary=meta_summary,
        dashboard=DASHBOARD,
        form_fields=FORM_FIELDS,
        model_profiles=MODEL_PROFILES,
        scenarios=SCENARIOS,
        glossary=GLOSSARY,
    )


@app.route("/api/metrics")
def api_metrics():
    return jsonify(DASHBOARD)


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or request.form.to_dict()
    try:
        return jsonify(predict_single(payload))
    except Exception as exc:
        return jsonify({"error": f"Gagal memproses prediksi: {exc}"}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)