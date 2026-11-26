"""
train_models.py
===============
Entraîne et sauvegarde les 10 modèles (5 datasets x K-means / CAH) dans models/.
Démarche des notebooks : normalize (L2) -> K-means ou CAH (linkage average).
Wheat Seeds est utilisé sans normalisation, comme dans son notebook.

Usage :  python train_models.py
"""
import io
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import normalize

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# k = nombre de clusters (repris des notebooks) ; scaling : "l2" = normalize, "none" = données brutes
DATASETS = {
    "iris":     {"label": "Iris",        "file": "iris.csv",         "target": "Species", "k": {"kmeans": 3, "cah": 2}, "scaling": "l2"},
    "wine":     {"label": "Wine",        "file": "wine.csv",         "target": "Class",   "k": {"kmeans": 3, "cah": 2}, "scaling": "l2"},
    "customer": {"label": "Customer",    "file": "Customer.csv",     "target": None,      "k": {"kmeans": 3, "cah": 2}, "scaling": "l2"},
    "wheat":    {"label": "Wheat Seeds", "file": "wheat_seeds.csv",  "target": None,      "k": {"kmeans": 4, "cah": 4}, "scaling": "none"},
    "raisin":   {"label": "Raisin",      "file": "Raisin.xlsx",      "target": "Class",   "k": {"kmeans": 2, "cah": 2}, "scaling": "l2"},
}
ALGOS = {"kmeans": "K-means", "cah": "CAH"}


# --------------------------------------------------------------------------- #
# Données
# --------------------------------------------------------------------------- #
def clean_col(c):
    return re.sub(r"\s+", " ", str(c)).strip()


def available_datasets():
    return [k for k, c in DATASETS.items() if (DATA_DIR / c["file"]).exists()]


def load_dataset(key):
    path = DATA_DIR / DATASETS[key]["file"]
    df = pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path)
    df.columns = [clean_col(c) for c in df.columns]
    return df.dropna().reset_index(drop=True)


def get_features(df, target):
    """Variables numériques utilisées pour le clustering (la classe connue est exclue)."""
    return [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c])]


def prep(X, scaling):
    X = np.asarray(X, dtype=float)
    return normalize(X) if scaling == "l2" else X


# --------------------------------------------------------------------------- #
# Noms des clusters
# --------------------------------------------------------------------------- #
def name_clusters(df, features, target, labels):
    clusters = sorted(int(c) for c in np.unique(labels))
    if target is not None and target in df.columns:          # classe majoritaire du cluster
        y = df[target].astype(str).values
        out = {}
        for c in clusters:
            vals, counts = np.unique(y[labels == c], return_counts=True)
            out[c] = f"proche de « {vals[counts.argmax()]} »"
        return out
    if "Customer Value" in features and len(clusters) in (2, 3):   # segmentation clients
        order = list(df.groupby(labels)["Customer Value"].mean().sort_values().index)
        tags = (["non fidèle", "fidèle"] if len(clusters) == 2
                else ["non fidèle", "fidèle standard", "fidèle à forte valeur"])
        return {int(c): f"client {t}" for c, t in zip(order, tags)}
    return {c: f"cluster {c}" for c in clusters}


# --------------------------------------------------------------------------- #
# Entraînement / chargement
# --------------------------------------------------------------------------- #
def model_path(key, algo):
    return MODELS_DIR / f"{key}_{algo}.joblib"


def train_one(key, algo):
    cfg = DATASETS[key]
    df = load_dataset(key)
    features = get_features(df, cfg["target"])
    k = cfg["k"][algo]
    xn = prep(df[features].values, cfg["scaling"])

    if algo == "kmeans":
        model = KMeans(n_clusters=k, init="random", max_iter=500, n_init=10, random_state=42).fit(xn)
        labels, centroids = model.labels_, model.cluster_centers_
    else:
        model = AgglomerativeClustering(n_clusters=k, linkage="average")
        labels = model.fit_predict(xn)
        # la CAH n'a pas de predict : on prédit avec le centroïde le plus proche
        centroids = np.array([xn[labels == c].mean(axis=0) for c in range(k)])

    bundle = {
        "dataset": key, "algo": algo, "k": k, "scaling": cfg["scaling"],
        "features": features, "model": model, "centroids": centroids,
        "names": name_clusters(df, features, cfg["target"], labels),
        "medians": df[features].median().to_dict(),
        "silhouette": float(silhouette_score(xn, labels)),
        "ari": (float(adjusted_rand_score(df[cfg["target"]].astype(str), labels))
                if cfg["target"] else None),
        "sizes": np.bincount(labels).tolist(),
        "sklearn_version": sklearn.__version__,
    }
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, model_path(key, algo))
    return bundle


def ensure_bundle(key, algo):
    """Charge le .joblib ; le ré-entraîne s'il est absent, illisible, d'une autre version
    de scikit-learn ou d'un autre K."""
    path = model_path(key, algo)
    if path.exists():
        try:
            b = joblib.load(path)
            if (b.get("sklearn_version") == sklearn.__version__
                    and b.get("k") == DATASETS[key]["k"][algo]):
                return b
        except Exception:
            pass
    return train_one(key, algo)


# --------------------------------------------------------------------------- #
# Prédiction
# --------------------------------------------------------------------------- #
def predict(bundle, X):
    """X : DataFrame contenant les variables du modèle. Renvoie (clusters, noms)."""
    xn = prep(X[bundle["features"]].values, bundle["scaling"])
    d = np.linalg.norm(xn[:, None, :] - bundle["centroids"][None, :, :], axis=2)
    labels = d.argmin(axis=1)
    return labels, [bundle["names"][int(c)] for c in labels]


def read_uploaded_table(raw, name, key):
    """Lit un fichier importé (CSV / TXT / .data / XLSX), avec ou sans en-tête, et vérifie
    que les variables attendues sont présentes. Renvoie le DataFrame."""
    ref = load_dataset(key)
    full_cols = list(ref.columns)
    features = get_features(ref, DATASETS[key]["target"])
    is_excel = name.lower().endswith((".xlsx", ".xls"))

    def read(header):
        if is_excel:
            return pd.read_excel(io.BytesIO(raw), header=header)
        return pd.read_csv(io.BytesIO(raw), sep=None, engine="python", header=header)

    df = read(0)
    df.columns = [clean_col(c) for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    df = df.rename(columns={lower[c.lower()]: c for c in full_cols if c.lower() in lower})

    if not set(features) <= set(df.columns):          # fichier sans en-tête (ex. iris.data)
        df2 = read(None)
        if df2.shape[1] == len(full_cols):
            df2.columns = full_cols
        elif df2.shape[1] == len(features):
            df2.columns = features
        else:
            raise ValueError("Colonnes manquantes : "
                             + ", ".join(f for f in features if f not in df.columns))
        df = df2

    for f in features:
        df[f] = pd.to_numeric(df[f], errors="coerce")
    return df.dropna(subset=features).reset_index(drop=True)


def main():
    rows = []
    for key in DATASETS:
        if key not in available_datasets():
            print(f"- {key} ignoré : data/{DATASETS[key]['file']} introuvable")
            continue
        for algo in ALGOS:
            b = train_one(key, algo)
            rows.append({"dataset": key, "modèle": algo, "k": b["k"],
                         "silhouette": round(b["silhouette"], 4),
                         "tailles": b["sizes"], "fichier": model_path(key, algo).name})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
