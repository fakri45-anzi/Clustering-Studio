"""
Clustering Studio — application Streamlit simple.

Pour chaque jeu de données et chaque modèle (K-means / CAH), 2 interfaces :
  1. Saisie simple  : on entre les valeurs, on obtient le cluster.
  2. Import fichier : on importe un fichier (CSV / Excel / .data), on obtient le cluster de chaque ligne.

Lancer :  streamlit run app.py
"""
import pandas as pd
import streamlit as st

import train_models as tm

st.set_page_config(page_title="Clustering Studio", page_icon="🧩")


@st.cache_resource(show_spinner="Chargement du modèle…")
def get_bundle(key, algo):
    return tm.ensure_bundle(key, algo)


def simple_interface(b, key, algo):
    st.subheader("Saisie simple")
    st.write("Entrez les valeurs puis cliquez sur **Prédire**.")
    with st.form(f"form_{key}_{algo}"):
        cols = st.columns(2)
        values = {}
        for i, f in enumerate(b["features"]):
            values[f] = cols[i % 2].number_input(
                f, value=float(b["medians"][f]), format="%g", key=f"{key}_{algo}_{f}")
        go = st.form_submit_button("Prédire")
    if go:
        labels, names = tm.predict(b, pd.DataFrame([values]))
        st.success(f"Cluster **{labels[0]}**"
                   + ("" if names[0].startswith("cluster") else f" — {names[0]}"))


def file_interface(b, key, algo):
    st.subheader("Importer un fichier")
    st.write("Colonnes attendues : " + ", ".join(b["features"]))
    up = st.file_uploader("Fichier CSV, Excel ou .data (avec ou sans en-tête)",
                          type=["csv", "txt", "data", "xlsx", "xls"], key=f"up_{key}_{algo}")
    if up is None:
        return
    try:
        df = tm.read_uploaded_table(up.getvalue(), up.name, key)
    except Exception as e:
        st.error(f"Fichier non utilisable : {e}")
        return
    labels, names = tm.predict(b, df)
    res = df.copy()
    res.insert(0, "Cluster", labels)
    res.insert(1, "Nom du cluster", names)
    st.success(f"{len(res)} lignes classées.")
    st.dataframe(res)
    st.download_button("Télécharger les résultats (CSV)", res.to_csv(index=False).encode("utf-8"),
                       file_name=f"{key}_{algo}_resultats.csv", mime="text/csv")


def main():
    available = tm.available_datasets()
    if not available:
        st.error("Aucun fichier trouvé dans data/.")
        st.stop()

    st.sidebar.title("🧩 Clustering Studio")
    key = st.sidebar.selectbox("Jeu de données", available,
                               format_func=lambda k: tm.DATASETS[k]["label"])
    algo = st.sidebar.radio("Modèle", list(tm.ALGOS), format_func=tm.ALGOS.get)
    mode = st.sidebar.radio("Interface", ["Saisie simple", "Importer un fichier"])

    b = get_bundle(key, algo)
    st.title(f"{tm.DATASETS[key]['label']} — {tm.ALGOS[algo]}")

    if mode == "Saisie simple":
        simple_interface(b, key, algo)
    else:
        file_interface(b, key, algo)


main()
