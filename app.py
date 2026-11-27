import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Segmentasi Pelanggan Telco", page_icon="📊", layout="wide")

CSV_NAME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "WA_Fn-UseC_-Telco-Customer-Churn.csv")


# ---------------------------------------------------------------
# 1. LOAD & CLEAN DATA
# ---------------------------------------------------------------
@st.cache_data
def load_data(source):
    df = pd.read_csv(source)
    # TotalCharges terbaca sebagai teks karena ada spasi kosong -> ubah jadi angka
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)
    return df


st.title("📊 Dashboard Segmentasi Pelanggan Telco")
st.caption("Analisis customer segmentation dengan K-Means pada dataset Telco Customer Churn")

if os.path.exists(CSV_NAME):
    df = load_data(CSV_NAME)
else:
    up = st.file_uploader("Upload file CSV Telco Customer Churn", type="csv")
    if up is None:
        st.info("Letakkan file CSV di folder yang sama dengan app.py, atau upload di sini.")
        st.stop()
    df = load_data(up)

# ---------------------------------------------------------------
# 2. SIDEBAR (pengaturan)
# ---------------------------------------------------------------
st.sidebar.header("⚙️ Pengaturan Segmentasi")
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
features = st.sidebar.multiselect("Fitur untuk clustering", num_cols, default=num_cols)
k = st.sidebar.slider("Jumlah segmen (k)", 2, 8, 3)

if len(features) < 2:
    st.warning("Pilih minimal 2 fitur di sidebar.")
    st.stop()

# ---------------------------------------------------------------
# 3. CLUSTERING
# ---------------------------------------------------------------
X = StandardScaler().fit_transform(df[features])


@st.cache_data
def elbow_table(X, kmax=8):
    rows = []
    for i in range(2, kmax + 1):
        km = KMeans(n_clusters=i, n_init=10, random_state=42).fit(X)
        rows.append(
            {
                "k": i,
                "Inertia (WCSS)": km.inertia_,
                "Silhouette": silhouette_score(X, km.labels_, sample_size=2000, random_state=42),
            }
        )
    return pd.DataFrame(rows)


km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
df["Cluster"] = km.labels_

# Penamaan otomatis: bandingkan rata-rata tenure & tagihan tiap segmen dengan median seluruh pelanggan
med_tenure = df["tenure"].median()
med_monthly = df["MonthlyCharges"].median()
stat = df.groupby("Cluster").agg(
    t=("tenure", "mean"), m=("MonthlyCharges", "mean"), c=("ChurnFlag", "mean")
)
worst = stat["c"].idxmax()  # segmen dengan churn rate tertinggi
names = {}
for cid, r in stat.iterrows():
    lama = "Loyal" if r["t"] >= med_tenure else "Baru"
    nilai = "Premium" if r["m"] >= med_monthly else "Hemat"
    tag = " ⚠️ Churn Tertinggi" if cid == worst else ""
    names[cid] = f"Segmen {cid + 1} - Pelanggan {lama} {nilai}{tag}"
df["Segmen"] = df["Cluster"].map(names)
seg_order = sorted(df["Segmen"].unique())

# ---------------------------------------------------------------
# 4. TAB
# ---------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(["🏠 Ringkasan", "🔍 EDA", "🧩 Segmentasi", "📋 Profil Segmen"])

# ---- Tab 1: ringkasan
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah pelanggan", f"{len(df):,}")
    c2.metric("Rata-rata tenure (bulan)", f"{df['tenure'].mean():.1f}")
    c3.metric("Rata-rata tagihan bulanan", f"${df['MonthlyCharges'].mean():.2f}")
    c4.metric("Churn rate", f"{df['ChurnFlag'].mean() * 100:.1f}%")
    st.subheader("Cuplikan data")
    st.dataframe(df.drop(columns=["ChurnFlag"]).head(20), use_container_width=True)

# ---- Tab 2: EDA
with tab2:
    col_a, col_b = st.columns(2)
    with col_a:
        var = st.selectbox("Variabel numerik", num_cols)
        st.plotly_chart(
            px.histogram(df, x=var, color="Churn", nbins=40, barmode="overlay", opacity=0.7),
            use_container_width=True,
        )
    with col_b:
        cat_cols = [c for c in df.select_dtypes("object").columns if c not in ["customerID", "TotalCharges"]]
        cat = st.selectbox("Variabel kategorik", cat_cols, index=cat_cols.index("Contract"))
        ct = df.groupby([cat, "Churn"]).size().reset_index(name="Jumlah")
        st.plotly_chart(px.bar(ct, x=cat, y="Jumlah", color="Churn", barmode="group"), use_container_width=True)

    st.subheader("Korelasi variabel numerik")
    st.plotly_chart(
        px.imshow(df[num_cols + ["ChurnFlag"]].corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1),
        use_container_width=True,
    )

# ---- Tab 3: segmentasi
with tab3:
    st.subheader("Menentukan jumlah segmen yang optimal")
    et = elbow_table(X)
    e1, e2 = st.columns(2)
    e1.plotly_chart(px.line(et, x="k", y="Inertia (WCSS)", markers=True, title="Elbow Method"), use_container_width=True)
    e2.plotly_chart(px.line(et, x="k", y="Silhouette", markers=True, title="Silhouette Score"), use_container_width=True)
    st.caption("Pilih k di sidebar: cari 'siku' pada grafik Elbow dan silhouette yang tinggi.")

    st.subheader(f"Visualisasi {k} segmen (PCA 2D)")
    pca = PCA(n_components=2, random_state=42)
    comp = pca.fit_transform(X)
    pdf = pd.DataFrame({"PC1": comp[:, 0], "PC2": comp[:, 1], "Segmen": df["Segmen"]})
    st.plotly_chart(
        px.scatter(pdf, x="PC1", y="PC2", color="Segmen", opacity=0.6, category_orders={"Segmen": seg_order}),
        use_container_width=True,
    )
    st.caption(f"Variansi yang dijelaskan PC1+PC2: {pca.explained_variance_ratio_.sum() * 100:.1f}%")

    st.subheader("Sebaran fitur per segmen")
    f = st.selectbox("Pilih fitur", features)
    st.plotly_chart(px.box(df, x="Segmen", y=f, color="Segmen", category_orders={"Segmen": seg_order}), use_container_width=True)

# ---- Tab 4: profil segmen
with tab4:
    st.subheader("Profil tiap segmen")
    prof = (
        df.groupby("Segmen")
        .agg(
            Jumlah=("customerID", "count"),
            Rata2_Tenure=("tenure", "mean"),
            Rata2_MonthlyCharges=("MonthlyCharges", "mean"),
            Rata2_TotalCharges=("TotalCharges", "mean"),
            Churn_Rate=("ChurnFlag", "mean"),
        )
        .round(2)
    )
    prof["Churn_Rate"] = (prof["Churn_Rate"] * 100).round(1)
    prof = prof.rename(columns={"Churn_Rate": "Churn Rate (%)"})
    st.dataframe(prof, use_container_width=True)

    p1, p2 = st.columns(2)
    p1.plotly_chart(px.pie(prof.reset_index(), names="Segmen", values="Jumlah", title="Proporsi pelanggan"), use_container_width=True)
    p2.plotly_chart(px.bar(prof.reset_index(), x="Segmen", y="Churn Rate (%)", color="Segmen", title="Churn rate per segmen"), use_container_width=True)

    st.subheader("Komposisi kategori di tiap segmen")
    cat2 = st.selectbox("Variabel kategorik", ["Contract", "InternetService", "PaymentMethod", "gender", "Partner", "Dependents"], key="cat2")
    comp_df = pd.crosstab(df["Segmen"], df[cat2], normalize="index").mul(100).round(1).reset_index().melt(id_vars="Segmen", var_name=cat2, value_name="Persen")
    st.plotly_chart(px.bar(comp_df, x="Segmen", y="Persen", color=cat2, barmode="stack"), use_container_width=True)

    st.download_button(
        "⬇️ Download data + label segmen (CSV)",
        df.drop(columns=["ChurnFlag"]).to_csv(index=False).encode("utf-8"),
        file_name="telco_segmentasi.csv",
        mime="text/csv",
    )
