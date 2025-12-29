import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from scipy.integrate import solve_ivp
from scipy.optimize import minimize

# Set matplotlib style untuk visualisasi yang lebih baik
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    try:
        plt.style.use('seaborn-darkgrid')
    except:
        plt.style.use('default')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['font.size'] = 10

st.set_page_config(
    page_title="TA-13 Lotka–Volterra (COVID-19)", 
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="📊"
)

# Custom CSS untuk styling modern
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .main-header h1 {
        color: white;
        margin: 0;
        font-size: 2.5rem;
    }
    .main-header p {
        color: rgba(255, 255, 255, 0.9);
        margin: 0.5rem 0 0 0;
        font-size: 1.1rem;
    }
    .info-box {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #667eea;
        margin: 1rem 0;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        margin: 0.5rem 0;
    }
    .stButton>button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(102, 126, 234, 0.4);
    }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    }
    h2, h3 {
        color: #667eea;
    }
</style>
""", unsafe_allow_html=True)

# Header dengan gradient
st.markdown("""
<div class="main-header">
    <h1>📊 TA-13 — Model Lotka–Volterra (COVID-19)</h1>
    <p>Pemodelan Predator–Prey dengan Dataset COVID-19</p>
</div>
""", unsafe_allow_html=True)

# Info box dengan styling
st.markdown("""
<div class="info-box">
    <h3 style="color: #667eea; margin-top: 0;">📋 Pemetaan Variabel</h3>
    <p><strong>🦌 x(t)</strong> = Kasus baru harian (new confirmed) → proxy <em>prey</em></p>
    <p><strong>🐺 y(t)</strong> = Removal harian = sembuh + meninggal (new recovered + new deaths) → proxy <em>predator</em></p>
    <p style="margin-bottom: 0;"><em>Catatan: Ini pendekatan interaksi 2 variabel untuk kebutuhan tugas.</em></p>
</div>
""", unsafe_allow_html=True)

DEFAULT_PATH = "covid_19_clean_complete.csv"


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


def lotka_volterra(t, z, alpha, beta, delta, gamma):
    x, y = z
    dxdt = alpha * x - beta * x * y
    dydt = delta * x * y - gamma * y
    return [dxdt, dydt]


def simulate_lv(params, t_eval, x0, y0):
    alpha, beta, delta, gamma = params
    alpha = max(alpha, 1e-9)
    beta = max(beta, 1e-9)
    delta = max(delta, 1e-9)
    gamma = max(gamma, 1e-9)

    sol = solve_ivp(
        fun=lambda tt, zz: lotka_volterra(tt, zz, alpha, beta, delta, gamma),
        t_span=(float(t_eval[0]), float(t_eval[-1])),
        y0=[x0, y0],
        t_eval=t_eval,
        rtol=1e-6,
        atol=1e-9,
    )
    xs = np.clip(sol.y[0], 0, None)
    ys = np.clip(sol.y[1], 0, None)
    return xs, ys


def rmse(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def make_daily_series(df: pd.DataFrame, country: str) -> pd.DataFrame:
    ts = (
        df[df["Country/Region"] == country]
        .groupby("Date", as_index=False)[["Confirmed", "Deaths", "Recovered", "Active"]]
        .sum()
        .sort_values("Date")
        .reset_index(drop=True)
    )

    for c in ["Confirmed", "Deaths", "Recovered", "Active"]:
        ts[c] = ts[c].fillna(0)

    ts["new_confirmed"] = ts["Confirmed"].diff().fillna(0)
    ts["new_deaths"] = ts["Deaths"].diff().fillna(0)
    ts["new_recovered"] = ts["Recovered"].diff().fillna(0)

    for c in ["new_confirmed", "new_deaths", "new_recovered"]:
        ts[c] = ts[c].clip(lower=0)

    ts["x_raw"] = ts["new_confirmed"]
    ts["y_raw"] = ts["new_recovered"] + ts["new_deaths"]

    ts = ts[(ts["x_raw"] > 0) | (ts["y_raw"] > 0)].reset_index(drop=True)
    return ts


# Sidebar dengan styling modern
with st.sidebar:
    st.markdown("### 📁 Input Data")
    uploaded = st.file_uploader(
        "Upload CSV (opsional)", 
        type=["csv"],
        help="Upload file CSV COVID-19 atau gunakan file lokal"
    )
    st.caption("💡 Jika tidak upload, app akan pakai file lokal: covid_19_clean_complete.csv")
    
    st.markdown("---")
    
    st.markdown("### ⚙️ Pengaturan")
    scale = st.number_input(
        "Skala (bagi x & y)", 
        min_value=1.0, 
        value=1000.0, 
        step=100.0,
        help="Skala untuk normalisasi data"
    )
    
    st.markdown("---")
    
    st.markdown("### 🎛️ Parameter LV (Manual)")
    st.caption("Atur parameter Lotka-Volterra secara manual")
    alpha = st.slider("α (alpha)", 0.0001, 5.0, 1.0, 0.0001, help="Tingkat pertumbuhan prey")
    beta = st.slider("β (beta)", 0.0001, 5.0, 0.10, 0.0001, help="Tingkat predasi")
    delta = st.slider("δ (delta)", 0.0001, 5.0, 0.075, 0.0001, help="Tingkat konversi prey ke predator")
    gamma = st.slider("γ (gamma)", 0.0001, 5.0, 1.5, 0.0001, help="Tingkat kematian predator")
    
    st.markdown("---")
    
    st.markdown("### 🤖 Auto Fit")
    maxiter = st.number_input(
        "Max Iterations", 
        min_value=50, 
        value=250, 
        step=50,
        help="Jumlah iterasi maksimal untuk optimisasi"
    )
    do_fit = st.button("🚀 Jalankan Auto Fit (Optimisasi RMSE)", use_container_width=True)


# Load data
if uploaded is not None:
    df = pd.read_csv(uploaded)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
else:
    if not os.path.exists(DEFAULT_PATH):
        st.error("File covid_19_clean_complete.csv tidak ditemukan. Taruh di folder yang sama atau upload lewat sidebar.")
        st.stop()
    df = load_data(DEFAULT_PATH)

# Country picker dengan styling
st.markdown("### 🌍 Pilih Negara & Rentang Waktu")
col_country, col_date = st.columns([1, 1])

countries = sorted(df["Country/Region"].dropna().unique().tolist())
default_idx = countries.index("Indonesia") if "Indonesia" in countries else 0

with col_country:
    country = st.selectbox("📍 Negara", countries, index=default_idx, help="Pilih negara untuk dianalisis")

ts = make_daily_series(df, country)
if len(ts) < 10:
    st.error("⚠️ Data terlalu sedikit setelah preprocessing. Coba negara lain.")
    st.stop()

min_d = ts["Date"].min().date()
max_d = ts["Date"].max().date()

with col_date:
    d1, d2 = st.date_input("📅 Rentang Tanggal", value=(min_d, max_d), min_value=min_d, max_value=max_d, help="Pilih rentang tanggal untuk analisis")

tsw = ts[(ts["Date"].dt.date >= d1) & (ts["Date"].dt.date <= d2)].reset_index(drop=True)
if len(tsw) < 10:
    st.warning("⚠️ Rentang tanggal terlalu sempit. Perlebar rentang.")
    st.stop()

t = np.arange(len(tsw), dtype=float)
x_obs = tsw["x_raw"].to_numpy(float) / float(scale)
y_obs = tsw["y_raw"].to_numpy(float) / float(scale)

x0 = float(max(x_obs[0], 1e-6))
y0 = float(max(y_obs[0], 1e-6))

p_best = np.array([alpha, beta, delta, gamma], dtype=float)
status = "Manual"

# Auto fit
if do_fit:
    dx = np.diff(x_obs)
    dy = np.diff(y_obs)

    x_mid = x_obs[:-1]
    y_mid = y_obs[:-1]
    xy = x_mid * y_mid

    A1 = np.column_stack([x_mid, -xy])
    coef1, *_ = np.linalg.lstsq(A1, dx, rcond=None)
    a0, b0 = float(max(coef1[0], 1e-6)), float(max(coef1[1], 1e-6))

    A2 = np.column_stack([xy, -y_mid])
    coef2, *_ = np.linalg.lstsq(A2, dy, rcond=None)
    d0, g0 = float(max(coef2[0], 1e-6)), float(max(coef2[1], 1e-6))

    p0 = np.array([a0, b0, d0, g0], dtype=float)

    def objective(log_params):
        params = np.exp(log_params)
        try:
            xs, ys = simulate_lv(params, t, x0, y0)
            return rmse(xs, x_obs) + rmse(ys, y_obs)
        except Exception:
            return 1e9

    res = minimize(
        objective,
        np.log(p0),
        method="L-BFGS-B",
        options={"maxiter": int(maxiter)},
    )

    if res.success:
        p_best = np.exp(res.x)
        status = "Auto Fit (success)"
    else:
        status = f"Auto Fit gagal: {res.message} (pakai manual)"

# Simulate
x_sim, y_sim = simulate_lv(p_best, t, x0, y0)

# Layout dengan styling modern
st.markdown("---")
st.markdown("### 📈 Visualisasi & Hasil")

col1, col2 = st.columns([1.2, 0.8])

with col1:
    st.markdown("#### 📊 Overlay Plot (Data vs Simulasi)")
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Warna modern dan styling
    ax.plot(tsw["Date"], x_obs, "--", label="Data x(t) (Prey)", color="#667eea", linewidth=2, alpha=0.7)
    ax.plot(tsw["Date"], x_sim, "-", label="Sim x(t) (Prey)", color="#667eea", linewidth=2.5)
    ax.plot(tsw["Date"], y_obs, "--", label="Data y(t) (Predator)", color="#f093fb", linewidth=2, alpha=0.7)
    ax.plot(tsw["Date"], y_sim, "-", label="Sim y(t) (Predator)", color="#f093fb", linewidth=2.5)
    
    ax.set_xlabel("Tanggal", fontsize=12, fontweight="bold")
    ax.set_ylabel("Populasi (scaled)", fontsize=12, fontweight="bold")
    ax.set_title("Perbandingan Data Aktual vs Simulasi Model", fontsize=14, fontweight="bold", pad=20)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(ncol=2, loc="upper left", framealpha=0.9)
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)

with col2:
    st.markdown("#### 📋 Parameter & Metrik")
    
    # Status badge
    if "success" in status.lower():
        st.success(f"✅ {status}")
    elif "gagal" in status.lower():
        st.error(f"❌ {status}")
    else:
        st.info(f"ℹ️ {status}")
    
    # Parameter dalam card style
    st.markdown("**Parameter Lotka-Volterra:**")
    param_col1, param_col2 = st.columns(2)
    
    with param_col1:
        st.metric("α (alpha)", f"{float(p_best[0]):.6f}")
        st.metric("β (beta)", f"{float(p_best[1]):.6f}")
    
    with param_col2:
        st.metric("δ (delta)", f"{float(p_best[2]):.6f}")
        st.metric("γ (gamma)", f"{float(p_best[3]):.6f}")
    
    st.markdown("---")
    st.markdown("**Metrik Evaluasi:**")
    st.metric("RMSE x (Prey)", f"{rmse(x_sim, x_obs):.6f}")
    st.metric("RMSE y (Predator)", f"{rmse(y_sim, y_obs):.6f}")

# Phase Portrait di bawah
st.markdown("---")
st.markdown("#### 🔄 Phase Portrait")
col_phase1, col_phase2, col_phase3 = st.columns([0.5, 2, 0.5])

with col_phase2:
    fig2, ax2 = plt.subplots(figsize=(8, 8))
    ax2.plot(x_obs, y_obs, "--", label="Data Aktual", color="#667eea", linewidth=2, alpha=0.6, markersize=4)
    ax2.plot(x_sim, y_sim, "-", label="Simulasi LV", color="#f093fb", linewidth=2.5)
    ax2.set_xlabel("x(t) - Prey (scaled)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("y(t) - Predator (scaled)", fontsize=12, fontweight="bold")
    ax2.set_title("Phase Portrait: Prey vs Predator", fontsize=14, fontweight="bold", pad=20)
    ax2.grid(True, alpha=0.3, linestyle="--")
    ax2.legend(loc="upper right", framealpha=0.9)
    plt.tight_layout()
    st.pyplot(fig2)

# Tips dengan styling
st.markdown("---")
st.info("💡 **Tips:** Jika overlay kurang bagus, coba ubah rentang tanggal, skala, atau jalankan Auto Fit untuk optimisasi otomatis parameter.")
