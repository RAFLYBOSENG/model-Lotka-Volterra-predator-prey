import streamlit as st
import pandas as pd
import numpy as np
from scipy.integrate import odeint
from scipy.optimize import least_squares
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import re

# Set style
plt.style.use('seaborn-v0_8')
sns.set_context("notebook")

# -----------------------------
# MODEL & HELPER FUNCTIONS
# -----------------------------


def lotka_volterra(z, t, alpha, beta, gamma, delta):
    x, y = z
    dxdt = alpha * x - beta * x * y
    dydt = delta * x * y - gamma * y
    return [dxdt, dydt]


def simulate_lv(alpha, beta, gamma, delta, x0, y0, t_eval):
    sol = odeint(lotka_volterra, [x0, y0], t_eval,
                 args=(alpha, beta, gamma, delta))
    return sol


def residuals(params, time_data, prey_data, predator_data, x0, y0):
    alpha, beta, gamma, delta = params
    if any(p <= 0 for p in params):
        return np.full(len(time_data) * 2, 1e6)
    try:
        sol = simulate_lv(alpha, beta, gamma, delta, x0, y0, time_data)
        x_sim = sol[:, 0]
        y_sim = sol[:, 1]
        if np.any(x_sim < 0) or np.any(y_sim < 0):
            return np.full(len(time_data) * 2, 1e6)
        res_prey = (x_sim - prey_data)
        res_pred = (y_sim - predator_data)
        return np.concatenate([res_prey, res_pred])
    except:
        return np.full(len(time_data) * 2, 1e6)


def plot_time_series(time, prey, predator, t_sim, x_sim, y_sim):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    # Prey
    axes[0].plot(time, prey, 'o', color='green',
                 label='Data Algae', markersize=4)
    axes[0].plot(t_sim, x_sim, '-', color='darkgreen', label='Simulasi Algae')
    axes[0].set_ylabel('Algae (10⁶ cells/ml)', fontsize=11)
    axes[0].set_title('Populasi Algae (Mangsa)',
                      fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    # Predator
    axes[1].plot(time, predator, 'o', color='red',
                 label='Data Rotifers', markersize=4)
    axes[1].plot(t_sim, y_sim, '-', color='darkred', label='Simulasi Rotifers')
    axes[1].set_xlabel('Waktu (hari)', fontsize=11)
    axes[1].set_ylabel('Rotifers (per ml)', fontsize=11)
    axes[1].set_title('Populasi Rotifers (Pemangsa)',
                      fontsize=12, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_phase_portrait(prey, predator, x_sim, y_sim):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(prey, predator, color='purple',
               s=30, alpha=0.6, label='Data Nyata')
    ax.plot(x_sim, y_sim, '-', color='blue', linewidth=2, label='Simulasi')
    ax.set_xlabel('Algae (10⁶ cells/ml)', fontsize=11)
    ax.set_ylabel('Rotifers (per ml)', fontsize=11)
    ax.set_title('Phase Portrait: Algae vs Rotifers',
                 fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def create_download_link(df, filename="simulation_results-SR.csv"):
    csv = df.to_csv(index=False)
    return st.download_button(
        label="📥 Unduh Hasil Simulasi (CSV)",
        data=csv,
        file_name=filename,
        mime="text/csv"
    )

# -----------------------------
# STREAMLIT UI
# -----------------------------


st.set_page_config(page_title="Simulasi Lotka-Volterra", layout="wide")
st.title(" predator-prey 🌱🐟")
st.markdown("Simulasi dinamika populasi **Algae (mangsa)** dan **Rotifers (pemangsa)** menggunakan model Lotka-Volterra.")

# Sidebar: Parameters and Run control (no upload required)
with st.sidebar:
    st.header("⚙️ Parameter & Kontrol")

    st.markdown("---")
    st.subheader("Parameter Awal")
    alpha_init = st.number_input(
        "α (Laju pertumbuhan mangsa)", value=1.0, min_value=0.01, max_value=10.0, step=0.1)
    beta_init = st.number_input(
        "β (Tingkat predasi)", value=0.5, min_value=0.01, max_value=10.0, step=0.1)
    gamma_init = st.number_input(
        "γ (Laju kematian pemangsa)", value=0.7, min_value=0.01, max_value=10.0, step=0.1)
    delta_init = st.number_input("δ (Efisiensi konversi mangsa→pemangsa)",
                                 value=0.3, min_value=0.01, max_value=10.0, step=0.1)

    if st.button("▶️ Jalankan Simulasi"):
        st.session_state.run_simulation = True

# Main Panel
if "run_simulation" not in st.session_state:
    st.session_state.run_simulation = False

required_cols = ["time (days)", "algae (10^6 cells/ml)",
                 "rotifers (animals/ml)"]

# Always attempt to read the local CSV file `full-set.csv`
try:
    df = pd.read_csv('dataset/full-set.csv')
    # normalize column names in case there are leading/trailing spaces
    df.columns = df.columns.str.strip()
    # Robust matching: map similar column names to expected ones

    def _norm(s):
        return re.sub(r'[^a-z0-9]', '', str(s).lower())
    col_map = {_norm(c): c for c in df.columns}
    # Attempt to find best matches for required columns
    req_map = {}
    for rc in required_cols:
        k = _norm(rc)
        if k in col_map:
            req_map[rc] = col_map[k]
            continue
        # try substring match
        found = None
        for ck, orig in col_map.items():
            if k in ck or ck in k:
                found = orig
                break
        if found:
            req_map[rc] = found
    # Rename any discovered mappings
    if req_map:
        df = df.rename(columns={req_map[k]: k for k in req_map})
except FileNotFoundError:
    st.error(
        "File 'dataset/full-set.csv' tidak ditemukan di direktori aplikasi. Pastikan file tersedia.")
    st.stop()
except Exception as e:
    st.error(f"Gagal membaca 'full-set.csv': {e}")
    st.stop()

if not all(col in df.columns for col in required_cols):
    st.error(
        f"File harus memiliki kolom: {', '.join(required_cols)}. Tersebut kolom yang tersedia: {', '.join(df.columns)}")
    st.stop()

# Convert key columns to numeric, coerce errors (this removes repeated header rows inside the file)
df["time (days)"] = pd.to_numeric(df["time (days)"], errors='coerce')
df["algae (10^6 cells/ml)"] = pd.to_numeric(df["algae (10^6 cells/ml)"],
                                            errors='coerce')
df["rotifers (animals/ml)"] = pd.to_numeric(df["rotifers (animals/ml)"],
                                            errors='coerce')

# Drop rows missing key numeric values
df_clean = df.dropna(subset=required_cols)
# Ensure time is monotonically increasing for odeint by sorting by time
df_clean = df_clean.sort_values(by="time (days)").reset_index(drop=True)
time = df_clean["time (days)"].values
prey = df_clean["algae (10^6 cells/ml)"].values
predator = df_clean["rotifers (animals/ml)"].values
# Set initial conditions from the earliest time after sorting
x0, y0 = prey[0], predator[0]

# Use a dense simulation time grid for smooth plots
t_sim = np.linspace(time.min(), time.max(), 1000)

if st.session_state.run_simulation:
    with st.spinner("Memproses estimasi parameter dan simulasi..."):
        try:
            result = least_squares(
                residuals,
                x0=[alpha_init, beta_init, gamma_init, delta_init],
                args=(time, prey, predator, x0, y0),
                bounds=(0, np.inf),
                max_nfev=2000
            )
        except Exception as e:
            st.error(f"Optimisasi gagal: {e}")
            st.session_state.run_simulation = False
            st.stop()

        alpha_opt, beta_opt, gamma_opt, delta_opt = result.x
        sol_opt = simulate_lv(alpha_opt, beta_opt,
                              gamma_opt, delta_opt, x0, y0, t_sim)
        x_sim_opt, y_sim_opt = sol_opt[:, 0], sol_opt[:, 1]

        # Also simulate at observation times to compute error metrics
        sol_obs = simulate_lv(alpha_opt, beta_opt,
                              gamma_opt, delta_opt, x0, y0, time)
        x_sim_obs = sol_obs[:, 0]
        y_sim_obs = sol_obs[:, 1]

        # Root Mean Square Error
        rmse_prey = float(np.sqrt(np.mean((x_sim_obs - prey) ** 2)))
        rmse_pred = float(np.sqrt(np.mean((y_sim_obs - predator) ** 2)))

        # Save to session state
        st.session_state.results = {
            'time': time, 'prey': prey, 'predator': predator,
            't_sim': t_sim, 'x_sim_opt': x_sim_opt, 'y_sim_opt': y_sim_opt,
            'params': (alpha_opt, beta_opt, gamma_opt, delta_opt),
            'x0': x0, 'y0': y0, 'metrics': {'rmse_prey': rmse_prey, 'rmse_pred': rmse_pred}
        }
        st.session_state.run_simulation = False
        st.success("✅ Simulasi selesai! Gulir ke bawah untuk melihat hasil.")

if 'results' in st.session_state:
    res = st.session_state.results
    alpha_opt, beta_opt, gamma_opt, delta_opt = res['params']

    # Parameter Summary
    st.subheader("📊 Ringkasan Parameter")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("α (mangsa)", f"{alpha_opt:.3f}")
    col2.metric("β (predasi)", f"{beta_opt:.3f}")
    col3.metric("γ (pemangsa)", f"{gamma_opt:.3f}")
    col4.metric("δ (konversi)", f"{delta_opt:.3f}")

    # Display RMSE metrics if available
    metrics = res.get('metrics', {})
    rmse_prey = metrics.get('rmse_prey')
    rmse_pred = metrics.get('rmse_pred')
    if rmse_prey is not None and rmse_pred is not None:
        m1, m2 = st.columns(2)
        m1.metric("RMSE Prey", f"{rmse_prey:.4f}")
        m2.metric("RMSE Predator", f"{rmse_pred:.4f}")

    # Plots
    st.subheader("📈 Hasil Visualisasi")
    fig1 = plot_time_series(res['time'], res['prey'], res['predator'],
                            res['t_sim'], res['x_sim_opt'], res['y_sim_opt'])
    st.pyplot(fig1)

    fig2 = plot_phase_portrait(
        res['prey'], res['predator'], res['x_sim_opt'], res['y_sim_opt'])
    st.pyplot(fig2)

    # Download
    sim_df = pd.DataFrame({
        'time_sim': res['t_sim'],
        'algae_sim': res['x_sim_opt'],
        'rotifers_sim': res['y_sim_opt']
    })
    create_download_link(sim_df)
