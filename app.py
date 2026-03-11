import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="FinRisk", page_icon="📊", layout="wide")

# ── Minimal dark theme CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
body, .stApp { background:#0e1117; color:#e8eaf0; }
section[data-testid="stSidebar"] { background:#161b28 !important; }
.block-container { padding-top: 1.5rem; }
.metric-box {
    background:#1a1f2e; border:1px solid #2a3040; border-radius:8px;
    padding:16px 20px; margin-bottom:10px;
}
.metric-box .lbl { font-size:0.7rem; color:#6b7a99; text-transform:uppercase;
                   letter-spacing:.08em; margin-bottom:4px; }
.metric-box .val { font-size:1.5rem; font-weight:700; }
.cyan{color:#00e5ff;} .red{color:#ff4d6d;} .green{color:#69ff82;} .gold{color:#ffd166;}
</style>
""", unsafe_allow_html=True)

# ── Helper: consistent dark plot style ─────────────────────────────────────
BG, GRID, FC = "#0e1117", "#1e2535", "#8892a4"

def dark_fig(title="", height=300):
    fig = go.Figure()
    fig.update_layout(
        title=dict(text=title, font=dict(color="#e8eaf0", size=13)),
        plot_bgcolor=BG, paper_bgcolor=BG,
        font=dict(color=FC, size=11),
        height=height,
        margin=dict(l=40, r=20, t=45, b=35),
        legend=dict(bgcolor="#161b28", bordercolor="#2a3040", borderwidth=1),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig

# ── Models ─────────────────────────────────────────────────────────────────
@st.cache_data
def gen_returns():
    np.random.seed(42)
    assets = ["Equity", "Fixed Income", "Credit", "Commodities", "FX"]
    vols   = [0.015, 0.005, 0.009, 0.018, 0.007]
    mus    = [3e-4, 1e-4, 1.5e-4, 2e-4, 5e-5]
    rho    = np.array([
        [ 1.00,-0.30,-0.20, 0.25, 0.10],
        [-0.30, 1.00, 0.40,-0.15,-0.05],
        [-0.20, 0.40, 1.00,-0.10, 0.05],
        [ 0.25,-0.15,-0.10, 1.00, 0.20],
        [ 0.10,-0.05, 0.05, 0.20, 1.00],
    ])
    Z  = np.random.standard_normal((504, 5)) @ np.linalg.cholesky(rho).T
    df = pd.DataFrame(Z * vols + mus, columns=assets)
    return df, assets

def mc_var(mu, sigma, h, n, conf):
    np.random.seed(42)
    paths = mu*h + sigma*np.sqrt(h)*np.random.standard_normal((n, h)).sum(1)
    v = np.percentile(paths, (1-conf)*100)
    return paths, v, paths[paths<=v].mean()

def hist_var(rets, conf):
    v = np.percentile(rets, (1-conf)*100)
    return v, rets[rets<=v].mean()

def param_var(mu, sigma, conf, h):
    return -(mu*h + sigma*np.sqrt(h)*stats.norm.ppf(1-conf))

def credit_score(pd_, lgd, ead, rho, conc):
    el = pd_*lgd*ead
    k  = stats.norm.ppf(0.999)*np.sqrt(rho)/np.sqrt(1-rho) + stats.norm.ppf(pd_)/np.sqrt(1-rho)
    ul = lgd*ead*(stats.norm.cdf(k)-pd_)
    sc = max(0, min(1000, 1000-(el*4000+ul*1500+conc*200)))
    return {"EL":el, "UL":ul, "Score":sc, "RWA":ul*12.5}

def min_var_rebalance(w, rets):
    cov    = np.cov(rets.T)
    ic     = np.linalg.pinv(cov)
    ones   = np.ones(len(w))
    mv     = ic@ones/(ones@ic@ones)
    new_w  = 0.55*w + 0.45*mv
    new_w  = np.clip(new_w, 0.02, 0.45)
    return new_w/new_w.sum()

def stress_portfolio(w, rets, scenarios):
    base   = (rets*w).sum(1)
    out    = {}
    for name, shocks in scenarios.items():
        s  = rets.copy()
        for i, sh in enumerate(shocks):
            s.iloc[:,i] *= (1+sh)
        sp = (s*w).sum(1)
        out[name] = {
            "Base VaR":     np.percentile(base, 5),
            "Stressed VaR": np.percentile(sp, 5),
        }
    return out

# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Parameters")
    st.markdown("**Portfolio Weights**")
    w = np.array([
        st.slider("Equity",       0.0, 0.6, 0.35, 0.05),
        st.slider("Fixed Income", 0.0, 0.6, 0.25, 0.05),
        st.slider("Credit",       0.0, 0.4, 0.20, 0.05),
        st.slider("Commodities",  0.0, 0.3, 0.12, 0.05),
        st.slider("FX",           0.0, 0.2, 0.08, 0.05),
    ])
    w = w/w.sum()

    st.markdown("**VaR Settings**")
    conf    = st.selectbox("Confidence", [0.95, 0.99, 0.999], index=1)
    horizon = st.slider("Horizon (days)", 1, 30, 10)
    n_sims  = st.select_slider("Simulations", [1000, 5000, 10000], value=5000)

    st.markdown("**Credit Parameters**")
    pd_  = st.slider("PD",  0.001, 0.20, 0.03, 0.001, format="%.3f")
    lgd  = st.slider("LGD", 0.1,   1.0,  0.45, 0.05)
    ead  = st.slider("EAD ($M)", 10.0, 500.0, 100.0, 10.0)
    rho  = st.slider("Correlation ρ", 0.05, 0.50, 0.20, 0.05)
    conc = st.slider("Concentration", 0.0, 1.0, 0.25, 0.05)

# ── Compute ─────────────────────────────────────────────────────────────────
returns_df, assets = gen_returns()
port = (returns_df * w).sum(1)

paths, var_mc, cvar_mc = mc_var(port.mean(), port.std(), horizon, n_sims, conf)
var_h, cvar_h          = hist_var(port.values, conf)
var_p                  = param_var(port.mean(), port.std(), conf, horizon)

cr   = credit_score(pd_, lgd, ead, rho, conc)
opt_w   = min_var_rebalance(w, returns_df.values)
opt_port = (returns_df * opt_w).sum(1)
_, var_opt, _ = mc_var(opt_port.mean(), opt_port.std(), horizon, n_sims, conf)
var_red = (var_mc - var_opt)/abs(var_mc) if var_mc != 0 else 0

scenarios = {
    "2008 GFC":        [-0.45, 0.15,-0.35,-0.30,-0.25],
    "COVID-19":        [-0.34, 0.12,-0.20,-0.40,-0.15],
    "Rate Shock":      [-0.18,-0.22,-0.15, 0.05, 0.08],
    "Credit Crunch":   [-0.25, 0.05,-0.50,-0.10,-0.05],
    "Stagflation":     [-0.20,-0.15,-0.12, 0.35,-0.10],
}
stress = stress_portfolio(w, returns_df, scenarios)

# ── Header ──────────────────────────────────────────────────────────────────
st.markdown("## 📊 Financial Risk & Probabilistic Stress Testing")
st.markdown(f"`Confidence: {conf*100:.0f}%` &nbsp; `Horizon: {horizon}D` &nbsp; `MC Sims: {n_sims:,}`")
st.divider()

# ── KPI Row ─────────────────────────────────────────────────────────────────
c1,c2,c3,c4,c5 = st.columns(5)
def mbox(col, label, value, color="cyan"):
    col.markdown(f'<div class="metric-box"><div class="lbl">{label}</div>'
                 f'<div class="val {color}">{value}</div></div>', unsafe_allow_html=True)

mbox(c1, "Monte Carlo VaR",    f"{abs(var_mc)*100:.2f}%",    "red")
mbox(c2, "CVaR / ES",          f"{abs(cvar_mc)*100:.2f}%",   "red")
mbox(c3, "Credit Score",       f"{cr['Score']:.0f}",          "cyan")
mbox(c4, "VaR Reduction",      f"{abs(var_red)*100:.1f}%",   "green")
mbox(c5, "Risk-Weighted Assets",f"${cr['RWA']:.0f}M",        "gold")

st.divider()

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 VaR Analysis", "🔬 Stress Testing", "🏦 Credit Risk", "⚖️ Rebalancing"
])

# ════════════════════════════════════════
with tab1:
    col1, col2 = st.columns([3, 2])

    with col1:
        fig = dark_fig(f"Monte Carlo Return Distribution ({n_sims:,} sims)", 360)
        fig.add_trace(go.Histogram(
            x=paths*100, nbinsx=70, name="Returns",
            marker_color="#00e5ff", opacity=0.65, marker_line_width=0
        ))
        fig.add_vline(x=var_mc*100,  line=dict(color="#ff4d6d", width=2),
                      annotation=dict(text=f"VaR {var_mc*100:.2f}%",
                                      font=dict(color="#ff4d6d", size=10)))
        fig.add_vline(x=cvar_mc*100, line=dict(color="#ffd166", width=2, dash="dash"),
                      annotation=dict(text=f"CVaR {cvar_mc*100:.2f}%",
                                      font=dict(color="#ffd166", size=10), yshift=-18))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = dark_fig("VaR Method Comparison", 360)
        methods = ["Parametric", "Historical", "Monte Carlo"]
        vals    = [abs(var_p)*100, abs(var_h)*100, abs(var_mc)*100]
        fig2.add_trace(go.Bar(
            x=methods, y=vals,
            marker_color=["#0077b6","#00b4d8","#00e5ff"],
            text=[f"{v:.2f}%" for v in vals], textposition="outside",
            textfont=dict(color="#e8eaf0", size=10)
        ))
        st.plotly_chart(fig2, use_container_width=True)

    # Rolling VaR
    win  = 63
    rv   = [abs(np.percentile(port.iloc[i-win:i].values,(1-conf)*100))
            for i in range(win, len(port))]
    dates = pd.date_range(end="2024-12-31", periods=len(rv), freq="B")
    fig3 = dark_fig(f"Rolling {win}-Day VaR", 220)
    fig3.add_trace(go.Scatter(
        x=dates, y=np.array(rv)*100,
        fill="tozeroy", fillcolor="rgba(0,229,255,0.07)",
        line=dict(color="#00e5ff", width=1.5), name="VaR"
    ))
    fig3.add_hline(y=np.mean(rv)*100,
                   line=dict(color="#ffd166", dash="dot", width=1),
                   annotation=dict(text=f"Avg {np.mean(rv)*100:.2f}%",
                                   font=dict(color="#ffd166", size=10)))
    st.plotly_chart(fig3, use_container_width=True)

# ════════════════════════════════════════
with tab2:
    sc_names  = list(stress.keys())
    base_v    = [stress[s]["Base VaR"]*100     for s in sc_names]
    stress_v  = [stress[s]["Stressed VaR"]*100 for s in sc_names]

    col1, col2 = st.columns(2)

    with col1:
        fig = dark_fig("Base vs Stressed VaR", 340)
        fig.add_trace(go.Bar(name="Base VaR",    x=sc_names,
                             y=[abs(v) for v in base_v],
                             marker_color="rgba(0,229,255,0.5)"))
        fig.add_trace(go.Bar(name="Stressed VaR", x=sc_names,
                             y=[abs(v) for v in stress_v],
                             marker_color="#ff4d6d"))
        fig.update_layout(barmode="group")
        fig.update_xaxes(tickangle=-15)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        cats = sc_names + [sc_names[0]]
        si   = [abs(stress[s]["Stressed VaR"])/abs(stress[s]["Base VaR"])
                if stress[s]["Base VaR"] else 1 for s in sc_names]
        si  += [si[0]]
        fig2 = go.Figure(go.Scatterpolar(
            r=si, theta=cats, fill="toself",
            fillcolor="rgba(255,77,109,0.15)",
            line=dict(color="#ff4d6d", width=2), name="Amplification"
        ))
        fig2.update_layout(
            polar=dict(
                bgcolor="#161b28",
                radialaxis=dict(visible=True, color=FC, gridcolor=GRID),
                angularaxis=dict(color=FC, gridcolor=GRID)
            ),
            paper_bgcolor=BG,
            title=dict(text="Stress Severity Radar", font=dict(color="#e8eaf0", size=13)),
            height=340, margin=dict(l=40,r=40,t=50,b=40),
            legend=dict(bgcolor="#161b28")
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("**Scenario Summary**")
    rows = []
    for s in sc_names:
        bv = stress[s]["Base VaR"]
        sv = stress[s]["Stressed VaR"]
        amp = abs(sv/bv) if bv else 1
        rows.append({
            "Scenario": s,
            "Base VaR (%)":     f"{abs(bv)*100:.3f}",
            "Stressed VaR (%)": f"{abs(sv)*100:.3f}",
            "Amplification":    f"{amp:.2f}x",
            "Severity":         "🔴 Severe" if amp>2 else "🟠 High" if amp>1.5 else "🟡 Moderate"
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ════════════════════════════════════════
with tab3:
    col1, col2, col3 = st.columns(3)
    mbox(col1, "Expected Loss (EL)",    f"${cr['EL']*ead:.2f}M",  "red")
    mbox(col2, "Unexpected Loss (UL)",  f"${cr['UL']*ead:.2f}M",  "gold")
    mbox(col3, "Risk-Weighted Assets",  f"${cr['RWA']:.1f}M",     "cyan")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        # PD vs LGD heatmap
        pd_r  = np.linspace(0.001, 0.20, 20)
        lgd_r = np.linspace(0.10,  1.00, 20)
        el_m  = np.outer(pd_r, lgd_r) * ead
        fig   = go.Figure(go.Heatmap(
            z=el_m, x=np.round(lgd_r,2), y=np.round(pd_r,3),
            colorscale=[[0,"#0a0d14"],[0.4,"#003566"],[1,"#ff4d6d"]],
            colorbar=dict(
                title=dict(text="EL ($M)", font=dict(color=FC)),
                tickfont=dict(color=FC)
            )
        ))
        fig.add_scatter(x=[lgd], y=[pd_], mode="markers",
                        marker=dict(color="#00e5ff", size=12, symbol="cross"),
                        name="Current point")
        fig.update_layout(
            title=dict(text="Expected Loss: PD vs LGD", font=dict(color="#e8eaf0",size=13)),
            plot_bgcolor=BG, paper_bgcolor=BG,
            font=dict(color=FC, size=11), height=320,
            margin=dict(l=40,r=20,t=45,b=35)
        )
        fig.update_xaxes(title_text="LGD", gridcolor=GRID)
        fig.update_yaxes(title_text="PD",  gridcolor=GRID)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        sc   = cr["Score"]
        rtng = ("AAA" if sc>900 else "AA" if sc>800 else "A" if sc>700
                else "BBB" if sc>600 else "BB" if sc>500 else "B" if sc>400 else "CCC")
        fig2 = go.Figure(go.Indicator(
            mode="gauge+number",
            value=sc,
            title=dict(text=f"Credit Score — {rtng}", font=dict(color="#e8eaf0", size=13)),
            gauge=dict(
                axis=dict(range=[0,1000], tickcolor=FC, tickfont=dict(color=FC)),
                bar=dict(color="#00e5ff"),
                bgcolor="#161b28",
                steps=[
                    dict(range=[0,   400], color="#1a0a0e"),
                    dict(range=[400, 600], color="#1a1206"),
                    dict(range=[600, 800], color="#0a1a0a"),
                    dict(range=[800,1000], color="#0a1520"),
                ],
                threshold=dict(line=dict(color="#ffd166", width=3),
                               thickness=0.8, value=700)
            ),
            number=dict(font=dict(color="#e8eaf0", size=36))
        ))
        fig2.update_layout(paper_bgcolor=BG, height=320,
                           margin=dict(l=30,r=30,t=50,b=20),
                           font=dict(color=FC))
        st.plotly_chart(fig2, use_container_width=True)

    # Summary table
    st.markdown("**Credit Risk Parameters**")
    st.dataframe(pd.DataFrame({
        "Parameter": ["PD","LGD","EAD","Expected Loss","Unexpected Loss","RWA","Score","Rating"],
        "Value":     [f"{pd_*100:.2f}%", f"{lgd*100:.0f}%", f"${ead:.0f}M",
                      f"${cr['EL']*ead:.2f}M", f"${cr['UL']*ead:.2f}M",
                      f"${cr['RWA']:.1f}M", f"{sc:.0f}", rtng]
    }), use_container_width=True, hide_index=True)

# ════════════════════════════════════════
with tab4:
    vr_pct = abs(var_red)*100
    col1, col2, col3 = st.columns(3)
    color = "green" if vr_pct >= 14 else "red"
    mbox(col1, "VaR Reduction",  f"{vr_pct:.1f}%",           color)
    mbox(col2, "Original VaR",   f"{abs(var_mc)*100:.3f}%",  "red")
    mbox(col3, "Optimized VaR",  f"{abs(var_opt)*100:.3f}%", "cyan")

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        # Weight comparison bar
        fig = dark_fig("Weight Comparison: Original vs Optimized", 300)
        x  = np.arange(len(assets))
        fig.add_trace(go.Bar(name="Original",  x=assets, y=w*100,
                             marker_color="rgba(0,229,255,0.6)"))
        fig.add_trace(go.Bar(name="Optimized", x=assets, y=opt_w*100,
                             marker_color="#69ff82"))
        fig.update_layout(barmode="group")
        fig.update_yaxes(title_text="Weight (%)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Distribution overlay
        opt_paths, _, _ = mc_var(opt_port.mean(), opt_port.std(), horizon, n_sims, conf)
        fig2 = dark_fig("Return Distribution: Original vs Optimized", 300)
        fig2.add_trace(go.Histogram(x=paths*100,     nbinsx=60, opacity=0.6,
                                    name="Original",  marker_color="#ff4d6d",
                                    marker_line_width=0))
        fig2.add_trace(go.Histogram(x=opt_paths*100, nbinsx=60, opacity=0.6,
                                    name="Optimized", marker_color="#69ff82",
                                    marker_line_width=0))
        fig2.update_layout(barmode="overlay")
        st.plotly_chart(fig2, use_container_width=True)

    # Weight delta table
    st.markdown("**Weight Changes**")
    st.dataframe(pd.DataFrame({
        "Asset":          assets,
        "Original (%)":   [f"{v*100:.1f}" for v in w],
        "Optimized (%)":  [f"{v*100:.1f}" for v in opt_w],
        "Change (pp)":    [f"{d:+.1f}" for d in (opt_w-w)*100],
    }), use_container_width=True, hide_index=True)

    # Correlation matrix
    st.markdown("**Asset Correlation Matrix**")
    corr = returns_df.corr().round(2)
    fig3 = go.Figure(go.Heatmap(
        z=corr.values, x=assets, y=assets,
        colorscale=[[0,"#ff4d6d"],[0.5,"#161b28"],[1,"#00e5ff"]],
        zmid=0, zmin=-1, zmax=1,
        text=corr.values,
        texttemplate="%{text:.2f}",
        textfont=dict(size=11),
        colorbar=dict(tickfont=dict(color=FC))
    ))
    fig3.update_layout(
        plot_bgcolor=BG, paper_bgcolor=BG,
        font=dict(color=FC, size=11),
        height=280, margin=dict(l=10,r=10,t=10,b=10)
    )
    fig3.update_xaxes(gridcolor=GRID)
    fig3.update_yaxes(gridcolor=GRID)
    st.plotly_chart(fig3, use_container_width=True)

st.divider()
st.markdown(
    f"<p style='text-align:center;color:#3a4258;font-size:0.72rem;'>"
    f"FinRisk · Confidence {conf*100:.0f}% · Horizon {horizon}D · "
    f"{n_sims:,} MC sims · Basel III IRB methodology</p>",
    unsafe_allow_html=True
)
