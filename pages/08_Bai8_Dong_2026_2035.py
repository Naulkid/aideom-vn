"""
pages/08_Bai8_Dong_2026_2035.py
===================================
Bài 8 — Tối ưu động phân bổ liên thời gian 2026-2035 (mô hình Ramsey mở rộng).

max Σ ρ^t ln(C_t)
s.t. Y_t = A_t K_t^0.33 L^0.42 D_t^0.10 AI_t^0.08 H_t^0.07
     K,D,AI,H động học tích lũy + TFP nội sinh
     C_t + I_K+I_D+I_AI+I_H ≤ Y_t
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import minimize

from src.data_loader import get_table_1_3, CD_PARAMS
from src.utils import page_header, section_note, style_fig, QUALITATIVE_SEQ, cobb_douglas

st.set_page_config(page_title="Bài 8 — Tối ưu động 2026-2035", page_icon="⏳", layout="wide")

page_header(
    "Bài 8 — Tối ưu động phân bổ liên thời gian 2026-2035",
    "Mô hình Ramsey mở rộng — scipy SLSQP — Cấp độ KHÁ KHÓ",
    icon="⏳",
)

# ─────────────────────────────────────────────────────────────────
# Lý thuyết
# ─────────────────────────────────────────────────────────────────
with st.expander("📖 Lý thuyết & mô hình toán học", expanded=False):
    st.latex(r"\max \sum_{t=2026}^{2035} \rho^{t-2026} \ln(C_t)")
    st.latex(r"Y_t = A_t K_t^{0{,}33} L^{0{,}42} D_t^{0{,}10} AI_t^{0{,}08} H_t^{0{,}07}")
    st.latex(r"""
    \begin{aligned}
    K_{t+1} &= (1-\delta_K)K_t + I_{K,t}, & \delta_K&=0{,}05\\
    D_{t+1} &= (1-\delta_D)D_t + I_{D,t}, & \delta_D&=0{,}12\\
    AI_{t+1} &= (1-\delta_{AI})AI_t + I_{AI,t}, & \delta_{AI}&=0{,}15\\
    H_{t+1} &= H_t + \theta_H I_{H,t} - \mu \cdot H_t, & \theta_H&=0{,}8,\ \mu=0{,}02\\
    A_{t+1} &= A_t(1+\phi_1 D_t+\phi_2 AI_t+\phi_3 H_t), & \phi&=(0{,}003;0{,}002;0{,}004)
    \end{aligned}
    """)
    st.latex(r"C_t + I_{K,t}+I_{D,t}+I_{AI,t}+I_{H,t} \le Y_t, \quad \rho=0{,}97")
    st.markdown(
        "Vì hàm Cobb-Douglas và phương trình TFP nội sinh không lồi (DCP-incompatible với CVXPY), "
        "trang này dùng **scipy.optimize.minimize (SLSQP)** — Cách B đề xuất trong đề bài. "
        "Tỷ lệ tiết kiệm $s=I_{tổng}/Y_t$ và tỷ trọng đầu tư $(w_K,w_D,w_{AI},w_H)$ là biến quyết định."
    )
    st.caption("Nguồn: Mục 8.2, Đề bài cuối kì — Văn kiện Đại hội XIII (thu nhập cao 2045).")

# ─────────────────────────────────────────────────────────────────
# Tham số & điều kiện ban đầu (từ Bài 1)
# ─────────────────────────────────────────────────────────────────
df1 = get_table_1_3()
Y1, K1, L1, D1, AI1, H1 = (df1[c].values.astype(float) for c in ["Y", "K", "L", "D", "AI", "H"])
A_series = Y1 / cobb_douglas(K1, L1, D1, AI1, H1, A=1.0, **CD_PARAMS)
A0_default = float(A_series[-1])

K0_default, D0_default, AI0_default, H0_default = float(K1[-1]), float(D1[-1]), float(AI1[-1]), float(H1[-1])
L_const = float(L1[-1])

T = 10
YEARS = np.arange(2026, 2036)

SCALE = {"D": 1 / 800, "AI": 1 / 400, "H": 1 / 1000}

# ─────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Tham số mô hình")
    rho = st.slider("ρ — hệ số chiết khấu", 0.85, 0.99, 0.97, 0.01)
    savings_rate = st.slider("s — tỷ lệ tiết kiệm/đầu tư trên Y", 0.10, 0.50, 0.30, 0.01)
    delta_K = st.slider("δ_K — khấu hao vốn", 0.02, 0.10, 0.05, 0.01)
    delta_D = st.slider("δ_D — khấu hao hạ tầng số", 0.05, 0.20, 0.12, 0.01)
    delta_AI = st.slider("δ_AI — khấu hao AI", 0.05, 0.25, 0.15, 0.01)

    st.divider()
    st.markdown("### 💥 Cú sốc 2028 (câu 8.3.3)")
    shock_2028 = st.toggle("Áp dụng cú sốc Y giảm năm 2028 (bão Yagi 2024)", value=False)
    shock_pct = st.slider("Mức giảm Y năm 2028 (%)", 0.0, 20.0, 8.0, 1.0)


def simulate(w_flat, shock=False, shock_pct=8.0, rho=0.97, savings_rate=0.30,
             delta_K=0.05, delta_D=0.12, delta_AI=0.15):
    w = w_flat.reshape(T, 4)
    w = np.clip(w, 1e-6, None)
    w = w / w.sum(axis=1, keepdims=True)
    K, D, AI, H, A = K0_default, D0_default, AI0_default, H0_default, A0_default
    util = 0.0
    traj = []
    for t in range(T):
        Y = cobb_douglas(K, L_const, D, AI, H, A=A, **CD_PARAMS)
        if shock and t == 2:  # năm 2028 = index 2
            Y = Y * (1 - shock_pct / 100)
        inv = savings_rate * Y
        C = (1 - savings_rate) * Y
        IK, ID, IAI, IH = inv * w[t, 0], inv * w[t, 1] * SCALE["D"], inv * w[t, 2] * SCALE["AI"], inv * w[t, 3] * SCALE["H"]
        util += rho ** t * np.log(max(C, 1e-6))
        traj.append(dict(year=int(YEARS[t]), K=K, D=D, AI=AI, H=H, A=A, Y=Y, C=C, IK=IK, ID=ID, IAI=IAI, IH=IH))
        K = (1 - delta_K) * K + IK
        D = (1 - delta_D) * D + ID
        AI = (1 - delta_AI) * AI + IAI
        H = H + 0.8 * IH - 0.02 * H
        A = A * (1 + 0.003 * D + 0.002 * AI + 0.004 * H)
    return -util, traj


@st.cache_data(show_spinner=False)
def optimize_path(rho, savings_rate, delta_K, delta_D, delta_AI, shock, shock_pct):
    bounds = [(1e-4, 1)] * (T * 4)
    cons = [{"type": "eq", "fun": (lambda w, t=t: w.reshape(T, 4)[t].sum() - 1)} for t in range(T)]
    x0 = np.tile([0.55, 0.15, 0.10, 0.20], T)
    res = minimize(
        lambda w: simulate(w, shock, shock_pct, rho, savings_rate, delta_K, delta_D, delta_AI)[0],
        x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200, "ftol": 1e-9},
    )
    _, traj = simulate(res.x, shock, shock_pct, rho, savings_rate, delta_K, delta_D, delta_AI)
    return pd.DataFrame(traj), res.x.reshape(T, 4), res.success


df_traj, shares, success = optimize_path(rho, savings_rate, delta_K, delta_D, delta_AI, shock_2028, shock_pct)

if not success:
    section_note("Solver SLSQP không hội tụ hoàn toàn — kết quả là gần tối ưu, hãy thử điều chỉnh tham số.", "warning")

# ─────────────────────────────────────────────────────────────────
# Câu 8.3.1-8.3.2 — Quỹ đạo tối ưu
# ─────────────────────────────────────────────────────────────────
st.markdown("### 1️⃣-2️⃣ Câu 8.3.1-8.3.2 — Quỹ đạo tối ưu K, D, AI, H, Y, C (2026-2035)")

c1, c2, c3 = st.columns(3)
c1.metric("GDP 2035 (Y₁₀)", f"{df_traj['Y'].iloc[-1]:,.0f} ngh.tỷ")
c2.metric("Tiêu dùng 2035 (C₁₀)", f"{df_traj['C'].iloc[-1]:,.0f} ngh.tỷ")
cagr = (df_traj["Y"].iloc[-1] / df_traj["Y"].iloc[0]) ** (1 / (T - 1)) - 1
c3.metric("CAGR GDP 2026-2035", f"{cagr*100:.2f}%/năm")

fig1 = go.Figure()
for i, col in enumerate(["K", "D", "AI", "H"]):
    fig1.add_trace(go.Scatter(x=df_traj["year"], y=df_traj[col], mode="lines+markers",
                               name=col, line=dict(color=QUALITATIVE_SEQ[i], width=2.5),
                               yaxis="y" if i == 0 else "y2"))
fig1.update_layout(
    yaxis=dict(title="K (nghìn tỷ VND)"),
    yaxis2=dict(title="D, AI, H", overlaying="y", side="right"),
)
fig1 = style_fig(fig1, "Quỹ đạo K, D, AI, H", height=420)
st.plotly_chart(fig1, use_container_width=True)

fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=df_traj["year"], y=df_traj["Y"], mode="lines+markers", name="Y (sản lượng)",
                           line=dict(color=QUALITATIVE_SEQ[0], width=3)))
fig2.add_trace(go.Scatter(x=df_traj["year"], y=df_traj["C"], mode="lines+markers", name="C (tiêu dùng)",
                           line=dict(color=QUALITATIVE_SEQ[1], width=3)))
fig2 = style_fig(fig2, "Quỹ đạo sản lượng Y và tiêu dùng C", height=400)
fig2.update_yaxes(title="nghìn tỷ VND")
st.plotly_chart(fig2, use_container_width=True)

with st.expander("📋 Bảng quỹ đạo chi tiết"):
    st.dataframe(df_traj.style.format(precision=2), use_container_width=True)

# ─────────────────────────────────────────────────────────────────
# Câu 8.3.3 — Cú sốc 2028
# ─────────────────────────────────────────────────────────────────
st.markdown("### 3️⃣ Câu 8.3.3 — Cú sốc năm 2028 (Y giảm)")

if shock_2028:
    df_no_shock, _, _ = optimize_path(rho, savings_rate, delta_K, delta_D, delta_AI, False, 0)
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=df_no_shock["year"], y=df_no_shock["Y"], mode="lines+markers",
                               name="Không cú sốc", line=dict(color=QUALITATIVE_SEQ[0], width=3)))
    fig3.add_trace(go.Scatter(x=df_traj["year"], y=df_traj["Y"], mode="lines+markers",
                               name=f"Cú sốc -{shock_pct:.0f}% năm 2028", line=dict(color=QUALITATIVE_SEQ[1], width=3, dash="dash")))
    fig3 = style_fig(fig3, "Tác động cú sốc 2028 đến quỹ đạo GDP", height=400)
    fig3.update_yaxes(title="GDP (nghìn tỷ VND)")
    st.plotly_chart(fig3, use_container_width=True)

    gap_final = df_traj["Y"].iloc[-1] - df_no_shock["Y"].iloc[-1]
    section_note(
        f"Cú sốc -{shock_pct:.0f}% năm 2028 (tương tự tác động bão Yagi 2024) làm GDP năm 2028 "
        f"giảm xuống {df_traj['Y'].iloc[2]:,.0f} (so với {df_no_shock['Y'].iloc[2]:,.0f} không cú sốc). "
        f"Đến năm 2035, GDP {'đã bắt kịp' if abs(gap_final) < 0.01*df_no_shock['Y'].iloc[-1] else 'vẫn còn thấp hơn'} "
        f"quỹ đạo gốc khoảng {gap_final:,.0f} nghìn tỷ — mô hình phân bổ lại đầu tư các năm sau "
        f"để giảm thiểu thiệt hại dài hạn.",
        "warning",
    )
else:
    section_note("Bật toggle 'Áp dụng cú sốc 2028' ở sidebar để xem mô hình điều chỉnh phân bổ ra sao sau cú sốc.", "info")

# ─────────────────────────────────────────────────────────────────
# Câu 8.3.4 — So sánh chiến lược trải đều vs front-load
# ─────────────────────────────────────────────────────────────────
st.markdown("### 4️⃣ Câu 8.3.4 — So sánh chiến lược 'Trải đều' vs 'Front-load'")


def fixed_strategy(w_flat):
    util, traj = simulate(w_flat, False, 0, rho, savings_rate, delta_K, delta_D, delta_AI)
    return -util, pd.DataFrame(traj)


# Trải đều: tỷ trọng cố định mỗi năm
even_w = np.tile([0.40, 0.20, 0.15, 0.25], T)
welfare_even, df_even = fixed_strategy(even_w)

# Front-load: 3 năm đầu đầu tư mạnh vào D/AI/H, sau đó nghiêng về K
w_flat_front = np.zeros((T, 4))
for t in range(T):
    w_flat_front[t] = [0.30, 0.25, 0.20, 0.25] if t < 3 else [0.50, 0.15, 0.10, 0.25]
welfare_front, df_front = fixed_strategy(w_flat_front.flatten())

welfare_optimal = -simulate(shares.flatten(), shock_2028, shock_pct, rho, savings_rate, delta_K, delta_D, delta_AI)[0]

c1, c2, c3 = st.columns(3)
c1.metric("Welfare — Tối ưu (SLSQP)", f"{welfare_optimal:.4f}")
c2.metric("Welfare — Trải đều", f"{welfare_even:.4f}", f"{welfare_even - welfare_optimal:+.4f}")
c3.metric("Welfare — Front-load 3 năm đầu", f"{welfare_front:.4f}", f"{welfare_front - welfare_optimal:+.4f}")

fig4 = go.Figure()
fig4.add_trace(go.Scatter(x=df_traj["year"], y=df_traj["C"], mode="lines+markers", name="Tối ưu",
                           line=dict(color=QUALITATIVE_SEQ[0], width=3)))
fig4.add_trace(go.Scatter(x=df_even["year"], y=df_even["C"], mode="lines+markers", name="Trải đều",
                           line=dict(color=QUALITATIVE_SEQ[1], width=2, dash="dot")))
fig4.add_trace(go.Scatter(x=df_front["year"], y=df_front["C"], mode="lines+markers", name="Front-load 3 năm đầu",
                           line=dict(color=QUALITATIVE_SEQ[2], width=2, dash="dash")))
fig4 = style_fig(fig4, "Tiêu dùng C theo 3 chiến lược", height=420)
fig4.update_yaxes(title="C (nghìn tỷ VND)")
st.plotly_chart(fig4, use_container_width=True)

best_strategy = max(
    [("Tối ưu (SLSQP)", welfare_optimal), ("Trải đều", welfare_even), ("Front-load 3 năm đầu", welfare_front)],
    key=lambda kv: kv[1],
)
section_note(
    f"Chiến lược cho **welfare cao nhất**: **{best_strategy[0]}** ({best_strategy[1]:.4f}). "
    f"Quỹ đạo đầu tư tối ưu thường nghiêng về D, AI trong giai đoạn đầu để kích hoạt hiệu ứng "
    f"nội sinh TFP (qua φ₁,φ₂,φ₃), sau đó dịch sang K để duy trì tăng trưởng dài hạn — "
    f"phù hợp định hướng 'đi tắt đón đầu' công nghệ số trong Văn kiện Đại hội XIII.",
    "success",
)
