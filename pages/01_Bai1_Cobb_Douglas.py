"""
pages/01_Bai1_Cobb_Douglas.py
================================
Bài 1 — Hàm sản xuất Cobb-Douglas mở rộng với AI và số hóa.

Yt = At * Kt^α * Lt^β * Dt^γ * AIt^δ * Ht^θ ,  α+β+γ+δ+θ = 1

Câu 1.4.1: Ước lượng TFP At
Câu 1.4.2: Dự báo Ŷt với A̅, tính MAPE
Câu 1.4.3: Phân rã tăng trưởng (growth accounting)
Câu 1.4.4: Dự báo GDP 2030 theo kịch bản
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import get_table_1_3, CD_PARAMS
from src.utils import (
    cobb_douglas, mape, page_header, section_note,
    style_fig, QUALITATIVE_SEQ,
)

st.set_page_config(page_title="Bài 1 — Cobb-Douglas + AI", page_icon="🌱", layout="wide")

page_header(
    "Bài 1 — Hàm sản xuất Cobb-Douglas mở rộng với AI và số hóa",
    "Growth accounting & dự báo GDP Việt Nam 2030 — Cấp độ DỄ",
    icon="🌱",
)

# ─────────────────────────────────────────────────────────────────
# Lý thuyết
# ─────────────────────────────────────────────────────────────────
with st.expander("📖 Lý thuyết & mô hình toán học", expanded=False):
    st.markdown("Hàm sản xuất tổng hợp Cobb–Douglas mở rộng:")
    st.latex(r"Y_t = A_t \cdot K_t^{\alpha} \cdot L_t^{\beta} \cdot D_t^{\gamma} \cdot AI_t^{\delta} \cdot H_t^{\theta}")
    st.latex(r"\alpha + \beta + \gamma + \delta + \theta = 1 \quad \text{(lợi suất không đổi theo quy mô — CRS)}")
    st.markdown("Dạng logarit và phân rã tăng trưởng:")
    st.latex(r"\Delta \ln Y_t = \Delta \ln A_t + \alpha \Delta \ln K_t + \beta \Delta \ln L_t + \gamma \Delta \ln D_t + \delta \Delta \ln AI_t + \theta \Delta \ln H_t")
    st.markdown(
        "- $Y_t$: GDP (nghìn tỷ VND) · $K_t$: vốn vật chất · $L_t$: lao động (triệu người)\n"
        "- $D_t$: kinh tế số / GDP (%) · $AI_t$: số DN công nghệ số (nghìn) · $H_t$: lao động qua đào tạo (%)\n"
        "- $A_t$ (TFP) được giải ngược từ $A_t = Y_t / (K_t^{\\alpha} L_t^{\\beta} D_t^{\\gamma} AI_t^{\\delta} H_t^{\\theta})$"
    )
    st.caption("Nguồn: Bảng 1.3, Mục 1.2-1.3 — Đề bài cuối kì Các mô hình ra quyết định.")

# ─────────────────────────────────────────────────────────────────
# Dữ liệu
# ─────────────────────────────────────────────────────────────────
df = get_table_1_3()
YEARS = df["year"].values
Y, K, L, D, AI, H = (df[c].values.astype(float) for c in ["Y", "K", "L", "D", "AI", "H"])

# ─────────────────────────────────────────────────────────────────
# Sidebar — tham số mô hình
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Tham số hàm sản xuất")
    st.caption("Độ co giãn (α+β+γ+δ+θ = 1)")
    alpha = st.slider("α — Vốn vật chất K", 0.0, 1.0, CD_PARAMS["alpha"], 0.01)
    beta = st.slider("β — Lao động L", 0.0, 1.0, CD_PARAMS["beta"], 0.01)
    gamma = st.slider("γ — Số hóa D", 0.0, 1.0, CD_PARAMS["gamma"], 0.01)
    delta = st.slider("δ — Năng lực AI", 0.0, 1.0, CD_PARAMS["delta"], 0.01)
    theta = st.slider("θ — Nhân lực số H", 0.0, 1.0, CD_PARAMS["theta"], 0.01)

    total = alpha + beta + gamma + delta + theta
    if abs(total - 1.0) > 1e-6:
        st.warning(f"Tổng hệ số = {total:.3f} ≠ 1. Sẽ tự động chuẩn hóa lại.")
        alpha, beta, gamma, delta, theta = (v / total for v in (alpha, beta, gamma, delta, theta))

    st.divider()
    st.markdown("### 🎯 Kịch bản 2030 (Câu 1.4.4)")
    D_2030 = st.slider("D 2030 — Kinh tế số/GDP (%)", 19.5, 50.0, 30.0, 0.5)
    AI_2030 = st.number_input("AI 2030 — Số DN số (nghìn)", 80.0, 300.0, 100.0, 5.0)
    H_2030 = st.slider("H 2030 — LĐ qua đào tạo (%)", 29.2, 60.0, 35.0, 0.5)
    KL_growth = st.slider("Tăng trưởng K & L (%/năm)", 0.0, 12.0, 6.0, 0.5)
    TFP_growth = st.slider("Tăng trưởng TFP (%/năm)", -2.0, 5.0, 1.2, 0.1)

params = dict(alpha=alpha, beta=beta, gamma=gamma, delta=delta, theta=theta)

# ─────────────────────────────────────────────────────────────────
# Câu 1.4.1 — Ước lượng TFP At
# ─────────────────────────────────────────────────────────────────
st.markdown("### 1️⃣ Câu 1.4.1 — Ước lượng TFP (Aₜ)")

Y_without_A = cobb_douglas(K, L, D, AI, H, A=1.0, **params)
A = Y / Y_without_A
tfp_growth = np.diff(np.log(A)) * 100
tfp_growth_mean = np.nanmean(tfp_growth)

c1, c2, c3 = st.columns(3)
c1.metric("TFP trung bình (Ā)", f"{A.mean():.4f}")
c2.metric("Tăng trưởng TFP TB", f"{tfp_growth_mean:+.2f}%/năm")
c3.metric("TFP năm 2025", f"{A[-1]:.4f}", f"{tfp_growth[-1]:+.2f}% so 2024")

fig1 = go.Figure()
fig1.add_trace(go.Scatter(x=YEARS, y=A, mode="lines+markers", name="TFP (Aₜ)",
                           line=dict(color=QUALITATIVE_SEQ[0], width=3),
                           fill="tozeroy"))
fig1 = style_fig(fig1, "Năng suất nhân tố tổng hợp TFP (Aₜ), 2020–2025", height=380)
fig1.update_yaxes(title="Giá trị TFP")
fig1.update_xaxes(title="Năm", dtick=1)
st.plotly_chart(fig1, use_container_width=True)

# ─────────────────────────────────────────────────────────────────
# Câu 1.4.2 — Dự báo Ŷt với A trung bình, MAPE
# ─────────────────────────────────────────────────────────────────
st.markdown("### 2️⃣ Câu 1.4.2 — Sản lượng dự báo Ŷₜ vs thực tế")

A_mean = A.mean()
Y_hat = cobb_douglas(K, L, D, AI, H, A=A_mean, **params)
mape_val = mape(Y, Y_hat)

c1, c2, c3 = st.columns(3)
c1.metric("MAPE (Cobb-Douglas)", f"{mape_val:.2f}%")
c2.metric("Ā (TFP trung bình)", f"{A_mean:.4f}")
c3.metric("GDP 2025 thực tế", f"{Y[-1]:,.1f} ngh.tỷ")

fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=YEARS, y=Y, mode="lines+markers", name="GDP thực tế",
                           line=dict(color=QUALITATIVE_SEQ[0], width=3)))
fig2.add_trace(go.Scatter(x=YEARS, y=Y_hat, mode="lines+markers", name="GDP dự báo (Ā)",
                           line=dict(color=QUALITATIVE_SEQ[1], width=3, dash="dash")))
fig2 = style_fig(fig2, f"So sánh GDP thực tế vs dự báo — MAPE = {mape_val:.2f}%", height=400)
fig2.update_yaxes(title="GDP (nghìn tỷ VND)")
fig2.update_xaxes(title="Năm", dtick=1)
st.plotly_chart(fig2, use_container_width=True)

if mape_val < 5:
    section_note(f"MAPE = {mape_val:.2f}% < 5% → Mô hình Cobb-Douglas mở rộng dự báo **rất tốt**.", "success")
elif mape_val < 10:
    section_note(f"MAPE = {mape_val:.2f}% (5–10%) → Mô hình dự báo **tốt**.", "info")
else:
    section_note(f"MAPE = {mape_val:.2f}% ≥ 10% → Mô hình cần hiệu chỉnh thêm.", "warning")

# ─────────────────────────────────────────────────────────────────
# Câu 1.4.3 — Phân rã tăng trưởng (Growth Accounting)
# ─────────────────────────────────────────────────────────────────
st.markdown("### 3️⃣ Câu 1.4.3 — Phân rã đóng góp tăng trưởng (2020–2025)")

dln_Y = np.diff(np.log(Y))
dln_K, dln_L, dln_D, dln_AI, dln_H = (np.diff(np.log(x)) for x in (K, L, D, AI, H))
dln_A = np.diff(np.log(A))

contribs = {
    "TFP": dln_A,
    "Vốn K": alpha * dln_K,
    "Lao động L": beta * dln_L,
    "Số hóa D": gamma * dln_D,
    "AI": delta * dln_AI,
    "Nhân lực H": theta * dln_H,
}
avg_contribs = {k: v.mean() * 100 for k, v in contribs.items()}

col_l, col_r = st.columns([3, 2])

with col_l:
    fig3 = go.Figure()
    years_g = YEARS[1:]
    for i, (name, arr) in enumerate(contribs.items()):
        fig3.add_trace(go.Bar(x=years_g, y=arr * 100, name=name,
                               marker_color=QUALITATIVE_SEQ[i % len(QUALITATIVE_SEQ)]))
    fig3.add_trace(go.Scatter(x=years_g, y=dln_Y * 100, mode="lines+markers",
                               name="ΔlnY thực", line=dict(color="white", width=2)))
    fig3.update_layout(barmode="relative")
    fig3 = style_fig(fig3, "Phân rã đóng góp tăng trưởng theo năm", height=420)
    fig3.update_yaxes(title="Đóng góp (%/năm)")
    st.plotly_chart(fig3, use_container_width=True)

with col_r:
    factors_sorted = sorted(avg_contribs.items(), key=lambda kv: kv[1])
    fig4 = go.Figure(go.Bar(
        x=[v for _, v in factors_sorted], y=[k for k, _ in factors_sorted],
        orientation="h",
        marker_color=[QUALITATIVE_SEQ[list(avg_contribs.keys()).index(k) % len(QUALITATIVE_SEQ)]
                       for k, _ in factors_sorted],
        text=[f"{v:+.3f}%" for _, v in factors_sorted], textposition="outside",
    ))
    fig4 = style_fig(fig4, "Đóng góp TB 2020-2025 (%/năm)", height=420)
    fig4.update_xaxes(title="Đóng góp (%/năm)")
    st.plotly_chart(fig4, use_container_width=True)

avg_total = sum(avg_contribs.values())
top_factor = max(avg_contribs, key=lambda k: avg_contribs[k])
section_note(
    f"Tăng trưởng GDP trung bình **{dln_Y.mean()*100:.2f}%/năm**. "
    f"Nhân tố đóng góp lớn nhất: **{top_factor}** "
    f"({avg_contribs[top_factor]:+.3f}%/năm, ~{avg_contribs[top_factor]/avg_total*100:.1f}% tổng tăng trưởng). "
    f"TFP đóng góp {avg_contribs['TFP']:+.3f}%/năm — phản ánh chất lượng tăng trưởng "
    f"{'đang cải thiện' if avg_contribs['TFP'] > 0 else 'còn phụ thuộc nhiều vào tích lũy yếu tố đầu vào'}.",
    "info",
)

# ─────────────────────────────────────────────────────────────────
# Câu 1.4.4 — Dự báo GDP 2030
# ─────────────────────────────────────────────────────────────────
st.markdown("### 4️⃣ Câu 1.4.4 — Dự báo GDP Việt Nam đến năm 2030")

T_sim = 5
years_sim = np.arange(2025, 2031)
K_sim = K[-1] * (1 + KL_growth / 100) ** np.arange(T_sim + 1)
L_sim = L[-1] * (1 + KL_growth / 100) ** np.arange(T_sim + 1)
A_sim = A[-1] * (1 + TFP_growth / 100) ** np.arange(T_sim + 1)
D_sim = np.linspace(D[-1], D_2030, T_sim + 1)
AI_sim = np.linspace(AI[-1], AI_2030, T_sim + 1)
H_sim = np.linspace(H[-1], H_2030, T_sim + 1)

Y_sim = np.array([
    cobb_douglas(K_sim[t], L_sim[t], D_sim[t], AI_sim[t], H_sim[t], A=A_sim[t], **params)
    for t in range(T_sim + 1)
])

gdp_2030 = Y_sim[-1]
cagr = (Y_sim[-1] / Y_sim[0]) ** (1 / T_sim) - 1

c1, c2, c3 = st.columns(3)
c1.metric("GDP dự báo 2030", f"{gdp_2030:,.0f} ngh.tỷ")
c2.metric("CAGR 2025-2030", f"{cagr*100:.2f}%/năm",
          "Đạt mục tiêu 7%" if cagr * 100 >= 7 else "Chưa đạt mục tiêu 7%")
c3.metric("GDP 2030 / GDP 2025", f"{gdp_2030/Y_sim[0]:.2f}x")

fig5 = go.Figure()
fig5.add_trace(go.Scatter(x=YEARS, y=Y, mode="lines+markers", name="Thực tế (2020-2025)",
                           line=dict(color=QUALITATIVE_SEQ[0], width=3)))
fig5.add_trace(go.Scatter(x=years_sim, y=Y_sim, mode="lines+markers", name="Dự báo (2025-2030)",
                           line=dict(color=QUALITATIVE_SEQ[1], width=3, dash="dash")))
fig5 = style_fig(fig5, "GDP Việt Nam — thực tế & dự báo đến 2030", height=420)
fig5.update_yaxes(title="GDP (nghìn tỷ VND)")
fig5.update_xaxes(title="Năm", dtick=1)
st.plotly_chart(fig5, use_container_width=True)

with st.expander("📋 Bảng quỹ đạo mô phỏng 2025-2030"):
    df_sim = pd.DataFrame({
        "Năm": years_sim, "K (ngh.tỷ)": K_sim, "L (triệu)": L_sim,
        "D (%)": D_sim, "AI (ngh.DN)": AI_sim, "H (%)": H_sim,
        "TFP (At)": A_sim, "GDP dự báo (ngh.tỷ)": Y_sim,
    })
    st.dataframe(df_sim.style.format(precision=2), use_container_width=True)

target_msg = (
    f"Với kịch bản D→{D_2030:.0f}%, AI→{AI_2030:.0f} ngh.DN, H→{H_2030:.0f}%, "
    f"K & L tăng {KL_growth:.1f}%/năm, TFP +{TFP_growth:.1f}%/năm: "
    f"GDP 2030 ước đạt **{gdp_2030:,.0f} nghìn tỷ VND**, CAGR **{cagr*100:.2f}%/năm**."
)
if cagr * 100 >= 7:
    section_note(target_msg + " Mục tiêu tăng trưởng ~7%/năm theo Văn kiện Đại hội XIII **có thể đạt được**.", "success")
else:
    section_note(target_msg + " Mục tiêu tăng trưởng ~7%/năm **chưa đạt** — cần đẩy nhanh hơn tốc độ số hóa, AI hoặc TFP.", "warning")
