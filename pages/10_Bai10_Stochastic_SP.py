"""
pages/10_Bai10_Stochastic_SP.py
===================================
Bai 10 - Quy hoach ngau nhien hai giai doan duoi bat dinh.

max c'x + Sum p_s Q(x,s)
First-stage: x_j (I,D,AI,H), Sum x_j <= 65000
Second-stage: y_s_j, Sum y_s_j <= 15000, y_s_AI <= 0.5*x_H
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pulp
import streamlit as st

from src.utils import page_header, section_note, style_fig, QUALITATIVE_SEQ

st.set_page_config(page_title="Bài 10 — Stochastic SP", page_icon="🎲", layout="wide")

page_header(
    "Bài 10 — Quy hoạch ngẫu nhiên hai giai đoạn dưới bất định",
    "Pyomo/PuLP — VSS, EVPI — 4 kịch bản kinh tế toàn cầu — Cấp độ KHÓ",
    icon="🎲",
)

with st.expander("📖 Lý thuyết & mô hình toán học", expanded=False):
    st.latex(r"\max \; c'x + \sum_{s\in S} p_s\, Q(x,s)")
    st.latex(r"""
    \begin{aligned}
    \text{First-stage: } & \sum_j x_j \le 65{.}000, \quad x_j \ge 0\\
    \text{Second-stage: } & \sum_j y^s_j \le 15{.}000, \quad y^s_{AI} \le \lambda \cdot x_H, \quad y^s_j \ge 0 \quad \forall s
    \end{aligned}
    """)
    st.latex(r"\text{Objective} = \sum_j \beta_j x_j + \sum_s p_s \sum_j \beta^s_j y^s_j")
    st.markdown(
        "**VSS** (Value of Stochastic Solution) = $Z_{SP}^* - Z_{EEV}$ — lợi ích của việc cân nhắc "
        "bất định khi quyết định. **EVPI** (Expected Value of Perfect Information) = "
        "$Z_{WS} - Z_{SP}^*$ — giá trị của thông tin hoàn hảo (wait-and-see)."
    )
    st.caption("Nguồn: Mục 10.2-10.4, Đề bài cuối kì — độ mở thương mại VN ≈180% GDP 2025.")

J = ["I", "D", "AI", "H"]
J_VI = {"I": "Hạ tầng số", "D": "Chuyển đổi số", "AI": "Năng lực AI", "H": "Nhân lực"}
S = ["s1", "s2", "s3", "s4"]
S_VI = {"s1": "Lạc quan", "s2": "Cơ sở", "s3": "Bi quan", "s4": "Khủng hoảng"}

SCENARIOS = pd.DataFrame({
    "Kịch bản": ["s1. Lạc quan", "s2. Cơ sở", "s3. Bi quan", "s4. Khủng hoảng"],
    "Tăng trưởng TG (%)": [3.5, 2.8, 1.5, 0.2],
    "FDI VN (tỷ USD/năm)": [32.0, 27.0, 20.0, 12.0],
    "Xuất khẩu VN tăng (%)": [12.0, 8.0, 3.0, -5.0],
    "Xác suất": [0.30, 0.45, 0.20, 0.05],
})
st.dataframe(SCENARIOS, use_container_width=True, hide_index=True)

BETA = {"I": 1.00, "D": 1.10, "AI": 1.25, "H": 0.95}
BETA_S = {
    ("s1", "I"): 1.25, ("s1", "D"): 1.35, ("s1", "AI"): 1.55, ("s1", "H"): 1.05,
    ("s2", "I"): 1.00, ("s2", "D"): 1.10, ("s2", "AI"): 1.25, ("s2", "H"): 0.95,
    ("s3", "I"): 0.75, ("s3", "D"): 0.85, ("s3", "AI"): 0.90, ("s3", "H"): 1.00,
    ("s4", "I"): 0.40, ("s4", "D"): 0.50, ("s4", "AI"): 0.55, ("s4", "H"): 1.10,
}
P = {"s1": 0.30, "s2": 0.45, "s3": 0.20, "s4": 0.05}

with st.sidebar:
    st.markdown("### ⚙️ Tham số bài toán")
    budget1 = st.slider("Ngân sách giai đoạn 1 (tỷ VND)", 50_000, 80_000, 65_000, 1_000)
    budget2 = st.slider("Ngân sách dự phòng giai đoạn 2 (tỷ VND)", 5_000, 25_000, 15_000, 1_000)
    ai_h_ratio = st.slider("λ — y_AI ≤ λ·x_H", 0.0, 2.0, 0.5, 0.1)
    h_min1 = st.slider("Sàn nhân lực số giai đoạn 1 (x_H ≥)", 0, 30_000, 10_000, 1_000)


def solve_sp(budget1, budget2, ai_h_ratio, h_min1):
    m = pulp.LpProblem("SP", pulp.LpMaximize)
    x = pulp.LpVariable.dicts("x", J, lowBound=0)
    y = pulp.LpVariable.dicts("y", (S, J), lowBound=0)
    m += pulp.lpSum(BETA[j] * x[j] for j in J) + pulp.lpSum(
        P[s] * pulp.lpSum(BETA_S[(s, j)] * y[s][j] for j in J) for s in S
    )
    m += pulp.lpSum(x[j] for j in J) <= budget1
    m += x["H"] >= h_min1
    for s in S:
        m += pulp.lpSum(y[s][j] for j in J) <= budget2
        m += y[s]["AI"] <= ai_h_ratio * x["H"]
    m.solve(pulp.PULP_CBC_CMD(msg=0))
    return pulp.value(m.objective), {j: x[j].value() for j in J}, {s: {j: y[s][j].value() for j in J} for s in S}


def solve_det(beta_dict, budget1, budget2, ai_h_ratio, h_min1):
    m = pulp.LpProblem("Det", pulp.LpMaximize)
    x = pulp.LpVariable.dicts("x", J, lowBound=0)
    y = pulp.LpVariable.dicts("y", J, lowBound=0)
    m += pulp.lpSum(BETA[j] * x[j] for j in J) + pulp.lpSum(beta_dict[j] * y[j] for j in J)
    m += pulp.lpSum(x[j] for j in J) <= budget1
    m += x["H"] >= h_min1
    m += pulp.lpSum(y[j] for j in J) <= budget2
    m += y["AI"] <= ai_h_ratio * x["H"]
    m.solve(pulp.PULP_CBC_CMD(msg=0))
    return pulp.value(m.objective), {j: x[j].value() for j in J}, {j: y[j].value() for j in J}


def evaluate_x_fixed(x_fixed, budget2, ai_h_ratio):
    total = sum(BETA[j] * x_fixed[j] for j in J)
    for s in S:
        m = pulp.LpProblem("rec", pulp.LpMaximize)
        y = pulp.LpVariable.dicts("y", J, lowBound=0)
        m += pulp.lpSum(BETA_S[(s, j)] * y[j] for j in J)
        m += pulp.lpSum(y[j] for j in J) <= budget2
        m += y["AI"] <= ai_h_ratio * x_fixed["H"]
        m.solve(pulp.PULP_CBC_CMD(msg=0))
        total += P[s] * pulp.value(m.objective)
    return total


# ─────────────────────────────────────────────────────────────────
# Câu 10.5.1 — SP first-stage
# ─────────────────────────────────────────────────────────────────
st.markdown("### 1️⃣ Câu 10.5.1 — Quyết định first-stage tối ưu (SP)")

Z_sp, x_sp, y_sp = solve_sp(budget1, budget2, ai_h_ratio, h_min1)

c1, c2, c3, c4, c5 = st.columns(5)
for col, j in zip([c1, c2, c3, c4], J):
    col.metric(f"x_{j} ({J_VI[j]})", f"{x_sp[j]:,.0f} tỷ")
c5.metric("Z* (SP)", f"{Z_sp:,.1f}")

fig1 = go.Figure(go.Bar(
    x=[J_VI[j] for j in J], y=[x_sp[j] for j in J], marker_color=QUALITATIVE_SEQ[:4],
    text=[f"{x_sp[j]:,.0f}" for j in J], textposition="outside",
))
fig1 = style_fig(fig1, "Phân bổ first-stage (here-and-now)", height=380)
fig1.update_yaxes(title="Tỷ VND")
st.plotly_chart(fig1, use_container_width=True)

df_y = pd.DataFrame({J_VI[j]: [y_sp[s][j] for s in S] for j in J}, index=[S_VI[s] for s in S])
st.markdown("**Phân bổ second-stage (recourse) theo kịch bản:**")
st.dataframe(df_y.style.format("{:,.0f}"), use_container_width=True)

# ─────────────────────────────────────────────────────────────────
# Câu 10.5.2 — So sánh SP vs EV
# ─────────────────────────────────────────────────────────────────
st.markdown("### 2️⃣ Câu 10.5.2 — So sánh lời giải EV vs SP")

beta_avg = {j: sum(P[s] * BETA_S[(s, j)] for s in S) for j in J}
Z_ev, x_ev, y_ev = solve_det(beta_avg, budget1, budget2, ai_h_ratio, h_min1)

df_compare = pd.DataFrame({
    "Hạng mục": [J_VI[j] for j in J],
    "x (EV)": [x_ev[j] for j in J],
    "x (SP)": [x_sp[j] for j in J],
})
fig2 = go.Figure()
fig2.add_trace(go.Bar(x=df_compare["Hạng mục"], y=df_compare["x (EV)"], name="EV (kịch bản TB)", marker_color=QUALITATIVE_SEQ[0]))
fig2.add_trace(go.Bar(x=df_compare["Hạng mục"], y=df_compare["x (SP)"], name="SP (ngẫu nhiên)", marker_color=QUALITATIVE_SEQ[1]))
fig2.update_layout(barmode="group")
fig2 = style_fig(fig2, "So sánh quyết định first-stage: EV vs SP", height=400)
fig2.update_yaxes(title="Tỷ VND")
st.plotly_chart(fig2, use_container_width=True)

# ─────────────────────────────────────────────────────────────────
# Câu 10.5.3 — VSS & EVPI
# ─────────────────────────────────────────────────────────────────
st.markdown("### 3️⃣ Câu 10.5.3 — VSS và EVPI")

Z_eev = evaluate_x_fixed(x_ev, budget2, ai_h_ratio)
VSS = Z_sp - Z_eev

total_ws = 0.0
for s in S:
    beta_s_dict = {j: BETA_S[(s, j)] for j in J}
    Z_s, _, _ = solve_det(beta_s_dict, budget1, budget2, ai_h_ratio, h_min1)
    total_ws += P[s] * Z_s
EVPI = total_ws - Z_sp

c1, c2, c3, c4 = st.columns(4)
c1.metric("Z* (SP)", f"{Z_sp:,.2f}")
c2.metric("Z (EEV)", f"{Z_eev:,.2f}")
c3.metric("VSS", f"{VSS:,.2f}")
c4.metric("EVPI", f"{EVPI:,.2f}")

if abs(VSS) < 1e-6 and abs(EVPI) < 1e-6:
    section_note(
        "Với tham số hiện tại, **VSS ≈ 0 và EVPI ≈ 0** — quyết định first-stage tối ưu của EV "
        "trùng với SP (do hệ số β chiếm ưu thế áp đảo cho AI/H bất kể kịch bản, và ràng buộc "
        "y_AI≤λ·x_H không đổi giữa các kịch bản). Đây là kết quả **đúng về toán học** nhưng "
        "cho thấy mô hình hiện tại chưa nhạy với bất định — hãy thử tăng λ hoặc thay đổi sàn x_H "
        "ở sidebar để tạo ra đánh đổi rõ hơn giữa các kịch bản.",
        "info",
    )
else:
    section_note(
        f"VSS = {VSS:,.2f} {'> 0' if VSS > 0 else '≤ 0'} cho thấy việc cân nhắc bất định khi quyết định "
        f"{'mang lại lợi ích thực' if VSS > 0 else 'không cải thiện so với lời giải kỳ vọng (EV)'}. "
        f"EVPI = {EVPI:,.2f} đo giá trị của thông tin hoàn hảo — nếu Chính phủ biết chắc kịch bản "
        f"nào sẽ xảy ra, lợi ích kỳ vọng có thể tăng thêm tối đa {EVPI:,.2f} đơn vị.",
        "success" if VSS > 0 else "info",
    )

# ─────────────────────────────────────────────────────────────────
# Câu 10.5.4 — Robust optimization (minimax regret)
# ─────────────────────────────────────────────────────────────────
st.markdown("### 4️⃣ Câu 10.5.4 — Robust optimization (Minimax Regret)")

# Với mỗi kịch bản, tính Z* riêng (best-case cho kịch bản đó)
Z_star_per_scenario = {}
for s in S:
    beta_s_dict = {j: BETA_S[(s, j)] for j in J}
    Z_s, _, _ = solve_det(beta_s_dict, budget1, budget2, ai_h_ratio, h_min1)
    Z_star_per_scenario[s] = Z_s

# Regret của lời giải SP trong mỗi kịch bản = Z*_s - Z_SP_đánh giá trong kịch bản s
regret_sp = {}
for s in S:
    val = sum(BETA[j] * x_sp[j] for j in J)
    m = pulp.LpProblem("eval", pulp.LpMaximize)
    y = pulp.LpVariable.dicts("y", J, lowBound=0)
    m += pulp.lpSum(BETA_S[(s, j)] * y[j] for j in J)
    m += pulp.lpSum(y[j] for j in J) <= budget2
    m += y["AI"] <= ai_h_ratio * x_sp["H"]
    m.solve(pulp.PULP_CBC_CMD(msg=0))
    val += pulp.value(m.objective)
    regret_sp[s] = Z_star_per_scenario[s] - val

df_regret = pd.DataFrame({
    "Kịch bản": [S_VI[s] for s in S],
    "Z* riêng kịch bản": [Z_star_per_scenario[s] for s in S],
    "Regret của SP": [regret_sp[s] for s in S],
})
fig3 = go.Figure(go.Bar(
    x=df_regret["Kịch bản"], y=df_regret["Regret của SP"],
    marker_color=QUALITATIVE_SEQ[3],
    text=[f"{v:,.1f}" for v in df_regret["Regret của SP"]], textposition="outside",
))
fig3 = style_fig(fig3, "Regret của lời giải SP theo từng kịch bản", height=380)
fig3.update_yaxes(title="Regret")
st.plotly_chart(fig3, use_container_width=True)

max_regret_scenario = df_regret.loc[df_regret["Regret của SP"].idxmax(), "Kịch bản"]
max_regret = df_regret["Regret của SP"].max()
section_note(
    f"Regret lớn nhất của lời giải SP xảy ra ở kịch bản **{max_regret_scenario}** "
    f"(regret = {max_regret:,.2f}). Lời giải SP cân bằng tốt giữa các kịch bản nhưng vẫn "
    f"có 'điểm yếu' tại kịch bản khủng hoảng — phù hợp với nguyên tắc 'minimax regret' "
    f"khi Chính phủ muốn tránh kết quả tồi tệ nhất hơn là tối đa hóa kỳ vọng.",
    "info",
)
