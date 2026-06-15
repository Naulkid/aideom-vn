"""
pages/09_Bai9_LaoDong_AI.py
===============================
Bai 9 - Tac dong AI toi thi truong lao dong Viet Nam.

NetJob_i = NewJob_AI_i + UpgradeJob_i - DisplacedJob_i
max Sum NetJob_i  s.t.  Sum(x_AI+x_H) <= Budget, NetJob_i >= 0, Displaced_i <= RetrainCap_i
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import cvxpy as cp
import streamlit as st

from src.utils import page_header, section_note, style_fig, QUALITATIVE_SEQ

st.set_page_config(page_title="Bài 9 — Lao động & AI", page_icon="👷", layout="wide")

page_header(
    "Bài 9 — Tác động AI tới thị trường lao động Việt Nam",
    "NetJob ròng theo ngành — CVXPY — ILO/OECD AI Employment 2024 — Cấp độ KHÁ KHÓ",
    icon="👷",
)

with st.expander("📖 Lý thuyết & mô hình toán học", expanded=False):
    st.latex(r"NetJob_i = NewJob^{AI}_i + UpgradeJob_i - DisplacedJob^{Automation}_i")
    st.latex(r"""
    \begin{aligned}
    NewJob_i &\approx a_{1i}\, x^{AI}_i\\
    UpgradeJob_i &= b_{1i}\, x^{H}_i\\
    DisplacedJob_i &= c_{1i} \cdot risk_i \cdot x^{AI}_i\\
    RetrainingCapacity_i &= d_{1i}\, x^{H}_i
    \end{aligned}
    """)
    st.latex(r"\max \sum_i NetJob_i \ \text{ s.t. } \sum_i (x^{AI}_i + x^{H}_i) \le Budget,\ NetJob_i \ge 0,\ DisplacedJob_i \le RetrainingCapacity_i")
    st.caption("Nguồn: Mục 9.2-9.3, Đề bài cuối kì — ILO Vietnam 2024, OECD AI Employment Report 2024.")

SECTORS = pd.DataFrame({
    "name": ["Nông-Lâm-Thủy sản", "CN chế biến chế tạo", "Xây dựng", "Bán buôn-bán lẻ",
             "Tài chính-Ngân hàng", "Logistics-Vận tải", "CNTT-Truyền thông", "Giáo dục-Đào tạo"],
    "labor": [13.20, 11.50, 4.80, 7.80, 0.55, 1.95, 0.62, 2.15],
    "risk": [18, 42, 25, 38, 52, 35, 28, 22],
    "a1": [8.5, 32.5, 12.8, 22.4, 45.8, 28.5, 62.5, 18.5],
    "b1": [45.0, 28.0, 35.0, 32.0, 22.0, 30.0, 20.0, 55.0],
    "c1": [5.2, 62.4, 18.5, 48.2, 72.5, 42.8, 32.5, 12.5],
    "d1": [50.0, 32.0, 42.0, 38.0, 26.0, 36.0, 24.0, 62.0],
})
N = len(SECTORS)
risk_frac = SECTORS["risk"].values / 100

with st.expander("📊 Bảng tham số 8 ngành"):
    st.dataframe(SECTORS.style.format({"labor": "{:.2f}", "risk": "{:.0f}", "a1": "{:.1f}",
                                         "b1": "{:.1f}", "c1": "{:.1f}", "d1": "{:.1f}"}),
                 use_container_width=True, hide_index=True)

with st.sidebar:
    st.markdown("### ⚙️ Tham số bài toán")
    total_budget = st.slider("Tổng ngân sách (tỷ VND)", 10_000, 60_000, 30_000, 1_000)
    diversify = st.toggle("Giới hạn phân bổ/ngành (đa dạng hóa)", value=True)
    cap_factor = st.slider("Trần mỗi ngành = factor × (Budget/8)", 1.0, 5.0, 3.0, 0.5, disabled=not diversify)
    apply_5pct = st.toggle("Câu 9.4.4: Displacedᵢ ≤ 5% Lᵢ (an sinh xã hội)", value=False)


def solve_netjob(total_budget, diversify, cap_factor, apply_5pct):
    x_AI = cp.Variable(N, nonneg=True)
    x_H = cp.Variable(N, nonneg=True)
    a1, b1, c1, d1 = SECTORS["a1"].values, SECTORS["b1"].values, SECTORS["c1"].values, SECTORS["d1"].values
    labor = SECTORS["labor"].values

    NewJob = cp.multiply(a1, x_AI)
    Upgrade = cp.multiply(b1, x_H)
    Displaced = cp.multiply(c1 * risk_frac, x_AI)
    RetrainCap = cp.multiply(d1, x_H)
    NetJob = NewJob + Upgrade - Displaced

    constraints = [
        cp.sum(x_AI + x_H) <= total_budget,
        NetJob >= 0,
        Displaced <= RetrainCap,
    ]
    if diversify:
        cap = cap_factor * total_budget / N
        constraints += [x_AI + x_H <= cap]
    if apply_5pct:
        constraints += [Displaced <= 0.05 * labor * 1000]

    prob = cp.Problem(cp.Maximize(cp.sum(NetJob)), constraints)
    prob.solve()
    return prob.status, x_AI.value, x_H.value, NetJob.value, NewJob.value, Upgrade.value, Displaced.value


status, x_AI_val, x_H_val, netjob_val, newjob_val, upgrade_val, displaced_val = solve_netjob(total_budget, diversify, cap_factor, apply_5pct)

st.markdown("### 1️⃣ Câu 9.4.1 — Phân bổ tối ưu & NetJob ròng theo ngành")

if status != "optimal" or x_AI_val is None:
    section_note(f"Solver trả về **{status}** — bài toán không khả thi với tham số hiện tại.", "error")
    st.stop()

df_res = SECTORS[["name"]].copy()
df_res["x_AI"] = x_AI_val
df_res["x_H"] = x_H_val
df_res["NewJob"] = newjob_val
df_res["UpgradeJob"] = upgrade_val
df_res["DisplacedJob"] = displaced_val
df_res["NetJob"] = netjob_val

total_netjob = df_res["NetJob"].sum()
c1, c2, c3 = st.columns(3)
c1.metric("Tổng NetJob ròng", f"{total_netjob:,.0f} việc")
c2.metric("Tổng x_AI", f"{df_res['x_AI'].sum():,.0f} tỷ")
c3.metric("Tổng x_H", f"{df_res['x_H'].sum():,.0f} tỷ")

fig1 = go.Figure()
fig1.add_trace(go.Bar(x=df_res["name"], y=df_res["x_AI"], name="x_AI", marker_color=QUALITATIVE_SEQ[0]))
fig1.add_trace(go.Bar(x=df_res["name"], y=df_res["x_H"], name="x_H", marker_color=QUALITATIVE_SEQ[1]))
fig1.update_layout(barmode="stack")
fig1 = style_fig(fig1, "Phân bổ ngân sách (x_AI, x_H) theo ngành", height=400)
fig1.update_xaxes(tickangle=-30)
fig1.update_yaxes(title="Tỷ VND")
st.plotly_chart(fig1, use_container_width=True)

fig2 = go.Figure(go.Bar(
    x=df_res["name"], y=df_res["NetJob"],
    marker_color=[QUALITATIVE_SEQ[2] if v >= 0 else QUALITATIVE_SEQ[6] for v in df_res["NetJob"]],
    text=[f"{v:,.0f}" for v in df_res["NetJob"]], textposition="outside",
))
fig2 = style_fig(fig2, "NetJob ròng theo ngành", height=400)
fig2.update_xaxes(tickangle=-30)
fig2.update_yaxes(title="Số việc làm ròng")
st.plotly_chart(fig2, use_container_width=True)

top_sector = df_res.loc[(df_res["x_AI"] + df_res["x_H"]).idxmax(), "name"]
section_note(
    f"Với ngân sách {total_budget:,.0f} tỷ VND, ngành nhận đầu tư đào tạo lại/AI lớn nhất: "
    f"**{top_sector}**. Tổng NetJob ròng đạt **{total_netjob:,.0f} việc làm**. "
    + ("Đã giới hạn trần mỗi ngành để tránh tập trung quá mức (LP có xu hướng dồn vào ngành có b₁ cao nhất)."
       if diversify else
       "Chưa giới hạn trần — LP có thể dồn toàn bộ ngân sách vào 1-2 ngành có hệ số b₁/a₁ cao nhất."),
    "info",
)

st.markdown("### 2️⃣ Câu 9.4.2 — Ngưỡng đầu tư đào tạo tối thiểu (x_H) — CN chế biến chế tạo")

idx2 = 1
x_AI2_max = (cap_factor * total_budget / N) if diversify else total_budget
displaced2_max = SECTORS.loc[idx2, "c1"] * risk_frac[idx2] * x_AI2_max
newjob2_max = SECTORS.loc[idx2, "a1"] * x_AI2_max
x_H2_min = max(0, (displaced2_max - newjob2_max) / SECTORS.loc[idx2, "b1"])

c1, c2, c3 = st.columns(3)
c1.metric("x_AI₂ tối đa (giả định)", f"{x_AI2_max:,.0f} tỷ")
c2.metric("Displaced₂ tại x_AI₂ max", f"{displaced2_max:,.0f} việc")
c3.metric("x_H₂ tối thiểu để NetJob₂≥0", f"{x_H2_min:,.0f} tỷ")

section_note(
    f"Nếu CN chế biến chế tạo nhận đầu tư AI tối đa ({x_AI2_max:,.0f} tỷ), số việc bị dịch chuyển "
    f"dự kiến **{displaced2_max:,.0f}** trong khi việc làm mới từ AI chỉ **{newjob2_max:,.0f}**. "
    f"Để NetJob₂ ≥ 0, cần đầu tư đào tạo lại tối thiểu **x_H₂ ≥ {x_H2_min:,.0f} tỷ VND** — "
    f"phản ánh chi phí xã hội đáng kể của tự động hóa trong ngành chế biến chế tạo (risk=42%).",
    "warning",
)

st.markdown("### 3️⃣ Câu 9.4.3 — Luồng dịch chuyển lao động — nhóm dễ bị tổn thương")

vulnerable_idx = [0, 2, 3]
vuln_names = SECTORS.loc[vulnerable_idx, "name"].tolist()

labels = vuln_names + ["Mất việc (Displaced)", "Việc làm mới (AI)", "Việc làm nâng cấp (Upgrade)"]
sources, targets, values = [], [], []
for i, idx in enumerate(vulnerable_idx):
    if displaced_val[idx] > 0.01:
        sources.append(i); targets.append(3); values.append(displaced_val[idx])
    if newjob_val[idx] > 0.01:
        sources.append(i); targets.append(4); values.append(newjob_val[idx])
    if upgrade_val[idx] > 0.01:
        sources.append(i); targets.append(5); values.append(upgrade_val[idx])

if values:
    fig3 = go.Figure(go.Sankey(
        node=dict(label=labels, color=QUALITATIVE_SEQ[:len(labels)], pad=20, thickness=20),
        link=dict(source=sources, target=targets, value=values),
    ))
    fig3 = style_fig(fig3, "Luồng dịch chuyển lao động — nhóm dễ bị tổn thương", height=420)
    st.plotly_chart(fig3, use_container_width=True)
else:
    section_note("Không có luồng dịch chuyển đáng kể (DisplacedJob/NewJob/UpgradeJob ≈ 0) với tham số hiện tại.", "info")

total_vuln_displaced = sum(displaced_val[i] for i in vulnerable_idx)
section_note(
    f"Ba ngành dễ bị tổn thương (Nông-Lâm-Thủy sản, Xây dựng, Bán buôn-bán lẻ, sử dụng "
    f"{SECTORS.loc[vulnerable_idx,'labor'].sum():.1f} triệu lao động) có tổng số việc bị dịch chuyển "
    f"≈ **{total_vuln_displaced:,.0f}** trong kết quả tối ưu hiện tại.",
    "info",
)

st.markdown("### 4️⃣ Câu 9.4.4 — Ràng buộc Displacedᵢ ≤ 5% Lᵢ (an sinh xã hội)")

status5, x_AI5, x_H5, netjob5, *_ = solve_netjob(total_budget, diversify, cap_factor, True)

if status5 == "optimal" and netjob5 is not None:
    total_netjob5 = netjob5.sum()
    c1, c2 = st.columns(2)
    c1.metric("Tổng NetJob (không ràng buộc 5%)", f"{total_netjob:,.0f}")
    c2.metric("Tổng NetJob (có ràng buộc 5%)", f"{total_netjob5:,.0f}", f"{total_netjob5-total_netjob:+,.0f}")

    if apply_5pct:
        section_note(
            f"Ràng buộc 'không ngành nào mất quá 5% lao động' đang **bật**. "
            f"Tổng NetJob = {total_netjob5:,.0f} — bài toán **vẫn khả thi**, "
            f"thể hiện đánh đổi nhỏ giữa hiệu quả tổng thể và an sinh xã hội theo từng ngành.",
            "success",
        )
    else:
        section_note(
            f"So với không ràng buộc, thêm ràng buộc Displacedᵢ≤5%Lᵢ làm tổng NetJob "
            f"{'giảm' if total_netjob5 < total_netjob else 'không đổi/tăng'} "
            f"{abs(total_netjob5-total_netjob):,.0f} việc — bài toán **vẫn khả thi**, "
            f"cho thấy ràng buộc an sinh xã hội có chi phí hiệu quả khá thấp.",
            "info",
        )
else:
    section_note(f"Với ràng buộc 5%, solver trả về **{status5}** — bài toán không khả thi với ngân sách hiện tại.", "error")
