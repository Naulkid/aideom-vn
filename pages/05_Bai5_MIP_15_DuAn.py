"""
pages/05_Bai5_MIP_15_DuAn.py
================================
Bài 5 — Quy hoạch nguyên hỗn hợp (MIP) lựa chọn 15 dự án chuyển đổi số.

max Σ Bᵢ yᵢ  s.t.  Σ Cᵢ yᵢ ≤ 80.000 ; Σ C1ᵢ yᵢ ≤ 40.000 ;
y1+y2≤1 ; y8≤y12 ; y13≤y12 ; y4+y5≥1 ; y14≥1 ; 7≤Σyᵢ≤11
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

st.set_page_config(page_title="Bài 5 — MIP 15 dự án", page_icon="🏗️", layout="wide")

page_header(
    "Bài 5 — Quy hoạch nguyên hỗn hợp (MIP) lựa chọn dự án chuyển đổi số",
    "Knapsack tổng quát hóa, PuLP/CBC — 15 dự án 2026-2030 — Cấp độ TRUNG BÌNH",
    icon="🏗️",
)

# ─────────────────────────────────────────────────────────────────
# Lý thuyết
# ─────────────────────────────────────────────────────────────────
with st.expander("📖 Lý thuyết & mô hình toán học", expanded=False):
    st.latex(r"\max \sum_{i=1}^{15} B_i y_i, \quad y_i \in \{0,1\}")
    st.latex(r"""
    \begin{aligned}
    \text{(C1) } &\sum_i C_i y_i \le 80{.}000 \quad \text{(ngân sách tổng)}\\
    \text{(C2) } &\sum_i C_{1,i} y_i \le 40{.}000 \quad \text{(ngân sách năm 1-2)}\\
    \text{(C3) } &y_1+y_2 \le 1 \quad \text{(loại trừ — chỉ 1 trung tâm dữ liệu)}\\
    \text{(C4-C5) } &y_8 \le y_{12}, \quad y_{13} \le y_{12} \quad \text{(tiên quyết đào tạo AI/bán dẫn)}\\
    \text{(C6) } &y_4+y_5 \ge 1, \quad y_{14} \ge 1\\
    \text{(C7) } &7 \le \sum_i y_i \le 11
    \end{aligned}
    """)
    st.caption("Nguồn: Mục 5.2-5.3, Đề bài cuối kì — Chương trình chuyển đổi số quốc gia 2026-2030.")

# ─────────────────────────────────────────────────────────────────
# Dữ liệu 15 dự án (Bảng 5.2 PDF)
# ─────────────────────────────────────────────────────────────────
PROJECTS = pd.DataFrame({
    "id": list(range(1, 16)),
    "name": [
        "Trung tâm dữ liệu QG Hòa Lạc", "Trung tâm dữ liệu QG phía Nam",
        "5G phủ sóng toàn quốc", "Định danh điện tử VNeID 2.0",
        "Cổng dịch vụ công QG v3", "Y tế số quốc gia",
        "Giáo dục số K-12 toàn quốc", "Trung tâm AI QG + supercomputing",
        "Sandbox tài chính số (fintech)", "Logistics thông minh + cảng biển số",
        "Nông nghiệp số ĐBSCL", "Đào tạo 50.000 kỹ sư AI/bán dẫn",
        "Khu CN bán dẫn Bắc Ninh-Bắc Giang", "An ninh mạng quốc gia (SOC)",
        "Open Data + dữ liệu mở quốc gia",
    ],
    "field": ["Hạ tầng", "Hạ tầng", "Hạ tầng", "Chính phủ số", "Chính phủ số",
              "Y tế số", "Giáo dục", "AI", "Tài chính số", "Logistics",
              "Nông nghiệp", "Nhân lực", "Bán dẫn", "An ninh", "Dữ liệu"],
    "cost": [12000, 11500, 18000, 4500, 3200, 5800, 6500, 15000, 2500, 7200, 4800, 8500, 20000, 3800, 1500],
    "benefit": [21500, 20800, 32500, 9200, 6800, 11400, 12200, 28500, 5800, 13800, 8500, 16200, 35000, 7500, 3800],
    "cost_1_2": [8500, 7500, 12000, 3500, 2500, 4000, 4500, 9000, 1800, 5000, 3500, 5500, 13000, 2800, 1200],
})
PROJECTS["cost_3_5"] = PROJECTS["cost"] - PROJECTS["cost_1_2"]
PROJECTS["prob_success"] = PROJECTS["field"].map({
    "Hạ tầng": 0.85, "Chính phủ số": 0.75, "AI": 0.65, "Bán dẫn": 0.65,
}).fillna(0.80)

# ─────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Tham số bài toán")
    budget_total = st.slider("Ngân sách tổng 5 năm (tỷ VND)", 60_000, 120_000, 80_000, 5_000)
    budget_12 = st.slider("Ngân sách năm 1-2 (tỷ VND)", 30_000, 60_000, 40_000, 2_000)
    n_min = st.slider("Số dự án tối thiểu", 5, 10, 7)
    n_max = st.slider("Số dự án tối đa", n_min, 15, 11)
    require_both_dc = st.toggle("Yêu cầu cả P1 & P2 (Quốc hội — câu 5.4.3)", value=False)
    use_risk = st.toggle("Tối đa hóa lợi ích kỳ vọng E[Z] (câu 5.4.4 — dùng pᵢ)", value=False)


def solve_mip(budget_total_, budget_12_, n_min_, n_max_, require_both_dc_, use_risk_):
    m = pulp.LpProblem("VN_Project_Selection", pulp.LpMaximize)
    y = pulp.LpVariable.dicts("y", PROJECTS["id"], cat="Binary")

    if use_risk_:
        obj = pulp.lpSum(PROJECTS.loc[i-1, "benefit"] * PROJECTS.loc[i-1, "prob_success"] * y[i] for i in PROJECTS["id"])
    else:
        obj = pulp.lpSum(PROJECTS.loc[i-1, "benefit"] * y[i] for i in PROJECTS["id"])
    m += obj

    m += pulp.lpSum(PROJECTS.loc[i-1, "cost"] * y[i] for i in PROJECTS["id"]) <= budget_total_
    m += pulp.lpSum(PROJECTS.loc[i-1, "cost_1_2"] * y[i] for i in PROJECTS["id"]) <= budget_12_
    m += y[1] + y[2] <= 1
    m += y[8] <= y[12]
    m += y[13] <= y[12]
    m += y[4] + y[5] >= 1
    m += y[14] >= 1
    m += pulp.lpSum(y[i] for i in PROJECTS["id"]) >= n_min_
    m += pulp.lpSum(y[i] for i in PROJECTS["id"]) <= n_max_
    if require_both_dc_:
        m += y[1] == 1
        m += y[2] == 1

    status = m.solve(pulp.PULP_CBC_CMD(msg=0))
    return pulp.LpStatus[status], m, y


status, m, y = solve_mip(budget_total, budget_12, n_min, n_max, require_both_dc, use_risk)

# ─────────────────────────────────────────────────────────────────
# Câu 5.4.1 — Kết quả tối ưu
# ─────────────────────────────────────────────────────────────────
st.markdown("### 1️⃣ Câu 5.4.1 — Danh mục dự án được chọn")

if status != "Optimal":
    section_note(
        f"Solver trả về **{status}** — kết hợp ràng buộc hiện tại (ngân sách, P1&P2, "
        f"số lượng dự án) khiến bài toán không khả thi. "
        f"Hãy tăng ngân sách hoặc tắt yêu cầu P1&P2.", "error",
    )
    st.stop()

selected = [i for i in PROJECTS["id"] if y[i].value() > 0.5]
df_sel = PROJECTS[PROJECTS["id"].isin(selected)].copy()
total_cost = df_sel["cost"].sum()
total_benefit = df_sel["benefit"].sum()
Z_star = pulp.value(m.objective)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Số dự án chọn", f"{len(selected)}/15")
c2.metric("Tổng chi phí", f"{total_cost:,.0f} tỷ")
c3.metric("Tổng lợi ích NPV", f"{total_benefit:,.0f} tỷ")
c4.metric("NPV biên (Z*/chi phí)", f"{Z_star/total_cost:.3f}")

st.dataframe(
    df_sel[["id", "name", "field", "cost", "benefit", "cost_1_2"]]
    .rename(columns={"id": "Mã", "name": "Tên dự án", "field": "Lĩnh vực",
                      "cost": "Chi phí (tỷ)", "benefit": "Lợi ích NPV (tỷ)", "cost_1_2": "Chi phí năm 1-2 (tỷ)"})
    .style.format({"Chi phí (tỷ)": "{:,.0f}", "Lợi ích NPV (tỷ)": "{:,.0f}", "Chi phí năm 1-2 (tỷ)": "{:,.0f}"}),
    use_container_width=True,
)

fig1 = go.Figure()
fig1.add_trace(go.Bar(
    x=PROJECTS["name"],
    y=PROJECTS["benefit"],
    marker_color=[QUALITATIVE_SEQ[0] if i in selected else "#555" for i in PROJECTS["id"]],
    text=["✓" if i in selected else "" for i in PROJECTS["id"]],
    textposition="outside",
))
fig1 = style_fig(fig1, "Lợi ích NPV 15 dự án — màu nổi bật = được chọn", height=450)
fig1.update_xaxes(tickangle=-40)
fig1.update_yaxes(title="Lợi ích NPV (tỷ VND)")
st.plotly_chart(fig1, use_container_width=True)

# ─────────────────────────────────────────────────────────────────
# Câu 5.4.2 — Nới ngân sách 100.000 tỷ
# ─────────────────────────────────────────────────────────────────
st.markdown("### 2️⃣ Câu 5.4.2 — Nới ngân sách lên 100.000 tỷ VND")

status2, m2, y2 = solve_mip(100_000, budget_12, n_min, n_max, require_both_dc, use_risk)
if status2 == "Optimal":
    selected2 = [i for i in PROJECTS["id"] if y2[i].value() > 0.5]
    Z2 = pulp.value(m2.objective)
    new_projects = set(selected2) - set(selected)
    removed_projects = set(selected) - set(selected2)

    c1, c2 = st.columns(2)
    c1.metric("Z* (ngân sách hiện tại)", f"{Z_star:,.0f}")
    c2.metric("Z* (100.000 tỷ)", f"{Z2:,.0f}", f"+{Z2-Z_star:,.0f}")

    names_new = ", ".join(PROJECTS.loc[PROJECTS["id"].isin(new_projects), "name"]) or "không có"
    names_rm = ", ".join(PROJECTS.loc[PROJECTS["id"].isin(removed_projects), "name"]) or "không có"
    section_note(
        f"Khi ngân sách tăng lên 100.000 tỷ: Z* tăng từ {Z_star:,.0f} lên {Z2:,.0f} "
        f"(+{Z2-Z_star:,.0f} tỷ). Dự án thêm vào: **{names_new}**. Dự án bị loại: **{names_rm}**.",
        "info",
    )
else:
    section_note(f"Solver trả về **{status2}** với ngân sách 100.000 tỷ.", "warning")

# ─────────────────────────────────────────────────────────────────
# Câu 5.4.3 — Bắt buộc P1 & P2
# ─────────────────────────────────────────────────────────────────
st.markdown("### 3️⃣ Câu 5.4.3 — Bắt buộc chọn cả P1 & P2 (redundancy)")

status3, m3, y3 = solve_mip(budget_total, budget_12, n_min, n_max, True, use_risk)
if status3 == "Optimal":
    selected3 = [i for i in PROJECTS["id"] if y3[i].value() > 0.5]
    Z3 = pulp.value(m3.objective)
    c1, c2 = st.columns(2)
    c1.metric("Z* (bình thường)", f"{Z_star:,.0f}")
    c2.metric("Z* (bắt buộc P1&P2)", f"{Z3:,.0f}", f"{Z3-Z_star:,.0f}")
    section_note(
        f"Khi Quốc hội yêu cầu cả P1 và P2 (redundancy), bài toán **vẫn khả thi**: "
        f"Z* thay đổi từ {Z_star:,.0f} thành {Z3:,.0f} ({(Z3-Z_star)/Z_star*100:+.2f}%) — "
        f"đây là chi phí của tính dự phòng (redundancy) hạ tầng dữ liệu quốc gia.",
        "info",
    )
else:
    p1_p2_cost = PROJECTS.loc[PROJECTS["id"].isin([1, 2]), "cost"].sum()
    p1_p2_cost12 = PROJECTS.loc[PROJECTS["id"].isin([1, 2]), "cost_1_2"].sum()
    section_note(
        f"Solver trả về **{status3}** — với ngân sách hiện tại, việc bắt buộc cả P1 và P2 "
        f"**không khả thi**: P1+P2 đã chiếm {p1_p2_cost:,.0f} tỷ tổng "
        f"({p1_p2_cost12:,.0f} tỷ năm 1-2), không còn đủ ngân sách năm 1-2 cho các ràng buộc "
        f"bắt buộc khác (P14 an ninh mạng, P4/P5 chính phủ số, n_min={n_min}). "
        f"Cần tăng ngân sách năm 1-2 hoặc tổng để khả thi.",
        "error",
    )

# ─────────────────────────────────────────────────────────────────
# Câu 5.4.4 — Lợi ích kỳ vọng có rủi ro
# ─────────────────────────────────────────────────────────────────
st.markdown("### 4️⃣ Câu 5.4.4 — Lợi ích kỳ vọng E[Z] = Σ pᵢ Bᵢ yᵢ")

st.dataframe(
    PROJECTS[["id", "name", "field", "prob_success"]]
    .rename(columns={"id": "Mã", "name": "Tên dự án", "field": "Lĩnh vực", "prob_success": "pᵢ"})
    .style.format({"pᵢ": "{:.2f}"}),
    use_container_width=True,
)

status4, m4, y4 = solve_mip(budget_total, budget_12, n_min, n_max, require_both_dc, True)
if status4 == "Optimal":
    selected4 = [i for i in PROJECTS["id"] if y4[i].value() > 0.5]
    E_Z4 = pulp.value(m4.objective)
    diff_set = set(selected4) ^ set(selected)
    if use_risk:
        section_note(
            f"Mục tiêu rủi ro đang **bật**: E[Z*] = {E_Z4:,.0f} (lợi ích kỳ vọng có điều chỉnh pᵢ).",
            "info",
        )
    else:
        names_diff = ", ".join(PROJECTS.loc[PROJECTS["id"].isin(diff_set), "name"]) or "không có"
        section_note(
            f"Nếu tối ưu theo E[Z] = Σ pᵢ Bᵢ yᵢ (có điều chỉnh xác suất hoàn thành), "
            f"E[Z*] = {E_Z4:,.0f}. Danh mục dự án thay đổi ở: **{names_diff}** — "
            f"các dự án AI/bán dẫn có pᵢ thấp (0,65) bị hạ ưu tiên tương đối so với hạ tầng (0,85).",
            "info",
        )

section_note(
    "P15 (Open Data) có tỷ suất lợi ích/chi phí ≈ 2,53 (cao nhất trong 15 dự án) nhưng quy mô nhỏ "
    "nên thường được chọn để 'lấp đầy' ràng buộc số lượng dự án tối thiểu (C7) mà không tốn nhiều "
    "ngân sách — phù hợp định hướng minh bạch dữ liệu mở của Chính phủ.",
    "info",
)
