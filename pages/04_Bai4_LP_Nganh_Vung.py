"""
pages/04_Bai4_LP_Nganh_Vung.py
==================================
Bài 4 — Quy hoạch tuyến tính phân bổ ngân sách số theo ngành - vùng (LP 24 biến).

max Z = Σ_r Σ_j β_{j,r} x_{j,r}
s.t. ngân sách tổng, sàn/trần vùng, sàn nhân lực số, công bằng vùng (D_r + γ·x_D,r ≥ λ·max).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pulp
import streamlit as st

from src.data_loader import load_regions
from src.utils import page_header, section_note, style_fig, QUALITATIVE_SEQ

st.set_page_config(page_title="Bài 4 — LP Ngành-Vùng", page_icon="🗺️", layout="wide")

page_header(
    "Bài 4 — Quy hoạch tuyến tính phân bổ ngân sách số theo ngành - vùng",
    "LP 24 biến, PuLP/CBC — ràng buộc công bằng vùng (Mục 7.3) — Cấp độ TRUNG BÌNH",
    icon="🗺️",
)

# ─────────────────────────────────────────────────────────────────
# Lý thuyết
# ─────────────────────────────────────────────────────────────────
with st.expander("📖 Lý thuyết & mô hình toán học", expanded=False):
    st.latex(r"\max Z = \sum_{r=1}^{6}\sum_{j \in \{I,D,AI,H\}} \beta_{j,r}\, x_{j,r}")
    st.latex(r"""
    \begin{aligned}
    \text{(C1) } &\sum_{r,j} x_{j,r} \le 50{.}000 \\
    \text{(C2-C3) } &5{.}000 \le \sum_j x_{j,r} \le 12{.}000 \quad \forall r \\
    \text{(C4) } &\sum_r x_{H,r} \ge 12{.}000 \\
    \text{(C5) } &D_r + \gamma x_{D,r} \ge \lambda \cdot \max_r(D_r + \gamma x_{D,r}), \quad \gamma=0{,}002 \\
    \text{(C6) } &x_{j,r} \ge 0
    \end{aligned}
    """)
    st.markdown(
        "$\\beta_{j,r}$: hệ số tác động biên (nghìn VND GDP / 1 triệu VND đầu tư) cho hạng mục "
        "$j \\in \\{I, D, AI, H\\}$ tại vùng $r$. $D_r$: chỉ số số hóa ban đầu (từ "
        "`vietnam_regions_2024.csv`). Ràng buộc (C5) đảm bảo **công bằng vùng miền** — "
        "vùng kém phát triển số không bị bỏ lại quá xa vùng dẫn đầu."
    )
    st.caption("Nguồn: Mục 4.2-4.3, Đề bài cuối kì — Quyết định 411/QĐ-TTg.")

REGIONS = ["NMM", "RRD", "NCC", "CH", "SE", "MD"]
REGION_VI = {
    "NMM": "TD&MN phía Bắc", "RRD": "ĐB sông Hồng", "NCC": "BTB & DH Trung Bộ",
    "CH": "Tây Nguyên", "SE": "Đông Nam Bộ", "MD": "ĐB sông Cửu Long",
}
ITEMS = ["I", "D", "AI", "H"]
ITEM_VI = {"I": "Hạ tầng số", "D": "CĐS DN", "AI": "Năng lực AI", "H": "Nhân lực số"}

BETA = {
    ("NMM", "I"): 1.15, ("NMM", "D"): 0.85, ("NMM", "AI"): 0.55, ("NMM", "H"): 1.30,
    ("RRD", "I"): 0.95, ("RRD", "D"): 1.25, ("RRD", "AI"): 1.40, ("RRD", "H"): 1.05,
    ("NCC", "I"): 1.05, ("NCC", "D"): 0.95, ("NCC", "AI"): 0.85, ("NCC", "H"): 1.15,
    ("CH", "I"): 1.20, ("CH", "D"): 0.75, ("CH", "AI"): 0.45, ("CH", "H"): 1.35,
    ("SE", "I"): 0.90, ("SE", "D"): 1.30, ("SE", "AI"): 1.55, ("SE", "H"): 1.00,
    ("MD", "I"): 1.10, ("MD", "D"): 0.85, ("MD", "AI"): 0.65, ("MD", "H"): 1.25,
}

# ─────────────────────────────────────────────────────────────────
# Dữ liệu D_r — lấy từ CSV (digital_index_0_100)
# ─────────────────────────────────────────────────────────────────
regions_df = load_regions().copy()
# CSV thứ tự region_id 1..6 tương ứng đúng thứ tự REGIONS theo đề bài
D0 = dict(zip(REGIONS, regions_df["digital_index_0_100"].values.astype(float)))

# ─────────────────────────────────────────────────────────────────
# Sidebar — tham số
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Tham số bài toán")
    total_budget = st.slider("Ngân sách tổng (tỷ VND)", 30_000, 70_000, 50_000, 1_000)
    floor = st.slider("Sàn ngân sách / vùng", 2_000, 8_000, 5_000, 500)
    cap = st.slider("Trần ngân sách / vùng", 9_000, 18_000, 12_000, 500)
    h_min = st.slider("Sàn nhân lực số tổng ΣH", 6_000, 20_000, 12_000, 500)
    with_equity = st.toggle("Áp dụng ràng buộc công bằng vùng (C5)", value=True)
    lam = st.slider("λ — ngưỡng công bằng (Dᵣ+γxᴰ ≥ λ·max)", 0.40, 0.70, 0.60, 0.05)
    gamma = st.number_input("γ — hệ số tác động x_D lên D", 0.0005, 0.005, 0.002, 0.0005, format="%.4f")

st.caption(
    "Chỉ số số hóa ban đầu Dᵣ (CSV `vietnam_regions_2024.csv`): "
    + ", ".join(f"{REGION_VI[r]}={D0[r]:.0f}" for r in REGIONS)
)


# ─────────────────────────────────────────────────────────────────
# Hàm giải LP
# ─────────────────────────────────────────────────────────────────
def solve_lp(total_budget, floor, cap, h_min, equity, lam, gamma):
    m = pulp.LpProblem("VN_Digital_Budget", pulp.LpMaximize)
    x = pulp.LpVariable.dicts("x", (REGIONS, ITEMS), lowBound=0)
    m += pulp.lpSum(BETA[(r, j)] * x[r][j] for r in REGIONS for j in ITEMS)
    m += pulp.lpSum(x[r][j] for r in REGIONS for j in ITEMS) <= total_budget
    for r in REGIONS:
        m += pulp.lpSum(x[r][j] for j in ITEMS) >= floor
        m += pulp.lpSum(x[r][j] for j in ITEMS) <= cap
    m += pulp.lpSum(x[r]["H"] for r in REGIONS) >= h_min
    if equity:
        M = pulp.LpVariable("Dmax", lowBound=0)
        for r in REGIONS:
            m += D0[r] + gamma * x[r]["D"] <= M
        for r in REGIONS:
            m += D0[r] + gamma * x[r]["D"] >= lam * M
    status = m.solve(pulp.PULP_CBC_CMD(msg=0))
    return pulp.LpStatus[status], m, x


status, m, x = solve_lp(total_budget, floor, cap, h_min, with_equity, lam, gamma)

# ─────────────────────────────────────────────────────────────────
# Câu 4.4.1 — Kết quả PuLP
# ─────────────────────────────────────────────────────────────────
st.markdown("### 1️⃣ Câu 4.4.1 — Phân bổ tối ưu (PuLP / CBC)")

if status != "Optimal":
    section_note(
        f"Solver trả về trạng thái **{status}** — bài toán không khả thi với tham số hiện tại "
        f"(thường do λ quá cao kết hợp trần ngân sách/vùng quá thấp). "
        f"Hãy giảm λ hoặc tăng trần ngân sách mỗi vùng.", "error",
    )
    st.stop()

Z_star = pulp.value(m.objective)
matrix = np.array([[x[r][j].value() for j in ITEMS] for r in REGIONS])
df_alloc = pd.DataFrame(matrix, index=[REGION_VI[r] for r in REGIONS], columns=[ITEM_VI[j] for j in ITEMS])

c1, c2 = st.columns(2)
c1.metric("Z* — GDP gain tối ưu", f"{Z_star:,.0f} tỷ VND")
c2.metric("Tổng ngân sách sử dụng", f"{matrix.sum():,.0f} / {total_budget:,.0f} tỷ VND")

st.dataframe(
    df_alloc.style.format("{:,.0f}").background_gradient(cmap="YlOrRd", axis=None),
    use_container_width=True,
    column_config={col: st.column_config.NumberColumn(col, format="%,.0f") for col in df_alloc.columns},
)

# ─────────────────────────────────────────────────────────────────
# Câu 4.4.2 — đối chiếu CVXPY
# ─────────────────────────────────────────────────────────────────
st.markdown("### 2️⃣ Câu 4.4.2 — Đối chiếu với CVXPY")
try:
    import cvxpy as cp

    Xc = cp.Variable((6, 4), nonneg=True)
    beta_mat = np.array([[BETA[(r, j)] for j in ITEMS] for r in REGIONS])
    constraints = [cp.sum(Xc) <= total_budget]
    for i in range(6):
        constraints += [cp.sum(Xc[i, :]) >= floor, cp.sum(Xc[i, :]) <= cap]
    constraints += [cp.sum(Xc[:, 3]) >= h_min]
    if with_equity:
        D_vals = np.array([D0[r] for r in REGIONS])
        Dmax = cp.Variable(nonneg=True)
        constraints += [D_vals + gamma * Xc[:, 1] <= Dmax]
        constraints += [D_vals + gamma * Xc[:, 1] >= lam * Dmax]
    prob = cp.Problem(cp.Maximize(cp.sum(cp.multiply(beta_mat, Xc))), constraints)
    prob.solve()
    Z_cvxpy = prob.value
    section_note(
        f"PuLP: Z* = **{Z_star:,.1f}** | CVXPY: Z* = **{Z_cvxpy:,.1f}** "
        f"(chênh lệch {abs(Z_star - Z_cvxpy):.2f} tỷ — hai phương pháp cho kết quả "
        f"{'gần như giống nhau' if abs(Z_star - Z_cvxpy) < 1 else 'khác nhau đáng kể, có thể do dung sai solver'}).",
        "success" if abs(Z_star - Z_cvxpy) < 1 else "warning",
    )
except Exception as e:
    section_note(f"CVXPY không chạy được trong môi trường này ({e}). Kết quả PuLP vẫn dùng cho phân tích.", "warning")

# ─────────────────────────────────────────────────────────────────
# Câu 4.4.3 — Heatmap
# ─────────────────────────────────────────────────────────────────
st.markdown("### 3️⃣ Câu 4.4.3 — Heatmap phân bổ tối ưu")

fig1 = go.Figure(go.Heatmap(
    z=matrix, x=[ITEM_VI[j] for j in ITEMS], y=[REGION_VI[r] for r in REGIONS],
    colorscale="YlOrRd",
    text=np.round(matrix, 0).astype(int),
    texttemplate="%{text:,}",
    colorbar=dict(title="tỷ VND"),
))
fig1 = style_fig(fig1, "Phân bổ ngân sách số theo vùng - hạng mục (tỷ VND)", height=450)
st.plotly_chart(fig1, use_container_width=True)

row_sums = matrix.sum(axis=1)
top_region = REGION_VI[REGIONS[np.argmax(row_sums)]]
top_item_per_region = {REGION_VI[REGIONS[i]]: ITEM_VI[ITEMS[np.argmax(matrix[i])]] for i in range(6)}

section_note(
    f"Vùng nhận ngân sách nhiều nhất: **{top_region}** ({row_sums.max():,.0f} tỷ VND). "
    f"Hạng mục ưu tiên theo từng vùng: " +
    "; ".join(f"{r}→{it}" for r, it in top_item_per_region.items()) + ".",
    "info",
)

# ─────────────────────────────────────────────────────────────────
# Câu 4.4.4 — Chi phí công bằng vùng miền
# ─────────────────────────────────────────────────────────────────
st.markdown("### 4️⃣ Câu 4.4.4 — Chi phí kinh tế của ràng buộc công bằng vùng (C5)")

status_no_eq, m_no_eq, x_no_eq = solve_lp(total_budget, floor, cap, h_min, False, lam, gamma)
if status_no_eq == "Optimal":
    Z_no_eq = pulp.value(m_no_eq.objective)
    matrix_no_eq = np.array([[x_no_eq[r][j].value() for j in ITEMS] for r in REGIONS])

    c1, c2, c3 = st.columns(3)
    c1.metric("Z* (có C5)", f"{Z_star:,.0f}")
    c2.metric("Z* (không C5)", f"{Z_no_eq:,.0f}")
    c3.metric("Chi phí công bằng", f"{Z_no_eq - Z_star:,.0f} tỷ", f"-{(Z_no_eq-Z_star)/Z_no_eq*100:.2f}%")

    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=[REGION_VI[r] for r in REGIONS], y=matrix.sum(axis=1),
                           name="Có ràng buộc công bằng", marker_color=QUALITATIVE_SEQ[0]))
    fig2.add_trace(go.Bar(x=[REGION_VI[r] for r in REGIONS], y=matrix_no_eq.sum(axis=1),
                           name="Không ràng buộc công bằng", marker_color=QUALITATIVE_SEQ[1]))
    fig2.update_layout(barmode="group")
    fig2 = style_fig(fig2, "Tổng ngân sách theo vùng — có/không ràng buộc công bằng", height=420)
    fig2.update_yaxes(title="Tỷ VND")
    st.plotly_chart(fig2, use_container_width=True)

    if not with_equity:
        section_note(
            "Đang tắt ràng buộc công bằng — vốn có xu hướng dồn về vùng có β cao nhất "
            "(Đông Nam Bộ, ĐB sông Hồng). Bật C5 ở sidebar để thấy chi phí công bằng.", "warning"
        )
    else:
        section_note(
            f"Ràng buộc công bằng vùng (C5) làm Z* giảm **{Z_no_eq - Z_star:,.0f} tỷ VND** "
            f"(~{(Z_no_eq-Z_star)/Z_no_eq*100:.2f}%) — đây là **chi phí kinh tế của công bằng vùng miền**. "
            f"Mức giảm nhỏ cho thấy đánh đổi này **hợp lý** để tránh khoảng cách số quá lớn "
            f"giữa Tây Nguyên/TD-MN phía Bắc với ĐNB/ĐB sông Hồng.",
            "info",
        )
else:
    section_note("Không thể giải bài toán không ràng buộc công bằng để so sánh.", "warning")
