"""
pages/02_Bai2_LP_NganSach.py
================================
Bài 2 — Phân bổ ngân sách đơn giản theo 4 hạng mục đầu tư số (LP).

max Z = 0.85x1 + 1.20x2 + 0.95x3 + 1.35x4
s.t. x1+x2+x3+x4 ≤ B ; x1≥25, x2≥15, x3≥x3_min, x4≥10
     x2+x4 ≥ 0.35(x1+x2+x3+x4)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import linprog

from src.utils import page_header, section_note, style_fig, QUALITATIVE_SEQ

st.set_page_config(page_title="Bài 2 — LP Ngân sách số", page_icon="💰", layout="wide")

page_header(
    "Bài 2 — Phân bổ ngân sách đơn giản theo 4 hạng mục đầu tư số",
    "Quy hoạch tuyến tính (LP) — scipy.optimize.linprog, shadow price — Cấp độ DỄ",
    icon="💰",
)

# ─────────────────────────────────────────────────────────────────
# Lý thuyết
# ─────────────────────────────────────────────────────────────────
with st.expander("📖 Lý thuyết & mô hình toán học", expanded=False):
    st.markdown("Biến quyết định (nghìn tỷ VND): $x_1$ hạ tầng số, $x_2$ AI & dữ liệu, "
                 "$x_3$ nhân lực số, $x_4$ R&D công nghệ.")
    st.latex(r"\max Z = 0{,}85x_1 + 1{,}20x_2 + 0{,}95x_3 + 1{,}35x_4")
    st.latex(r"""
    \begin{aligned}
    x_1+x_2+x_3+x_4 &\le B \quad \text{(ngân sách tổng)}\\
    x_1 &\ge 25, \quad x_2 \ge 15, \quad x_3 \ge x_3^{min}, \quad x_4 \ge 10\\
    x_2+x_4 &\ge 0{,}35(x_1+x_2+x_3+x_4) \quad \text{(tỷ trọng công nghệ chiến lược)}\\
    x_1,x_2,x_3,x_4 &\ge 0
    \end{aligned}
    """)
    st.markdown(
        "Hệ số mục tiêu 0,85/1,20/0,95/1,35 phản ánh số đồng GDP tăng thêm cho mỗi đồng đầu tư "
        "(theo nghiên cứu World Bank Vietnam Digital Economy 2024 và OECD AI Policy 2024). "
        "**Shadow price** (giá đối ngẫu) của ràng buộc ngân sách cho biết GDP kỳ vọng tăng thêm "
        "khi ngân sách tổng tăng thêm 1 đơn vị."
    )
    st.caption("Nguồn: Mục 2.2-2.3, Đề bài cuối kì — Quyết định 749/QĐ-TTg, 411/QĐ-TTg.")

LABELS = ["x₁ Hạ tầng số", "x₂ AI & Dữ liệu", "x₃ Nhân lực số", "x₄ R&D công nghệ"]
COEF_LABELS = ["c₁=0.85", "c₂=1.20", "c₃=0.95", "c₄=1.35"]
C_BASE = np.array([0.85, 1.20, 0.95, 1.35])
MIN_BASE = np.array([25, 15, 20, 10])

# ─────────────────────────────────────────────────────────────────
# Sidebar — tham số
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Tham số bài toán")
    budget = st.slider("Ngân sách tổng B (nghìn tỷ VND)", 80, 160, 100, 5)
    st.caption("Ràng buộc tối thiểu mỗi hạng mục")
    x1_min = st.number_input("x₁ ≥ Hạ tầng số tối thiểu", 0, 80, int(MIN_BASE[0]), 5)
    x2_min = st.number_input("x₂ ≥ AI & dữ liệu tối thiểu", 0, 80, int(MIN_BASE[1]), 5)
    x3_min = st.number_input("x₃ ≥ Nhân lực số tối thiểu", 0, 80, int(MIN_BASE[2]), 5)
    x4_min = st.number_input("x₄ ≥ R&D tối thiểu", 0, 80, int(MIN_BASE[3]), 5)
    strat_share = st.slider("Tỷ trọng công nghệ chiến lược (x₂+x₄ ≥ ·B)", 0.0, 0.6, 0.35, 0.01)

    st.divider()
    st.markdown("### 🎯 Hệ số tác động biên")
    c1 = st.slider("c₁ — Hạ tầng số", 0.5, 2.0, float(C_BASE[0]), 0.05)
    c2 = st.slider("c₂ — AI & Dữ liệu", 0.5, 2.0, float(C_BASE[1]), 0.05)
    c3 = st.slider("c₃ — Nhân lực số", 0.5, 2.0, float(C_BASE[2]), 0.05)
    c4 = st.slider("c₄ — R&D công nghệ", 0.5, 2.0, float(C_BASE[3]), 0.05)

c = np.array([c1, c2, c3, c4])
mins = np.array([x1_min, x2_min, x3_min, x4_min])


def solve_lp(B, mins_, c_, strat_share_):
    """Giải LP với scipy.optimize.linprog (HiGHS), trả về x*, Z*, marginals (shadow price)."""
    A_ub = [
        [1, 1, 1, 1],
        [-1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, -1, 0],
        [0, 0, 0, -1],
        [strat_share_, strat_share_ - 1, strat_share_, strat_share_ - 1],
    ]
    b_ub = [B, -mins_[0], -mins_[1], -mins_[2], -mins_[3], 0]
    res = linprog(-c_, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)] * 4, method="highs")
    return res


res = solve_lp(budget, mins, c, strat_share)

# ─────────────────────────────────────────────────────────────────
# Câu 2.4.1 — Kết quả tối ưu
# ─────────────────────────────────────────────────────────────────
st.markdown("### 1️⃣ Câu 2.4.1 — Giải LP bằng scipy.optimize.linprog")

if not res.success:
    section_note(f"Bài toán **không khả thi** với tham số hiện tại "
                  f"(B={budget}, x₃≥{x3_min}, ràng buộc chiến lược ≥{strat_share:.0%}). "
                  f"Hãy giảm các ràng buộc tối thiểu hoặc tăng ngân sách.", "error")
    st.stop()

x_opt = res.x
Z_opt = -res.fun

c1m, c2m, c3m, c4m = st.columns(4)
for col, label, val in zip([c1m, c2m, c3m, c4m], LABELS, x_opt):
    col.metric(label, f"{val:,.2f} ngh.tỷ")

st.metric("Z* — GDP tăng kỳ vọng", f"{Z_opt:,.2f} nghìn tỷ VND")

fig1 = go.Figure(go.Bar(
    x=LABELS, y=x_opt, marker_color=QUALITATIVE_SEQ[:4],
    text=[f"{v:.2f}" for v in x_opt], textposition="outside",
))
fig1.add_hline(y=0, line_color="gray")
fig1 = style_fig(fig1, f"Phân bổ tối ưu (B = {budget} nghìn tỷ VND) — Z* = {Z_opt:.2f}", height=400)
fig1.update_yaxes(title="Phân bổ (nghìn tỷ VND)")
st.plotly_chart(fig1, use_container_width=True)

# ─────────────────────────────────────────────────────────────────
# Câu 2.4.2 — Shadow price (dùng phương pháp nhiễu nhỏ để xấp xỉ marginals)
# ─────────────────────────────────────────────────────────────────
st.markdown("### 2️⃣ Câu 2.4.2 — Giá đối ngẫu (Shadow Price)")

eps = 0.5
res_plus = solve_lp(budget + eps, mins, c, strat_share)
shadow_budget = (-res_plus.fun - Z_opt) / eps if res_plus.success else np.nan

c1m, c2m = st.columns(2)
c1m.metric("Shadow price — Ngân sách tổng", f"{shadow_budget:.4f}",
           "GDP tăng / 1 đơn vị ngân sách thêm")
c2m.metric("Tổng ngân sách sử dụng", f"{x_opt.sum():,.2f} / {budget} ngh.tỷ")

section_note(
    f"Khi ngân sách tổng tăng thêm 1 nghìn tỷ VND, GDP kỳ vọng tăng thêm khoảng "
    f"**{shadow_budget:.4f} nghìn tỷ VND** (shadow price ràng buộc C1). "
    f"Đây có thể coi là **cận trên hợp lý của chi phí cơ hội vốn công** — "
    f"chỉ nên huy động vốn với chi phí thấp hơn giá trị này.",
    "info",
)

# ─────────────────────────────────────────────────────────────────
# Câu 2.4.3 — Phân tích độ nhạy Z*(B)
# ─────────────────────────────────────────────────────────────────
st.markdown("### 3️⃣ Câu 2.4.3 — Phân tích độ nhạy Z*(B)")

B_range = np.arange(max(60, mins.sum()), 161, 5)
Z_range = []
for B_ in B_range:
    r = solve_lp(B_, mins, c, strat_share)
    Z_range.append(-r.fun if r.success else np.nan)

fig2 = go.Figure(go.Scatter(x=B_range, y=Z_range, mode="lines+markers",
                             line=dict(color=QUALITATIVE_SEQ[0], width=3)))
fig2.add_vline(x=budget, line_dash="dash", line_color=QUALITATIVE_SEQ[1],
               annotation_text=f"B hiện tại = {budget}")
fig2 = style_fig(fig2, "Đường cong Z*(B) — Giá trị tối ưu theo ngân sách tổng", height=400)
fig2.update_xaxes(title="Ngân sách tổng B (nghìn tỷ VND)")
fig2.update_yaxes(title="Z* (GDP tăng kỳ vọng, nghìn tỷ VND)")
st.plotly_chart(fig2, use_container_width=True)

section_note(
    "Đường cong Z*(B) gần như tuyến tính, độ dốc xấp xỉ shadow price — phản ánh "
    "tính chất của LP: khi chưa đổi cấu trúc ràng buộc hoạt động (active constraints), "
    "lợi ích biên của ngân sách bổ sung là không đổi.",
    "info",
)

# ─────────────────────────────────────────────────────────────────
# Câu 2.4.4 — Ưu tiên nhân lực số x3 ≥ 30
# ─────────────────────────────────────────────────────────────────
st.markdown("### 4️⃣ Câu 2.4.4 — Ưu tiên nhân lực số (x₃ ≥ 30)")

mins_priority = mins.copy()
mins_priority[2] = max(mins[2], 30)
res_priority = solve_lp(budget, mins_priority, c, strat_share)

col_a, col_b = st.columns(2)
with col_a:
    st.markdown(f"**Kịch bản gốc** (x₃ ≥ {mins[2]})")
    st.write(f"Z* = {Z_opt:,.2f}")
    st.write({label: f"{v:.2f}" for label, v in zip(LABELS, x_opt)})

with col_b:
    st.markdown("**Kịch bản x₃ ≥ 30**")
    if res_priority.success:
        Z_priority = -res_priority.fun
        st.write(f"Z* = {Z_priority:,.2f}  (Δ = {Z_priority - Z_opt:+.2f})")
        st.write({label: f"{v:.2f}" for label, v in zip(LABELS, res_priority.x)})
    else:
        st.error("Bài toán không khả thi với x₃ ≥ 30 (vượt ngân sách / vi phạm ràng buộc khác).")

if res_priority.success:
    Z_priority = -res_priority.fun
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(x=LABELS, y=x_opt, name="Gốc", marker_color=QUALITATIVE_SEQ[0]))
    fig3.add_trace(go.Bar(x=LABELS, y=res_priority.x, name="x₃≥30", marker_color=QUALITATIVE_SEQ[1]))
    fig3.update_layout(barmode="group")
    fig3 = style_fig(fig3, f"So sánh phân bổ: gốc vs ưu tiên nhân lực số (ΔZ* = {Z_priority - Z_opt:+.2f})", height=400)
    st.plotly_chart(fig3, use_container_width=True)

    if Z_priority < Z_opt:
        section_note(
            f"Ràng buộc x₃ ≥ 30 làm Z* giảm từ {Z_opt:.2f} xuống {Z_priority:.2f} "
            f"(giảm {Z_opt - Z_priority:.2f} nghìn tỷ, tức {(Z_opt-Z_priority)/Z_opt*100:.1f}%). "
            f"Đây là **chi phí chính sách** của việc ưu tiên đào tạo kỹ sư AI trong ngắn hạn, "
            f"đổi lại là năng lực hấp thụ công nghệ bền vững hơn trong dài hạn.",
            "warning",
        )
    else:
        section_note("Ràng buộc x₃ ≥ 30 không làm giảm Z* — phân bổ tối ưu gốc đã thỏa mãn ràng buộc này.", "success")
