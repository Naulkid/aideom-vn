"""
pages/07_Bai7_NSGA2_Pareto.py
=================================
Bài 7 — Tối ưu đa mục tiêu Pareto với NSGA-II (pymoo).

f1: max GDP gain (tăng trưởng)
f2: min Gini xấp xỉ (bao trùm / công bằng vùng)
f3: min phát thải CO2 (môi trường)
f4: min rủi ro an ninh dữ liệu ròng
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.utils import page_header, section_note, style_fig

st.set_page_config(page_title="Bài 7 — NSGA-II Pareto", page_icon="🌐", layout="wide")

page_header(
    "Bài 7 — Tối ưu đa mục tiêu Pareto với NSGA-II",
    "4 mục tiêu xung đột — pymoo, TOPSIS lựa chọn thỏa hiệp — Cấp độ KHÁ KHÓ",
    icon="🌐",
)

# ─────────────────────────────────────────────────────────────────
# Lý thuyết
# ─────────────────────────────────────────────────────────────────
with st.expander("📖 Lý thuyết & mô hình toán học", expanded=False):
    st.latex(r"\max f_1(x) = \sum_{r}\sum_{j} \beta_{j,r}\, x_{j,r} \quad \text{(GDP gain)}")
    st.latex(r"\min f_2(x) = \text{MAD}(\text{ngân sách vùng}) \quad \text{(bất bình đẳng vùng — xấp xỉ Gini)}")
    st.latex(r"\min f_3(x) = \sum_r e_r (x_{I,r}+x_{AI,r}) \quad \text{(phát thải CO}_2\text{)}")
    st.latex(r"\min f_4(x) = \sum_r \rho_r x_{AI,r} - \sum_r \sigma_r x_{H,r} \quad \text{(rủi ro an ninh dữ liệu ròng)}")
    st.markdown(
        "Ràng buộc C1-C5 giống Bài 4. Nghiệm không phải đơn nhất — mà là **tập Pareto**: "
        "không thể cải thiện một mục tiêu nếu không làm xấu mục tiêu khác. "
        "Lựa chọn nghiệm thỏa hiệp dùng **TOPSIS** trên tập Pareto."
    )
    st.caption("Nguồn: Mục 7.2-7.3, Đề bài cuối kì — COP26 net-zero 2050, Quyết định 127/QĐ-TTg.")

REGIONS = ["NMM", "RRD", "NCC", "CH", "SE", "MD"]
REGION_VI = {
    "NMM": "TD&MN phía Bắc", "RRD": "ĐB sông Hồng", "NCC": "BTB & DH Trung Bộ",
    "CH": "Tây Nguyên", "SE": "Đông Nam Bộ", "MD": "ĐB sông Cửu Long",
}
ITEMS = ["I", "D", "AI", "H"]
BETA = {
    ("NMM", "I"): 1.15, ("NMM", "D"): 0.85, ("NMM", "AI"): 0.55, ("NMM", "H"): 1.30,
    ("RRD", "I"): 0.95, ("RRD", "D"): 1.25, ("RRD", "AI"): 1.40, ("RRD", "H"): 1.05,
    ("NCC", "I"): 1.05, ("NCC", "D"): 0.95, ("NCC", "AI"): 0.85, ("NCC", "H"): 1.15,
    ("CH", "I"): 1.20, ("CH", "D"): 0.75, ("CH", "AI"): 0.45, ("CH", "H"): 1.35,
    ("SE", "I"): 0.90, ("SE", "D"): 1.30, ("SE", "AI"): 1.55, ("SE", "H"): 1.00,
    ("MD", "I"): 1.10, ("MD", "D"): 0.85, ("MD", "AI"): 0.65, ("MD", "H"): 1.25,
}
BETA_MAT = np.array([[BETA[(r, j)] for j in ITEMS] for r in REGIONS])
E_R = np.array([0.42, 0.55, 0.48, 0.32, 0.62, 0.38])
RHO_R = np.array([0.18, 0.45, 0.28, 0.12, 0.52, 0.22])
SIGMA_R = np.array([0.32, 0.28, 0.30, 0.35, 0.25, 0.30])

st.dataframe(
    pd.DataFrame({"Vùng": [REGION_VI[r] for r in REGIONS], "eᵣ (CO₂/tỷ)": E_R,
                   "ρᵣ (rủi ro/AI)": RHO_R, "σᵣ (giảm rủi ro/H)": SIGMA_R}),
    use_container_width=True, hide_index=True,
)

# ─────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Tham số NSGA-II")
    pop_size = st.select_slider("Kích thước quần thể (pop_size)", [20, 40, 60, 100], 40)
    n_gen = st.select_slider("Số thế hệ (n_gen)", [30, 60, 100, 200], 60)
    seed = st.number_input("Seed", 0, 9999, 42)

    st.divider()
    st.markdown("### 🎯 Trọng số TOPSIS (nghiệm thỏa hiệp)")
    w1 = st.slider("Tăng trưởng (f1)", 0.0, 1.0, 0.40, 0.05)
    w2 = st.slider("Bao trùm (f2)", 0.0, 1.0, 0.25, 0.05)
    w3 = st.slider("Môi trường (f3)", 0.0, 1.0, 0.20, 0.05)
    w4 = st.slider("An ninh dữ liệu (f4)", 0.0, 1.0, 0.15, 0.05)
    w_sum = w1 + w2 + w3 + w4
    weights = np.array([w1, w2, w3, w4]) / w_sum if w_sum > 0 else np.array([0.25] * 4)
    st.caption(f"Trọng số chuẩn hóa: {', '.join(f'{v:.2f}' for v in weights)}")

    run_btn = st.button("🚀 Chạy NSGA-II", type="primary", use_container_width=True)


# ─────────────────────────────────────────────────────────────────
# Mô hình bài toán
# ─────────────────────────────────────────────────────────────────
TOTAL_BUDGET, FLOOR, CAP, H_MIN = 50_000, 5_000, 12_000, 12_000


@st.cache_data(show_spinner=False)
def run_nsga2(pop_size, n_gen, seed):
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.optimize import minimize

    class VietnamDigitalProblem(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=24, n_obj=4, n_ieq_constr=14, xl=0.0, xu=float(CAP))

        def _evaluate(self, x, out, *args, **kwargs):
            X = x.reshape(6, 4)
            f1 = -(BETA_MAT * X).sum()
            sums = X.sum(axis=1)
            f2 = np.abs(sums - sums.mean()).mean()
            f3 = (E_R * (X[:, 0] + X[:, 2])).sum()
            f4 = (RHO_R * X[:, 2]).sum() - (SIGMA_R * X[:, 3]).sum()
            out["F"] = [f1, f2, f3, f4]

            g = [sums.sum() - TOTAL_BUDGET]
            for i in range(6):
                g.append(FLOOR - sums[i])
                g.append(sums[i] - CAP)
            g.append(H_MIN - X[:, 3].sum())
            out["G"] = g

    res = minimize(VietnamDigitalProblem(), NSGA2(pop_size=pop_size), ("n_gen", n_gen), seed=seed, verbose=False)
    return res.F, res.X


if "nsga_result" not in st.session_state or run_btn:
    with st.spinner("Đang chạy NSGA-II..."):
        F, X = run_nsga2(pop_size, n_gen, seed)
        st.session_state["nsga_result"] = (F, X)

F, X_pop = st.session_state["nsga_result"]
F_disp = F.copy()
F_disp[:, 0] = -F_disp[:, 0]  # f1: chuyển lại dạng max GDP gain dương

# ─────────────────────────────────────────────────────────────────
# Câu 7.4.1-7.4.2 — Tập Pareto & biểu đồ
# ─────────────────────────────────────────────────────────────────
st.markdown("### 1️⃣-2️⃣ Câu 7.4.1-7.4.2 — Tập nghiệm Pareto")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Số nghiệm Pareto", f"{len(F_disp)}")
c2.metric("f1 (GDP gain) max", f"{F_disp[:,0].max():,.0f}")
c3.metric("f2 (MAD) min", f"{F_disp[:,1].min():,.0f}")
c4.metric("f4 (rủi ro ròng) min", f"{F_disp[:,3].min():,.0f}")

fig1 = go.Figure(data=go.Scatter3d(
    x=F_disp[:, 0], y=F_disp[:, 1], z=F_disp[:, 2],
    mode="markers",
    marker=dict(size=5, color=F_disp[:, 3], colorscale="RdYlGn_r",
                colorbar=dict(title="f4 rủi ro"), showscale=True),
))
fig1 = style_fig(fig1, "Đường biên Pareto 3D (f1 GDP gain, f2 MAD vùng, f3 CO₂) — màu = f4", height=520)
fig1.update_scenes(xaxis_title="f1: GDP gain", yaxis_title="f2: MAD vùng (bất bình đẳng)", zaxis_title="f3: CO₂")
st.plotly_chart(fig1, use_container_width=True)

# Parallel coordinates
fig2 = go.Figure(go.Parcoords(
    line=dict(color=F_disp[:, 0], colorscale="Viridis", showscale=True, colorbar=dict(title="f1")),
    dimensions=[
        dict(label="f1 GDP gain (max)", values=F_disp[:, 0]),
        dict(label="f2 MAD vùng (min)", values=F_disp[:, 1]),
        dict(label="f3 CO₂ (min)", values=F_disp[:, 2]),
        dict(label="f4 Rủi ro ròng (min)", values=F_disp[:, 3]),
    ],
))
fig2 = style_fig(fig2, "Biểu đồ song song (parallel coordinates) — 4 mục tiêu", height=420)
st.plotly_chart(fig2, use_container_width=True)

# ─────────────────────────────────────────────────────────────────
# Câu 7.4.3 — TOPSIS chọn nghiệm thỏa hiệp
# ─────────────────────────────────────────────────────────────────
st.markdown("### 3️⃣ Câu 7.4.3 — Chọn nghiệm thỏa hiệp bằng TOPSIS")

# Chuẩn hóa: đưa cả 4 mục tiêu về dạng "càng nhỏ càng tốt" để dùng chung công thức
F_for_topsis = F_disp.copy()
F_for_topsis[:, 0] = -F_for_topsis[:, 0]  # f1 GDP gain: đảo dấu (max -> min)

R = F_for_topsis / np.sqrt((F_for_topsis ** 2).sum(axis=0))
V = R * weights
A_star = V.min(axis=0)  # tất cả đều "cost" -> lý tưởng dương = min
A_neg = V.max(axis=0)
S_star = np.sqrt(((V - A_star) ** 2).sum(axis=1))
S_neg = np.sqrt(((V - A_neg) ** 2).sum(axis=1))
C_star = S_neg / (S_star + S_neg)

best_idx = np.argmax(C_star)
best_F = F_disp[best_idx]
best_X = X_pop[best_idx].reshape(6, 4)

c1, c2, c3, c4 = st.columns(4)
c1.metric("f1 GDP gain", f"{best_F[0]:,.0f}")
c2.metric("f2 MAD vùng", f"{best_F[1]:,.0f}")
c3.metric("f3 CO₂", f"{best_F[2]:,.0f}")
c4.metric("f4 Rủi ro ròng", f"{best_F[3]:,.0f}")

df_compromise = pd.DataFrame(best_X, index=[REGION_VI[r] for r in REGIONS], columns=ITEMS)
st.dataframe(df_compromise.style.format("{:,.0f}").background_gradient(cmap="YlOrRd", axis=None), use_container_width=True)

section_note(
    f"Nghiệm thỏa hiệp (TOPSIS, Cᵢ*={C_star[best_idx]:.3f}) với trọng số "
    f"({weights[0]:.2f} tăng trưởng, {weights[1]:.2f} bao trùm, {weights[2]:.2f} môi trường, "
    f"{weights[3]:.2f} an ninh) ưu tiên đầu tư vào hạ tầng/AI tại vùng có β cao "
    f"đồng thời bảo đảm phân bổ tương đối đồng đều giữa các vùng.",
    "success",
)

# ─────────────────────────────────────────────────────────────────
# Câu 7.4.4 — Chi phí cơ hội
# ─────────────────────────────────────────────────────────────────
st.markdown("### 4️⃣ Câu 7.4.4 — Chi phí cơ hội của nghiệm tăng trưởng cao nhất")

idx_max_growth = np.argmax(F_disp[:, 0])
growth_F = F_disp[idx_max_growth]

c1, c2, c3 = st.columns(3)
c1.metric("ΔGDP gain (tăng trưởng cao nhất vs thỏa hiệp)", f"{growth_F[0] - best_F[0]:+,.0f}")
delta_f2_pct = (growth_F[1]-best_F[1])/abs(best_F[1])*100 if best_F[1] != 0 else 0.0
delta_f3_pct = (growth_F[2]-best_F[2])/abs(best_F[2])*100 if best_F[2] != 0 else 0.0
c2.metric("ΔMAD vùng (bao trùm xấu đi)", f"{growth_F[1] - best_F[1]:+,.0f}", f"{delta_f2_pct:+.1f}%")
c3.metric("ΔCO₂ (môi trường xấu đi)", f"{growth_F[2] - best_F[2]:+,.0f}", f"{delta_f3_pct:+.1f}%")

section_note(
    f"Nghiệm tăng trưởng cao nhất (f1={growth_F[0]:,.0f}) đạt thêm "
    f"{growth_F[0]-best_F[0]:,.0f} đơn vị GDP gain so với nghiệm thỏa hiệp, nhưng "
    f"phải **hy sinh** bao trùm (MAD vùng thay đổi {delta_f2_pct:+.1f}%) và "
    f"môi trường (CO₂ thay đổi {delta_f3_pct:+.1f}%). "
    f"Đây là minh chứng định lượng cho đánh đổi giữa tăng trưởng GDP và các mục tiêu "
    f"công bằng/xanh hóa nêu tại Văn kiện Đại hội XIII và cam kết COP26.",
    "warning",
)
