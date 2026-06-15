"""
pages/12_Bai12_AIDEOM_TichHop.py
====================================
Bai 12 - Do an tich hop AIDEOM-VN.

6 module: M1 Du bao kinh te (Cobb-Douglas), M2 Danh gia san sang so (TOPSIS),
M3 Toi uu phan bo (LP), M4 Mo phong lao dong (NetJob), M5 Danh gia rui ro,
M6 Dashboard 5 kich ban chinh sach.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import cvxpy as cp
import streamlit as st

from src.data_loader import get_table_1_3, CD_PARAMS, load_regions, load_sectors
from src.utils import page_header, section_note, style_fig, QUALITATIVE_SEQ, cobb_douglas, mape

st.set_page_config(page_title="Bài 12 — AIDEOM-VN Tích hợp", page_icon="🇻🇳", layout="wide")

page_header(
    "Bài 12 — Đồ án tích hợp: Nguyên mẫu mô hình AIDEOM-VN",
    "6 module liên kết + Dashboard 5 kịch bản chính sách — Cấp độ KHÓ",
    icon="🇻🇳",
)

with st.expander("📖 Cấu trúc 6 module (Mục 14, đề bài cuối kì)", expanded=False):
    st.markdown("""
| Module | Tên | Kỹ thuật chính |
|---|---|---|
| M1 | Dự báo kinh tế | Cobb-Douglas mở rộng (Bài 1) |
| M2 | Đánh giá sẵn sàng số | TOPSIS + Entropy (Bài 6) |
| M3 | Tối ưu phân bổ | LP ngành-vùng (Bài 4) |
| M4 | Mô phỏng lao động | NetJob (Bài 9) |
| M5 | Đánh giá rủi ro | Đa mục tiêu (Bài 7) |
| M6 | Dashboard ra quyết định | Streamlit / Plotly |
""")
    st.caption("Nguồn: Mục 12.1-12.2, Đề bài cuối kì — 5 kịch bản chính sách Mục 15.")

REGIONS = ["NMM", "RRD", "NCC", "CH", "SE", "MD"]
REGION_VI = {"NMM": "TD&MN phía Bắc", "RRD": "ĐB sông Hồng", "NCC": "BTB & DH Trung Bộ",
              "CH": "Tây Nguyên", "SE": "Đông Nam Bộ", "MD": "ĐB sông Cửu Long"}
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

SCENARIOS = {
    "S1. Truyền thống": {"share": [0.70, 0.10, 0.10, 0.10], "desc": "Tập trung vốn vật chất, FDI, hạ tầng truyền thống, xuất khẩu"},
    "S2. Số hóa nhanh": {"share": [0.25, 0.45, 0.15, 0.15], "desc": "Tăng đầu tư chính phủ số, doanh nghiệp số, thanh toán số"},
    "S3. AI dẫn dắt": {"share": [0.20, 0.20, 0.45, 0.15], "desc": "Ưu tiên AI, dữ liệu lớn, bán dẫn, trung tâm dữ liệu"},
    "S4. Bao trùm số": {"share": [0.30, 0.20, 0.10, 0.40], "desc": "Ưu tiên vùng yếu, SME, giáo dục số, nông nghiệp số"},
}

with st.sidebar:
    st.markdown("### ⚙️ Tham số chung")
    total_budget = st.slider("Ngân sách số quốc gia (tỷ VND)", 30_000, 70_000, 50_000, 1_000)
    chosen_scenarios = st.multiselect("Chọn kịch bản so sánh (M6)", list(SCENARIOS.keys()) + ["S5. Tối ưu cân bằng"],
                                       default=["S1. Truyền thống", "S3. AI dẫn dắt", "S5. Tối ưu cân bằng"])

tabs = st.tabs(["📈 Tổng quan (M1-M2)", "💰 Phân bổ (M3)", "📋 5 Kịch bản (M6)", "⚠️ Cảnh báo rủi ro (M4-M5)"])

# ═════════════════════════════════════════════════════════════════
# TAB 1: M1 (Cobb-Douglas) + M2 (TOPSIS)
# ═════════════════════════════════════════════════════════════════
with tabs[0]:
    st.markdown("## M1 — Dự báo kinh tế (Cobb-Douglas)")

    if st.button("▶️ Chạy M1"):
        st.session_state["run_m1"] = True

    df1 = get_table_1_3()
    Y, K, L, D, AI, H = (df1[c].values.astype(float) for c in ["Y", "K", "L", "D", "AI", "H"])
    A = Y / cobb_douglas(K, L, D, AI, H, A=1.0, **CD_PARAMS)
    A_mean = A.mean()
    Y_hat = cobb_douglas(K, L, D, AI, H, A=A_mean, **CD_PARAMS)
    mape_val = mape(Y, Y_hat)

    c1, c2, c3 = st.columns(3)
    c1.metric("MAPE (Cobb-Douglas)", f"{mape_val:.2f}%")
    c2.metric("Ā (TFP trung bình)", f"{A_mean:.4f}")

    # Dự báo 2030
    T_sim = 5
    K_sim = K[-1] * 1.06 ** np.arange(T_sim + 1)
    L_sim = L[-1] * 1.06 ** np.arange(T_sim + 1)
    A_sim = A[-1] * 1.012 ** np.arange(T_sim + 1)
    D_sim = np.linspace(D[-1], 30.0, T_sim + 1)
    AI_sim = np.linspace(AI[-1], 100.0, T_sim + 1)
    H_sim = np.linspace(H[-1], 35.0, T_sim + 1)
    Y_sim = np.array([cobb_douglas(K_sim[t], L_sim[t], D_sim[t], AI_sim[t], H_sim[t], A=A_sim[t], **CD_PARAMS) for t in range(T_sim + 1)])
    c3.metric("Y 2030 dự báo", f"{Y_sim[-1]:,.0f} ngh.tỷ")

    st.markdown("**Phân rã đóng góp tăng trưởng 2020-2025**")
    dln_Y = np.diff(np.log(Y))
    dln_K, dln_L, dln_D, dln_AI, dln_H = (np.diff(np.log(x)) for x in (K, L, D, AI, H))
    dln_A = np.diff(np.log(A))
    contribs = {
        "TFP (A)": dln_A.mean() * 100, "Vốn (K)": CD_PARAMS["alpha"] * dln_K.mean() * 100,
        "Lao động (L)": CD_PARAMS["beta"] * dln_L.mean() * 100, "Số hóa (D)": CD_PARAMS["gamma"] * dln_D.mean() * 100,
        "AI": CD_PARAMS["delta"] * dln_AI.mean() * 100, "Nhân lực số (H)": CD_PARAMS["theta"] * dln_H.mean() * 100,
    }
    fig_m1 = go.Figure(go.Bar(x=list(contribs.keys()), y=list(contribs.values()),
                                marker_color=QUALITATIVE_SEQ[:6],
                                text=[f"{v:.3f}" for v in contribs.values()], textposition="outside"))
    fig_m1 = style_fig(fig_m1, "Đóng góp tăng trưởng TB 2020-2025 (%/năm)", height=380)
    st.plotly_chart(fig_m1, use_container_width=True)

    st.divider()
    st.markdown("## M2 — Đánh giá sẵn sàng số (TOPSIS)")

    regions = load_regions().copy()
    CRITERIA = ["grdp_per_capita_million_VND", "fdi_registered_billion_USD", "digital_index_0_100",
                 "ai_readiness_0_100", "trained_labor_pct", "rd_intensity_pct", "internet_penetration_pct", "gini_coef"]
    IS_BENEFIT = [True, True, True, True, True, True, True, False]
    X = regions[CRITERIA].values.astype(float)
    w = np.array([0.10, 0.10, 0.15, 0.20, 0.15, 0.15, 0.05, 0.10])

    R = X / np.sqrt((X ** 2).sum(axis=0))
    V = R * w
    is_b = np.array(IS_BENEFIT)
    A_star = np.where(is_b, V.max(axis=0), V.min(axis=0))
    A_neg = np.where(is_b, V.min(axis=0), V.max(axis=0))
    S_star = np.sqrt(((V - A_star) ** 2).sum(axis=1))
    S_neg = np.sqrt(((V - A_neg) ** 2).sum(axis=1))
    C_star = S_neg / (S_star + S_neg)

    df_topsis = pd.DataFrame({"Vùng": regions["region_name_en"], "TOPSIS": C_star, "AI Readiness": regions["ai_readiness_0_100"],
                                "Digital Index": regions["digital_index_0_100"]}).sort_values("TOPSIS", ascending=False)

    col_l, col_r = st.columns(2)
    with col_l:
        fig_m2a = go.Figure(go.Bar(x=df_topsis["TOPSIS"], y=df_topsis["Vùng"], orientation="h",
                                     marker_color=QUALITATIVE_SEQ[0], text=[f"{v:.3f}" for v in df_topsis["TOPSIS"]], textposition="outside"))
        fig_m2a.update_yaxes(autorange="reversed")
        fig_m2a = style_fig(fig_m2a, "Xếp hạng sẵn sàng số (TOPSIS)", height=380)
        st.plotly_chart(fig_m2a, use_container_width=True)
    with col_r:
        fig_m2b = go.Figure(go.Scatter(x=df_topsis["Digital Index"], y=df_topsis["AI Readiness"], mode="markers+text",
                                         text=df_topsis["Vùng"], textposition="top center",
                                         marker=dict(size=df_topsis["TOPSIS"] * 40, color=QUALITATIVE_SEQ[1])))
        fig_m2b = style_fig(fig_m2b, "Bản đồ Digital Index vs AI Readiness (kích thước = TOPSIS)", height=380)
        fig_m2b.update_xaxes(title="Digital Index")
        fig_m2b.update_yaxes(title="AI Readiness")
        st.plotly_chart(fig_m2b, use_container_width=True)

    section_note(
        f"M1: Cobb-Douglas khớp dữ liệu với MAPE={mape_val:.2f}%, GDP 2030 dự báo "
        f"{Y_sim[-1]:,.0f} ngh.tỷ. M2: vùng sẵn sàng số cao nhất là "
        f"**{df_topsis.iloc[0]['Vùng']}** (TOPSIS={df_topsis.iloc[0]['TOPSIS']:.3f}) — "
        f"ứng viên hàng đầu cho đầu tư AI/số hóa.",
        "info",
    )

# ═════════════════════════════════════════════════════════════════
# TAB 2: M3 — LP phân bổ
# ═════════════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown("## M3 — Tối ưu phân bổ ngân sách (LP)")

    Xc = cp.Variable((6, 4), nonneg=True)
    constraints = [cp.sum(Xc) <= total_budget]
    for i in range(6):
        constraints += [cp.sum(Xc[i, :]) >= total_budget * 0.08, cp.sum(Xc[i, :]) <= total_budget * 0.30]
    constraints += [cp.sum(Xc[:, 3]) >= total_budget * 0.20]  # sàn nhân lực số ~20%
    prob = cp.Problem(cp.Maximize(cp.sum(cp.multiply(BETA_MAT, Xc))), constraints)
    prob.solve()
    Z_star = prob.value
    matrix = Xc.value

    c1, c2 = st.columns(2)
    c1.metric("Z* — GDP gain tối ưu (S5)", f"{Z_star:,.0f} tỷ VND")
    c2.metric("Hiệu suất biên Z*/Budget", f"{Z_star/total_budget:.3f}")

    df_alloc = pd.DataFrame(
        np.round(matrix, 0).astype(int) if matrix is not None else np.zeros((6, 4)),
        index=[REGION_VI[r] for r in REGIONS],
        columns=["Hạ tầng số", "CĐS DN", "AI", "Nhân lực số"]
    )
    fig_m3 = go.Figure(go.Heatmap(
        z=df_alloc.values, x=df_alloc.columns, y=df_alloc.index,
        colorscale="YlOrRd",
        text=df_alloc.values,
        texttemplate="%{text:,}",
        colorbar=dict(title="tỷ VND"),
    ))
    fig_m3 = style_fig(fig_m3, f"Phân bổ tối ưu S5 (Tối ưu cân bằng) — ngân sách {total_budget:,.0f} tỷ VND", height=450)
    st.plotly_chart(fig_m3, use_container_width=True)

    st.dataframe(
        df_alloc.style.format("{:,.0f}").background_gradient(cmap="YlOrRd", axis=None),
        use_container_width=True,
    )

# ═════════════════════════════════════════════════════════════════
# TAB 3: M6 — 5 kịch bản
# ═════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown("## M6 — So sánh 5 kịch bản chính sách 2030")

    beta_avg = {j: np.mean([BETA[(r, j)] for r in REGIONS]) for j in ITEMS}

    rows = []
    for name, info in SCENARIOS.items():
        shares = info["share"]
        gdp_gain = sum(beta_avg[ITEMS[i]] * shares[i] * total_budget for i in range(4))
        h_share = shares[3]
        rows.append({"Kịch bản": name, "Mô tả": info["desc"], "GDP gain (tỷ)": gdp_gain,
                      "x_K": shares[0]*total_budget, "x_D": shares[1]*total_budget,
                      "x_AI": shares[2]*total_budget, "x_H": shares[3]*total_budget})

    # S5: từ M3 (LP tối ưu)
    s5_gain = Z_star
    s5_shares = matrix.sum(axis=0) / total_budget
    rows.append({"Kịch bản": "S5. Tối ưu cân bằng", "Mô tả": "Kết quả mô hình AIDEOM-VN (LP M3)",
                  "GDP gain (tỷ)": s5_gain, "x_K": matrix.sum(axis=0)[0], "x_D": matrix.sum(axis=0)[1],
                  "x_AI": matrix.sum(axis=0)[2], "x_H": matrix.sum(axis=0)[3]})

    df_scenarios = pd.DataFrame(rows)
    df_display = df_scenarios[df_scenarios["Kịch bản"].isin(chosen_scenarios)] if chosen_scenarios else df_scenarios

    st.dataframe(
        df_display[["Kịch bản", "Mô tả", "GDP gain (tỷ)", "x_K", "x_D", "x_AI", "x_H"]]
        .style.format({"GDP gain (tỷ)": "{:,.0f}", "x_K": "{:,.0f}", "x_D": "{:,.0f}", "x_AI": "{:,.0f}", "x_H": "{:,.0f}"}),
        use_container_width=True, hide_index=True,
    )

    fig_m6a = go.Figure(go.Bar(
        x=df_display["Kịch bản"], y=df_display["GDP gain (tỷ)"], marker_color=QUALITATIVE_SEQ[:len(df_display)],
        text=[f"{v:,.0f}" for v in df_display["GDP gain (tỷ)"]], textposition="outside",
    ))
    fig_m6a = style_fig(fig_m6a, "GDP gain theo kịch bản (tỷ VND)", height=400)
    st.plotly_chart(fig_m6a, use_container_width=True)

    fig_m6b = go.Figure()
    for _, row in df_display.iterrows():
        fig_m6b.add_trace(go.Scatterpolar(
            r=[row["x_K"], row["x_D"], row["x_AI"], row["x_H"], row["x_K"]],
            theta=["Vốn K", "Số hóa D", "AI", "Nhân lực H", "Vốn K"],
            fill="toself", name=row["Kịch bản"],
        ))
    fig_m6b = style_fig(fig_m6b, "Cấu trúc phân bổ theo kịch bản (radar)", height=450)
    st.plotly_chart(fig_m6b, use_container_width=True)

    best_scenario = df_display.loc[df_display["GDP gain (tỷ)"].idxmax(), "Kịch bản"]
    section_note(
        f"Trong các kịch bản đang so sánh, **{best_scenario}** có GDP gain cao nhất "
        f"({df_display['GDP gain (tỷ)'].max():,.0f} tỷ VND). Tuy nhiên GDP gain đơn lẻ "
        f"chưa phản ánh đầy đủ các mục tiêu bao trùm, môi trường, an ninh dữ liệu (xem tab Cảnh báo rủi ro).",
        "info",
    )

# ═════════════════════════════════════════════════════════════════
# TAB 4: M4-M5 — Cảnh báo rủi ro
# ═════════════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown("## M4 — Mô phỏng lao động (NetJob theo kịch bản)")

    sectors = load_sectors().copy()
    risk_frac = sectors["automation_risk_pct"].values / 100
    avg_risk = np.average(risk_frac, weights=sectors["labor_million"])

    st.markdown("## M5 — Đánh giá rủi ro đa chiều theo kịch bản")

    E_R = np.array([0.42, 0.55, 0.48, 0.32, 0.62, 0.38])
    RHO_R = np.array([0.18, 0.45, 0.28, 0.12, 0.52, 0.22])
    SIGMA_R = np.array([0.32, 0.28, 0.30, 0.35, 0.25, 0.30])

    risk_rows = []
    for name, info in SCENARIOS.items():
        shares = np.array(info["share"])
        x_region = total_budget * shares / 6  # phân bổ đều 6 vùng (giả định cho kịch bản cố định)
        co2 = (E_R * (x_region[0] + x_region[2]) * 6 / total_budget * total_budget / 6 * 6).sum()  # simplify
        co2 = float(np.sum(E_R) * (shares[0] + shares[2]) * total_budget / 6)
        cyber = float(np.sum(RHO_R) * shares[2] * total_budget / 6)
        cyber_mitig = float(np.sum(SIGMA_R) * shares[3] * total_budget / 6)
        net_risk = cyber - cyber_mitig
        risk_rows.append({"Kịch bản": name, "Phát thải CO₂ (proxy)": co2, "Rủi ro an ninh dữ liệu ròng (proxy)": net_risk,
                            "Tỷ trọng AI": shares[2], "Tỷ trọng H": shares[3]})

    # S5
    co2_s5 = float((E_R * (matrix[:, 0] + matrix[:, 2])).sum())
    cyber_s5 = float((RHO_R * matrix[:, 2]).sum())
    mitig_s5 = float((SIGMA_R * matrix[:, 3]).sum())
    risk_rows.append({"Kịch bản": "S5. Tối ưu cân bằng", "Phát thải CO₂ (proxy)": co2_s5,
                       "Rủi ro an ninh dữ liệu ròng (proxy)": cyber_s5 - mitig_s5,
                       "Tỷ trọng AI": matrix[:, 2].sum()/total_budget, "Tỷ trọng H": matrix[:, 3].sum()/total_budget})

    df_risk = pd.DataFrame(risk_rows)
    df_risk_display = df_risk[df_risk["Kịch bản"].isin(chosen_scenarios)] if chosen_scenarios else df_risk

    col_l, col_r = st.columns(2)
    with col_l:
        fig_r1 = go.Figure(go.Bar(x=df_risk_display["Kịch bản"], y=df_risk_display["Phát thải CO₂ (proxy)"],
                                    marker_color=QUALITATIVE_SEQ[6],
                                    text=[f"{v:,.0f}" for v in df_risk_display["Phát thải CO₂ (proxy)"]], textposition="outside"))
        fig_r1 = style_fig(fig_r1, "Phát thải CO₂ (proxy) theo kịch bản", height=380)
        st.plotly_chart(fig_r1, use_container_width=True)
    with col_r:
        fig_r2 = go.Figure(go.Bar(x=df_risk_display["Kịch bản"], y=df_risk_display["Rủi ro an ninh dữ liệu ròng (proxy)"],
                                    marker_color=[QUALITATIVE_SEQ[0] if v <= 0 else QUALITATIVE_SEQ[6] for v in df_risk_display["Rủi ro an ninh dữ liệu ròng (proxy)"]],
                                    text=[f"{v:,.0f}" for v in df_risk_display["Rủi ro an ninh dữ liệu ròng (proxy)"]], textposition="outside"))
        fig_r2 = style_fig(fig_r2, "Rủi ro an ninh dữ liệu ròng (proxy)", height=380)
        st.plotly_chart(fig_r2, use_container_width=True)

    high_risk = df_risk_display.loc[df_risk_display["Rủi ro an ninh dữ liệu ròng (proxy)"].idxmax(), "Kịch bản"]
    low_emission = df_risk_display.loc[df_risk_display["Phát thải CO₂ (proxy)"].idxmin(), "Kịch bản"]

    if df_risk_display["Rủi ro an ninh dữ liệu ròng (proxy)"].max() > 0:
        section_note(
            f"⚠️ Kịch bản **{high_risk}** có rủi ro an ninh dữ liệu ròng dương cao nhất "
            f"(đầu tư AI vượt quá năng lực giảm thiểu từ nhân lực H). Kịch bản phát thải thấp nhất: "
            f"**{low_emission}**. Khuyến nghị: kết hợp đầu tư AI với đào tạo nhân lực an ninh số tương ứng.",
            "warning",
        )
    else:
        section_note(
            f"Tất cả kịch bản đang so sánh có rủi ro an ninh dữ liệu ròng ≤ 0 (năng lực giảm thiểu từ H "
            f"đủ bù đắp rủi ro từ AI). Kịch bản phát thải CO₂ thấp nhất: **{low_emission}**.",
            "success",
        )

    section_note(
        "Tổng kết AIDEOM-VN: M1-M2 cung cấp bức tranh hiện trạng và dự báo; M3 đề xuất phân bổ tối ưu "
        "(S5); M4-M5 cảnh báo đánh đổi lao động, môi trường, an ninh dữ liệu giữa các kịch bản. "
        "Quyết định cuối cùng cần kết hợp kết quả định lượng với thảo luận chính sách (Bài 7, 10, 11) "
        "— phù hợp triết lý 'AI hỗ trợ, không thay thế quyết định chính trị-xã hội'.",
        "info",
    )
