"""
pages/11_Bai11_QLearning_RL.py
==================================
Bai 11 - Hoc tang cuong (Q-learning) cho chinh sach kinh te thich nghi.

MDP: 3^4=81 trang thai (GDP growth, Digital index, AI capacity, Unemployment risk)
5 hanh dong phan bo ngan sach (a0..a4).
Reward = w1*dGDP - w2*dUnemploy - w3*CyberRisk - w4*Emission
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.utils import page_header, section_note, style_fig, QUALITATIVE_SEQ

st.set_page_config(page_title="Bài 11 — Q-learning RL", page_icon="🤖", layout="wide")

page_header(
    "Bài 11 — Học tăng cường (Q-learning) cho chính sách kinh tế thích nghi",
    "MDP 81 trạng thái, 5 hành động — tabular Q-learning — Cấp độ KHÓ",
    icon="🤖",
)

with st.expander("📖 Lý thuyết & mô hình toán học", expanded=False):
    st.markdown("**Trạng thái** $s_t$ (rời rạc, 3 mức mỗi yếu tố — tổng $3^4=81$ trạng thái):")
    st.markdown("- GDP growth ∈ {low, medium, high}\n- Digital index ∈ {low, medium, high}\n"
                 "- AI capacity ∈ {low, medium, high}\n- Unemployment risk ∈ {low, medium, high}")
    st.markdown("**Hành động** $a_t$ — 5 chiến lược phân bổ (K, D, AI, H):")
    st.markdown(
        "- a0 Truyền thống: 70/10/10/10\n- a1 Cân bằng: 40/25/15/20\n- a2 Số hóa nhanh: 25/45/15/15\n"
        "- a3 AI dẫn dắt: 20/20/45/15\n- a4 Bao trùm: 30/20/10/40"
    )
    st.latex(r"R_t = w_1 \Delta GDP - w_2 \Delta unemploy - w_3\, CyberRisk - w_4\, Emission")
    st.latex(r"Q(s,a) \leftarrow Q(s,a) + \alpha[R + \gamma \max_{a'}Q(s',a') - Q(s,a)]")
    st.markdown(
        "$w=(0{,}40;\\ 0{,}25;\\ 0{,}20;\\ 0{,}15)$. $CyberRisk \\propto$ tỷ trọng AI, "
        "$Emission \\propto$ tỷ trọng K+AI. "
        "**Lưu ý quan trọng** (Mục 11 bài báo nguồn): AI hỗ trợ ra quyết định, "
        "**không thay thế** trách nhiệm chính trị-xã hội."
    )
    st.caption("Nguồn: Mục 11.2-11.3, Đề bài cuối kì.")

ACTIONS = {
    0: np.array([0.70, 0.10, 0.10, 0.10]),
    1: np.array([0.40, 0.25, 0.15, 0.20]),
    2: np.array([0.25, 0.45, 0.15, 0.15]),
    3: np.array([0.20, 0.20, 0.45, 0.15]),
    4: np.array([0.30, 0.20, 0.10, 0.40]),
}
ACTION_NAMES = ["a0 Truyền thống", "a1 Cân bằng", "a2 Số hóa nhanh", "a3 AI dẫn dắt", "a4 Bao trùm"]
LEVEL_NAMES = ["Thấp", "Trung bình", "Cao"]

with st.sidebar:
    st.markdown("### ⚙️ Tham số Q-learning")
    n_episodes = st.select_slider("Số episodes", [2000, 5000, 10000, 20000], 10000)
    alpha = st.slider("α — learning rate", 0.01, 0.5, 0.10, 0.01)
    gamma = st.slider("γ — discount factor", 0.80, 0.99, 0.95, 0.01)
    T_ep = st.slider("Độ dài episode (năm)", 5, 15, 10)
    w1 = st.slider("w₁ — GDP growth", 0.0, 1.0, 0.40, 0.05)
    w2 = st.slider("w₂ — Unemployment", 0.0, 1.0, 0.25, 0.05)
    w3 = st.slider("w₃ — Cyber risk", 0.0, 1.0, 0.20, 0.05)
    w4 = st.slider("w₄ — Emission", 0.0, 1.0, 0.15, 0.05)
    w_sum = w1 + w2 + w3 + w4
    W = np.array([w1, w2, w3, w4]) / w_sum if w_sum > 0 else np.array([0.25] * 4)
    seed = st.number_input("Seed", 0, 9999, 42)
    run_btn = st.button("🚀 Huấn luyện Q-learning", type="primary", use_container_width=True)


def step(state, action_idx, rng, W):
    gdp_g, dig, ai, unemp = state
    a = ACTIONS[action_idx]
    p_gdp_up = 0.3 + 0.5 * a[0] + 0.2 * a[2]
    p_dig_up = 0.2 + 0.8 * a[1]
    p_ai_up = 0.2 + 0.8 * a[2]
    p_unemp_down = 0.2 + 0.6 * a[3] - 0.3 * a[2]

    new_gdp = int(np.clip(gdp_g + (1 if rng.random() < p_gdp_up else (-1 if rng.random() < 0.2 else 0)), 0, 2))
    new_dig = int(np.clip(dig + (1 if rng.random() < p_dig_up else 0), 0, 2))
    new_ai = int(np.clip(ai + (1 if rng.random() < p_ai_up else 0), 0, 2))
    new_unemp = int(np.clip(unemp + (-1 if rng.random() < p_unemp_down else (1 if rng.random() < 0.15 else 0)), 0, 2))

    d_gdp = new_gdp - gdp_g
    d_unemp = new_unemp - unemp
    cyber_risk = a[2]
    emission = a[0] * 0.5 + a[2] * 0.5

    reward = W[0] * d_gdp - W[1] * d_unemp - W[2] * cyber_risk - W[3] * emission
    return (new_gdp, new_dig, new_ai, new_unemp), reward


@st.cache_data(show_spinner=False)
def train_qlearning(n_episodes, alpha, gamma, T_ep, W, seed):
    Q = np.zeros((3, 3, 3, 3, 5))
    rng = np.random.default_rng(seed)
    learning_curve = []
    for ep in range(n_episodes):
        s = tuple(rng.integers(0, 3, 4))
        eps = max(0.05, 1.0 - ep / (n_episodes * 0.5))
        ep_reward = 0.0
        for t in range(T_ep):
            a = int(rng.integers(5)) if rng.random() < eps else int(np.argmax(Q[s]))
            s2, r = step(s, a, rng, W)
            Q[s + (a,)] += alpha * (r + gamma * Q[s2].max() - Q[s + (a,)])
            ep_reward += r
            s = s2
        if ep % max(1, n_episodes // 200) == 0:
            learning_curve.append(ep_reward)
    return Q, learning_curve


@st.cache_data(show_spinner=False)
def evaluate_policy(Q, _policy_fn, n_episodes, T_ep, W, seed):
    rng = np.random.default_rng(seed + 1)
    total = 0.0
    for ep in range(n_episodes):
        s = tuple(rng.integers(0, 3, 4))
        for t in range(T_ep):
            a = _policy_fn(Q, s, rng)
            s2, r = step(s, a, rng, W)
            total += r
            s = s2
    return total / n_episodes


if "Q11" not in st.session_state or run_btn:
    with st.spinner("Đang huấn luyện Q-learning..."):
        Q, curve = train_qlearning(n_episodes, alpha, gamma, T_ep, W, seed)
        st.session_state["Q11"] = (Q, curve)

Q, curve = st.session_state["Q11"]

# ─────────────────────────────────────────────────────────────────
# Câu 11.3.1-11.3.2 — Đã train
# ─────────────────────────────────────────────────────────────────
st.markdown("### 1️⃣-2️⃣ Câu 11.3.1-11.3.2 — Huấn luyện Q-learning")

c1, c2, c3 = st.columns(3)
c1.metric("Số trạng thái", "81 (3⁴)")
c2.metric("Số hành động", "5")
c3.metric("Episodes đã train", f"{n_episodes:,}")

fig0 = go.Figure(go.Scatter(y=curve, mode="lines", line=dict(color=QUALITATIVE_SEQ[0], width=1.5)))
fig0 = style_fig(fig0, "Learning curve — tổng reward mỗi episode (sampled)", height=350)
fig0.update_xaxes(title="Episode (sampled)")
fig0.update_yaxes(title="Tổng reward / episode")
st.plotly_chart(fig0, use_container_width=True)

# ─────────────────────────────────────────────────────────────────
# Câu 11.3.3 — Chính sách tại các trạng thái
# ─────────────────────────────────────────────────────────────────
st.markdown("### 3️⃣ Câu 11.3.3 — Chính sách π*(s) tại các trạng thái")

TEST_STATES = {
    "VN 2026 thực tế (GDP=TB, D=TB, AI=Thấp, U=TB)": (1, 1, 0, 1),
    "Tăng trưởng thấp, D thấp, U cao": (0, 0, 1, 2),
    "Tăng trưởng cao, AI cao, U thấp": (2, 2, 2, 0),
    "Tất cả mức thấp": (0, 0, 0, 0),
    "Tất cả mức cao": (2, 2, 2, 2),
}

rows = []
for name, s in TEST_STATES.items():
    best_a = int(np.argmax(Q[s]))
    rows.append({"Trạng thái": name, "GDP": LEVEL_NAMES[s[0]], "Digital": LEVEL_NAMES[s[1]],
                  "AI": LEVEL_NAMES[s[2]], "Unemploy": LEVEL_NAMES[s[3]],
                  "π*(s)": ACTION_NAMES[best_a]})
df_policy = pd.DataFrame(rows)
st.dataframe(df_policy, use_container_width=True, hide_index=True)

fig1 = go.Figure()
for name, s in TEST_STATES.items():
    fig1.add_trace(go.Bar(x=ACTION_NAMES, y=Q[s], name=name))
fig1.update_layout(barmode="group")
fig1 = style_fig(fig1, "Q(s,a) tại các trạng thái khởi đầu khác nhau", height=420)
fig1.update_yaxes(title="Q-value")
st.plotly_chart(fig1, use_container_width=True)

# ─────────────────────────────────────────────────────────────────
# Câu 11.3.4 — So sánh với rule-based
# ─────────────────────────────────────────────────────────────────
st.markdown("### 4️⃣ Câu 11.3.4 — So sánh π* với chính sách rule-based")

eval_episodes = 500

policy_learned = lambda Q, s, rng: int(np.argmax(Q[s]))
policy_a1 = lambda Q, s, rng: 1
policy_a3 = lambda Q, s, rng: 3
policy_random = lambda Q, s, rng: int(rng.integers(5))

results = {}
for name, pol in [("π* (Q-learning)", policy_learned), ("Luôn a1 (Cân bằng)", policy_a1),
                   ("Luôn a3 (AI dẫn dắt)", policy_a3), ("Random", policy_random)]:
    results[name] = evaluate_policy(Q, pol, eval_episodes, T_ep, W, seed)

df_compare = pd.DataFrame({"Chính sách": list(results.keys()), "Reward TB/episode": list(results.values())})
df_compare = df_compare.sort_values("Reward TB/episode", ascending=False)

fig2 = go.Figure(go.Bar(
    x=df_compare["Chính sách"], y=df_compare["Reward TB/episode"],
    marker_color=[QUALITATIVE_SEQ[0] if c.startswith("π*") else QUALITATIVE_SEQ[3] for c in df_compare["Chính sách"]],
    text=[f"{v:.3f}" for v in df_compare["Reward TB/episode"]], textposition="outside",
))
fig2 = style_fig(fig2, f"Reward trung bình/episode — {eval_episodes} episodes đánh giá", height=400)
fig2.update_yaxes(title="Reward trung bình")
st.plotly_chart(fig2, use_container_width=True)

best_policy = df_compare.iloc[0]["Chính sách"]
if best_policy.startswith("π*"):
    section_note(
        f"Chính sách học được **π*** vượt trội so với các chính sách rule-based cố định "
        f"(reward TB = {df_compare.iloc[0]['Reward TB/episode']:.3f}) — minh chứng giá trị "
        f"của **chính sách thích nghi theo trạng thái** so với phân bổ cố định.",
        "success",
    )
else:
    section_note(
        f"Trong lần huấn luyện này, chính sách rule-based **{best_policy}** có reward TB cao nhất. "
        f"Điều này có thể do số episodes huấn luyện chưa đủ lớn — hãy tăng episodes ở sidebar.",
        "warning",
    )

section_note(
    "**Nhắc lại nguyên tắc (Mục 11 bài báo nguồn):** π* chỉ là công cụ hỗ trợ — việc tích hợp vào "
    "hoạch định chính sách thực tế cần qua quy trình thảo luận chính trị-xã hội, không tự động "
    "thực thi. AI hỗ trợ ra quyết định, **không thay thế** trách nhiệm của Chính phủ và Quốc hội.",
    "info",
)
