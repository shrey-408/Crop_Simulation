import streamlit as st
import numpy as np
import pandas as pd
import random
from itertools import product
import matplotlib.pyplot as plt

st.set_page_config(page_title="RL Crop Planning", layout="wide")

st.title("Smart Crop Planning using Reinforcement Learning")

# ----------------------------
# State Definitions
# ----------------------------

seasons = ["Rainy", "Winter", "Summer"]
soil_levels = ["Low", "Medium", "High"]
rainfall_levels = ["Low", "Normal", "High"]
actions = ["Rice", "Wheat", "Pulses"]

states = list(product(seasons, soil_levels, rainfall_levels))
state_to_idx = {s: i for i, s in enumerate(states)}
idx_to_state = {i: s for s, i in state_to_idx.items()}

n_states = len(states)
n_actions = len(actions)

# ----------------------------
# Sidebar Controls
# ----------------------------

st.sidebar.header("Environment Settings")

gamma = st.sidebar.slider("Discount Factor", 0.5, 0.99, 0.9)
episodes = st.sidebar.slider("Simulation Seasons", 5, 50, 10)

init_season = st.sidebar.selectbox("Initial Season", seasons)
init_soil = st.sidebar.selectbox("Initial Soil", soil_levels)
init_rain = st.sidebar.selectbox("Initial Rainfall", rainfall_levels)

# ----------------------------
# Environment Model
# ----------------------------

season_transition = {
    "Rainy": "Winter",
    "Winter": "Summer",
    "Summer": "Rainy"
}

rainfall_transition = {
    "Low": {"Low": 0.5, "Normal": 0.3, "High": 0.2},
    "Normal": {"Low": 0.2, "Normal": 0.5, "High": 0.3},
    "High": {"Low": 0.1, "Normal": 0.4, "High": 0.5}
}

def soil_transition(soil, action):
    if action == "Pulses":
        if soil == "Low":
            return {"Low": 0.4, "Medium": 0.6}
        if soil == "Medium":
            return {"Medium": 0.4, "High": 0.6}
        return {"High": 1.0}

    if action == "Rice":
        if soil == "High":
            return {"Medium": 0.7, "High": 0.3}
        if soil == "Medium":
            return {"Low": 0.4, "Medium": 0.6}
        return {"Low": 1.0}

    if action == "Wheat":
        if soil == "High":
            return {"High": 0.6, "Medium": 0.4}
        if soil == "Medium":
            return {"Medium": 0.7, "Low": 0.3}
        return {"Low": 1.0}

def reward(state, action):
    season, soil, rain = state
    base = 0

    if action == "Rice":
        if season == "Rainy" and rain == "High":
            base = 100
        elif rain == "Low":
            base = -20
        else:
            base = 40

    if action == "Wheat":
        if season == "Winter" and rain == "Normal":
            base = 80
        else:
            base = 30

    if action == "Pulses":
        base = 50

    if soil == "High":
        base += 10
    if soil == "Low":
        base -= 10

    return base

# ----------------------------
# Build Transition Matrices
# ----------------------------

def build_model():
    P = np.zeros((n_states, n_actions, n_states))
    R = np.zeros((n_states, n_actions))

    for s_idx, state in enumerate(states):
        season, soil, rain = state
        for a_idx, action in enumerate(actions):

            R[s_idx, a_idx] = reward(state, action)
            next_season = season_transition[season]
            soil_probs = soil_transition(soil, action)
            rain_probs = rainfall_transition[rain]

            for ns, ps in soil_probs.items():
                for nr, pr in rain_probs.items():
                    next_state = (next_season, ns, nr)
                    next_idx = state_to_idx[next_state]
                    P[s_idx, a_idx, next_idx] += ps * pr

    return P, R

# ----------------------------
# Policy Iteration
# ----------------------------

def policy_iteration(P, R):
    policy = np.zeros(n_states, dtype=int)
    V = np.zeros(n_states)

    while True:
        for _ in range(100):
            for s in range(n_states):
                a = policy[s]
                V[s] = R[s, a] + gamma * np.sum(P[s, a] * V)

        stable = True
        for s in range(n_states):
            q_vals = [
                R[s, a] + gamma * np.sum(P[s, a] * V)
                for a in range(n_actions)
            ]
            best = np.argmax(q_vals)
            if best != policy[s]:
                policy[s] = best
                stable = False

        if stable:
            break

    return policy, V

# ----------------------------
# Simulation
# ----------------------------

def sample_next(prob_dict):
    return random.choices(list(prob_dict.keys()),
                          weights=list(prob_dict.values()))[0]

def simulate(policy=None):
    state = (init_season, init_soil, init_rain)
    total_reward = 0
    rewards = []

    for _ in range(episodes):
        s_idx = state_to_idx[state]

        if policy is None:
            action = random.choice(actions)
        else:
            action = actions[policy[s_idx]]

        r = reward(state, action)
        total_reward += r
        rewards.append(total_reward)

        next_season = season_transition[state[0]]
        next_soil = sample_next(soil_transition(state[1], action))
        next_rain = sample_next(rainfall_transition[state[2]])

        state = (next_season, next_soil, next_rain)

    return rewards

# ----------------------------
# Run App
# ----------------------------

if st.button("Run Simulation"):

    P, R = build_model()
    optimal_policy, V = policy_iteration(P, R)

    rl_rewards = simulate(optimal_policy)
    random_rewards = simulate(None)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Optimal Policy Recommendation")
        init_state = (init_season, init_soil, init_rain)
        idx = state_to_idx[init_state]
        st.success(actions[optimal_policy[idx]])
        st.write("Expected Value:", round(V[idx], 2))

    with col2:
        st.subheader("Cumulative Reward Comparison")

        fig = plt.figure()
        plt.plot(rl_rewards)
        plt.plot(random_rewards)
        plt.xlabel("Season")
        plt.ylabel("Cumulative Reward")
        plt.legend(["RL Policy", "Random Policy"])
        st.pyplot(fig)

    df = pd.DataFrame({
        "Season": range(1, episodes + 1),
        "RL Reward": rl_rewards,
        "Random Reward": random_rewards
    })

    st.subheader("Simulation Data")
    st.dataframe(df)
