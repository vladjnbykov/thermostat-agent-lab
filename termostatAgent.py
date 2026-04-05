import math
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Thermostat Agent Lab", layout="wide")


@dataclass
class EnvironmentConfig:
    initial_room_temp: float
    target_temp: float
    outside_base_temp: float
    outside_amplitude: float
    heater_power: float
    insulation: float
    internal_gain: float
    time_step_minutes: int
    n_steps: int
    comfort_weight: float
    energy_weight: float
    switch_weight: float
    on_below: float
    off_above: float
    use_trend: bool
    trend_margin: float


@dataclass
class AgentMemory:
    heater_on: bool = False
    previous_temp: Optional[float] = None
    switches: int = 0


def outside_temperature(step: int, config: EnvironmentConfig) -> float:
    """Simulate a simple day/night outside temperature cycle."""
    cycle = 2 * math.pi * step / max(config.n_steps, 1)
    return config.outside_base_temp + config.outside_amplitude * math.sin(cycle)


def simple_reflex_agent(state: Dict, memory: AgentMemory) -> Tuple[bool, AgentMemory]:
    """Turn heat on whenever room temp is below target, otherwise off."""
    heater_on = state["room_temp"] < state["target_temp"]
    if heater_on != memory.heater_on:
        memory.switches += 1
    memory.heater_on = heater_on
    memory.previous_temp = state["room_temp"]
    return heater_on, memory


def model_based_agent(state: Dict, memory: AgentMemory) -> Tuple[bool, AgentMemory]:
    """Use hysteresis so the heater does not switch too often."""
    lower = state["target_temp"] - 0.4
    upper = state["target_temp"] + 0.4

    heater_on = memory.heater_on
    if state["room_temp"] < lower:
        heater_on = True
    elif state["room_temp"] > upper:
        heater_on = False

    if heater_on != memory.heater_on:
        memory.switches += 1
    memory.heater_on = heater_on
    memory.previous_temp = state["room_temp"]
    return heater_on, memory


def utility_based_agent(state: Dict, memory: AgentMemory) -> Tuple[bool, AgentMemory]:
    """Balance comfort, energy, and switching with a one-step look-ahead."""
    room_temp = state["room_temp"]
    target = state["target_temp"]
    outside_temp = state["outside_temp"]
    insulation = state["insulation"]
    heater_power = state["heater_power"]

    comfort_weight = state["comfort_weight"]
    energy_weight = state["energy_weight"]
    switch_weight = state["switch_weight"]

    # Predict next temperature if heater stays off vs turns on
    drift = (outside_temp - room_temp) * insulation
    next_temp_off = room_temp + drift
    next_temp_on = room_temp + drift + heater_power

    # Squared error makes large discomfort much more expensive
    comfort_cost_off = comfort_weight * ((target - next_temp_off) ** 2)
    comfort_cost_on = comfort_weight * ((target - next_temp_on) ** 2)

    # Energy cost depends on heater power
    energy_cost_off = 0.0
    energy_cost_on = energy_weight * heater_power

    # Penalize switching to reduce chatter
    switch_cost_off = switch_weight if memory.heater_on else 0.0
    switch_cost_on = switch_weight if not memory.heater_on else 0.0

    total_cost_off = comfort_cost_off + energy_cost_off + switch_cost_off
    total_cost_on = comfort_cost_on + energy_cost_on + switch_cost_on

    if room_temp < target - 2.0:
        heater_on = True
    elif room_temp > target + 2.0:
        heater_on = False
    else:
        heater_on = total_cost_on < total_cost_off

    if heater_on != memory.heater_on:
        memory.switches += 1

    memory.heater_on = heater_on
    memory.previous_temp = room_temp
    return heater_on, memory


def student_agent_template(state: Dict, memory: AgentMemory) -> Tuple[bool, AgentMemory]:
    """
    Student-configurable agent controlled by sliders in the UI.
    """
    room_temp = state["room_temp"]
    prev_temp = memory.previous_temp

    heater_on = memory.heater_on

    # Hysteresis logic from student settings
    if room_temp < state["on_below"]:
        heater_on = True
    elif room_temp > state["off_above"]:
        heater_on = False

    # Optional trend logic
    if state["use_trend"] and prev_temp is not None:
        if room_temp < state["target_temp"] and room_temp < prev_temp - state["trend_margin"]:
            heater_on = True

    if heater_on != memory.heater_on:
        memory.switches += 1

    memory.heater_on = heater_on
    memory.previous_temp = room_temp
    return heater_on, memory


def simulate(agent_name: str, config: EnvironmentConfig) -> Tuple[pd.DataFrame, Dict]:
    agents = {
        "Simple Reflex": simple_reflex_agent,
        "Model-Based": model_based_agent,
        "Utility-Based": utility_based_agent,
        "Student Agent": student_agent_template,
    }
    agent_fn = agents[agent_name]

    room_temp = config.initial_room_temp
    memory = AgentMemory()
    rows: List[Dict] = []

    for step in range(config.n_steps):
        out_temp = outside_temperature(step, config)
        state = {
            "step": step,
            "room_temp": room_temp,
            "target_temp": config.target_temp,
            "outside_temp": out_temp,
            "heater_power": config.heater_power,
            "insulation": config.insulation,
            "comfort_weight": config.comfort_weight,
            "energy_weight": config.energy_weight,
            "switch_weight": config.switch_weight,

            "on_below": config.on_below,
            "off_above": config.off_above,
            "use_trend": config.use_trend,
            "trend_margin": config.trend_margin,
        }

        heater_on, memory = agent_fn(state, memory)

        heat_gain = config.heater_power if heater_on else 0.0
        heat_loss = (out_temp - room_temp) * config.insulation
        room_temp = room_temp + heat_gain + heat_loss + config.internal_gain

        comfort_error = abs(config.target_temp - room_temp)
        energy_use = config.heater_power if heater_on else 0
        switching_cost = 1 if len(rows) > 0 and rows[-1]["heater_on"] != heater_on else 0
        total_cost = (
            config.comfort_weight * comfort_error
            + config.energy_weight * energy_use
            + config.switch_weight * switching_cost
        )

        rows.append(
            {
                "step": step,
                "time_hours": step * config.time_step_minutes / 60,
                "outside_temp": out_temp,
                "room_temp": room_temp,
                "target_temp": config.target_temp,
                "heater_on": heater_on,
                "comfort_error": comfort_error,
                "energy_use": energy_use,
                "switching_cost": switching_cost,
                "total_cost": total_cost,
            }
        )

    df = pd.DataFrame(rows)
    metrics = {
        "avg_comfort_error": round(df["comfort_error"].mean(), 3),
        "energy_used": round(df["energy_use"].sum(), 2),
        "switches": int(memory.switches),
        "total_cost": round(df["total_cost"].sum(), 2),
    }
    return df, metrics


def plot_temperature(df: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df["time_hours"], df["room_temp"], label="Room temperature")
    ax.plot(df["time_hours"], df["outside_temp"], label="Outside temperature")
    ax.plot(df["time_hours"], df["target_temp"], linestyle="--", label="Target temperature")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig


def plot_heater(df: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.step(df["time_hours"], df["heater_on"].astype(int), where="post")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Heater")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Off", "On"])
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return fig


st.title("Thermostat Agent Lab")
st.write(
    "Explore how different agent types control room temperature. "
    "Compare simple reflex behavior, model-based hysteresis, utility-based trade-offs, "
    "and your own custom student agent."
)

st.info(
    "Goal: keep the room close to the target temperature while balancing comfort, "
    "energy use, and unnecessary heater switching."
)

with st.expander("How to use this lab"):
    st.markdown(
        """
        ### Suggested workflow
        1. Start by comparing **Simple Reflex** and **Model-Based** agents.
        2. Observe the temperature curve, heater switching, and performance summary.
        3. Add the **Utility-Based** agent and see how optimization changes behavior.
        4. Try the **Student Agent** and adjust its sliders in the sidebar.
        5. Compare which agent gives the best balance between:
           - comfort
           - energy use
           - switching frequency

        ### Main idea
        Different agents are not "better" in every situation.  
        They are better or worse depending on **what they optimize**.
        """
    )

with st.expander("What the controls mean"):
    st.markdown(
        """
        ### Environment parameters

        - **Initial room temperature**  
          Starting temperature inside the room.

        - **Target temperature**  
          The temperature the agent tries to maintain.

        - **Average outside temperature**  
          The average weather outside over the simulation.

        - **Outside temperature variation**  
          How much the outside temperature changes over time.

        - **Heater power**  
          How strongly the heater warms the room when it is on.

        - **Heat exchange / insulation factor**  
          How quickly the room temperature moves toward the outside temperature.  
          Higher value = poorer insulation / faster heat loss.

        - **Internal heat gain per step**  
          Extra heat from people, devices, sunlight, or appliances.

        - **Simulation steps**  
          How long the simulation runs.

        ### Cost weights

        - **Comfort weight**  
          How strongly the system cares about staying close to the target temperature.

        - **Energy weight**  
          How strongly the system penalizes heater use.

        - **Switching weight**  
          How strongly the system penalizes turning the heater on and off frequently.

        ### Student Agent Builder

        - **Turn ON below**  
          If room temperature drops below this value, the student agent may turn heating on.

        - **Turn OFF above**  
          If room temperature rises above this value, the student agent may turn heating off.

        - **Use temperature trend**  
          Lets the student agent look at whether temperature is rising or falling.

        - **Trend sensitivity**  
          Controls how strongly the agent reacts to recent temperature changes.
        """
    )

with st.expander("What the agents do"):
    st.markdown(
        """
        ### Simple Reflex Agent
        Uses a very simple rule:
        - if room temperature is below the target → heater on
        - otherwise → heater off

        **Strength:** simple and reactive  
        **Weakness:** may switch on/off too often

        ### Model-Based Agent
        Uses a small amount of memory through **hysteresis**, 2 temperature thresholds:
        - turns on below a lower threshold
        - turns off above an upper threshold

        **Strength:** reduces unnecessary switching  
        **Weakness:** may allow slightly larger deviations from the target

        ### Utility-Based Agent
        Estimates the next step and compares:
        - comfort
        - energy use
        - switching cost

        **Strength:** balances trade-offs  
        **Weakness:** depends heavily on how the utility function is designed

        ### Student Agent
        A custom agent controlled by sliders.
        Students can use it to build:
        - a reflex-like agent
        - a hysteresis/model-based agent
        - a trend-aware agent
        """
    )

with st.expander("How to interpret the results"):
    st.markdown(
        """
        ### Performance metrics

        - **Avg comfort error**  
          Average distance from the target temperature. Lower is better.

        - **Energy used**  
          Total heating effort over the simulation. Lower is usually better.

        - **Switches**  
          How often the heater changed state. Lower usually means smoother control.

        - **Total cost**  
          Combined score based on comfort, energy, and switching. Lower is better.

        ### Important note
        There is not always one universally best agent.  
        The result depends on:
        - the environment
        - the chosen weights
        - what the agent is optimizing
        """
    )

with st.expander("Student challenges"):
    st.markdown(
        """
        ### Challenge 1
        Create a **Student Agent** that performs better than **Simple Reflex**
        on at least **two** of these metrics:
        - lower comfort error
        - lower energy use
        - fewer switches
        - lower total cost

        ### Challenge 2
        Try to make your Student Agent behave like a **Model-Based Agent**
        using only the custom sliders.

        ### Challenge 3
        Increase the energy weight and design an agent that saves energy
        **without letting the room become too cold**.

        ### Reflection questions
        - Which agent is best when comfort matters most?
        - Which agent is best when energy is expensive?
        - Why can a utility-based agent fail if the cost function is badly designed?
        """
    )

with st.sidebar:
    st.header("Environment")
    initial_room_temp = st.slider("Initial room temperature (°C)", 5.0, 30.0, 16.0, 0.5)
    target_temp = st.slider(
        "Target temperature (°C)", 
        16.0, 25.0, 20.0, 0.5,
        help="The desired room temperature the agent tries to maintain."
    )

    outside_base_temp = st.slider("Average outside temperature (°C)", -10.0, 25.0, 5.0, 0.5)
    outside_amplitude = st.slider("Outside temperature variation", 0.0, 15.0, 7.0, 0.5)
    heater_power = st.slider("Heater power", 0.1, 3.0, 1.2, 0.1)
    insulation = st.slider(
        "Heat exchange / insulation factor",
        0.01, 0.30, 0.08, 0.01,
        help="Higher values mean the room loses heat faster to the outside."
    )

    internal_gain = st.slider("Internal heat gain per step", -0.2, 0.5, 0.0, 0.05)
    n_steps = st.slider("Simulation steps", 24, 240, 96, 12)

    st.header("Cost weights")
    comfort_weight = st.slider("Comfort weight", 0.1, 5.0, 1.0, 0.1)
    energy_weight = st.slider("Energy weight", 0.0, 5.0, 0.4, 0.1)
    switch_weight = st.slider("Switching weight", 0.0, 5.0, 0.2, 0.1)


    st.header("Student Agent Builder")
    on_below = st.slider("Turn ON below (°C)", 15.0, 25.0, 19.5, 0.1)
    off_above = st.slider("Turn OFF above (°C)", 15.0, 25.0, 20.5, 0.1)

    use_trend = st.checkbox("Use temperature trend", value=False)
    trend_margin = st.slider("Trend sensitivity", 0.0, 1.0, 0.2, 0.05)

config = EnvironmentConfig(
    initial_room_temp=initial_room_temp,
    target_temp=target_temp,
    outside_base_temp=outside_base_temp,
    outside_amplitude=outside_amplitude,
    heater_power=heater_power,
    insulation=insulation,
    internal_gain=internal_gain,
    time_step_minutes=15,
    n_steps=n_steps,
    comfort_weight=comfort_weight,
    energy_weight=energy_weight,
    switch_weight=switch_weight,
    on_below=on_below,
    off_above=off_above,
    use_trend=use_trend,
    trend_margin=trend_margin,
)

agent_options = ["Simple Reflex", "Model-Based", "Utility-Based", "Student Agent"]
selected_agents = st.multiselect(
    "Choose one or more agents to compare",
    options=agent_options,
    default=["Simple Reflex", "Model-Based"],
)

if not selected_agents:
    st.info("Select at least one agent to run the simulation.")
    st.stop()

results = {}
for agent_name in selected_agents:
    df, metrics = simulate(agent_name, config)
    results[agent_name] = (df, metrics)

st.subheader("Performance summary")
summary_rows = []
for agent_name, (_, metrics) in results.items():
    summary_rows.append({"agent": agent_name, **metrics})
summary_df = pd.DataFrame(summary_rows)
st.dataframe(summary_df, width="stretch")

for agent_name, (df, metrics) in results.items():
    st.markdown(f"### {agent_name}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg comfort error", metrics["avg_comfort_error"])
    c2.metric("Energy used", metrics["energy_used"])
    c3.metric("Switches", metrics["switches"])
    c4.metric("Total cost", metrics["total_cost"])

    col1, col2 = st.columns([2, 1])
    with col1:
        st.pyplot(plot_temperature(df, f"Temperature profile - {agent_name}"))
    with col2:
        st.pyplot(plot_heater(df, f"Heater state - {agent_name}"))

with st.expander("Student challenges"):
    st.markdown(
        """
        ### 🎯 Your goal
        Use the **Student Agent Builder** (sliders in the sidebar) to design your own agent.

        Try to understand how different design choices affect:
        - comfort (temperature stability)
        - energy use
        - switching behavior

        ---
        ### 🧪 Challenge 1 — Build a better reflex agent
        Create a Student Agent that behaves like a **Simple Reflex Agent**:
        - turn ON below target
        - turn OFF above target

        👉 Then improve it so it switches **less often**.

        ---
        ### 🧪 Challenge 2 — Recreate a Model-Based Agent
        Use:
        - different ON/OFF thresholds

        👉 Try to reproduce **hysteresis behavior**:
        - fewer switches
        - stable temperature

        ---
        ### 🧪 Challenge 3 — Beat the baseline
        Make your Student Agent perform better than **Simple Reflex** on at least TWO:
        - lower comfort error
        - fewer switches
        - lower total cost

        ---
        ### 🧪 Challenge 4 — Energy vs comfort trade-off
        Increase **energy weight**.

        👉 Design an agent that:
        - saves energy
        - but does NOT let the room become too cold

        ---
        ### 💡 Reflection questions
        - Which agent works best when comfort is most important?
        - Which works best when energy is expensive?
        - Why is there no single "best" agent?
        """
    )

with st.expander("Deployment notes"):
    st.code(
        """
        streamlit run thermostat_agent_lab_app.py
        """,
        language="bash",
    )
    st.write(
        "For Heroku deployment you would typically add a Procfile, requirements.txt, and setup files."
    )
