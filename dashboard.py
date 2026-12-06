import sqlite3
import pandas as pd
import plotly.express as px
import streamlit as st
from logger import DB_FILE, init_db
from router import route_and_execute

st.set_page_config(
    page_title="LLM Cost Autopilot — Audit & Savings Dashboard",
    layout="wide"
)

init_db()

def load_audit_data() -> pd.DataFrame:
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query("SELECT * FROM request_logs ORDER BY timestamp ASC", conn)
    conn.close()
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["date"] = df["timestamp"].dt.date
        df["week"] = df["timestamp"].dt.to_period("W").apply(lambda r: str(r.start_time.date()))
    return df

# --- Sidebar: Live Router Testing ---
st.sidebar.header("Live Router Console")
test_prompt = st.sidebar.text_area(
    "Send a prompt through the router:",
    placeholder="e.g., Extract name and role in JSON: Aishi is an EIE undergrad at NIT Agartala."
)
auto_esc = st.sidebar.checkbox("Enable Real-Time Auto-Escalation", value=False)
if st.sidebar.button("Route & Execute", type="primary"):
    if test_prompt.strip():
        with st.spinner("Routing request & verifying quality..."):
            output = route_and_execute(test_prompt.strip(), auto_escalate=auto_esc, wait_for_async=True)
        if output:
            st.sidebar.success("Logged to router_audit.db!")
            st.sidebar.markdown("**Model Response:**")
            st.sidebar.write(output)
        else:
            st.sidebar.error("Request failed due to network timeout.")

# --- Main Dashboard Header ---
st.title("LLM Cost Autopilot — Telemetry & Cost Savings Dashboard")
st.caption("Real-time cost tracking, model routing distribution, quality verification scores, and escalation telemetry.")

df = load_audit_data()

if df.empty:
    st.warning("No requests logged in `router_audit.db` yet. Run `python router.py` or use the sidebar console to send your first request.")
    st.stop()

# --- Headline "Money Shot" Metrics ---
total_actual = df["actual_cost"].sum()
total_gpt4o = df["gpt4o_cost"].sum()
total_saved = max(0.0, total_gpt4o - total_actual)
reduction_pct = ((total_gpt4o - total_actual) / total_gpt4o * 100) if total_gpt4o > 0 else 0.0
avg_latency = df["latency"].mean()
escalation_rate = (df["escalated"].sum() / len(df)) * 100

st.markdown(f"""
<div style="background-color:#0e1117; border:2px solid #00c853; border-radius:12px; padding:22px; margin-bottom:20px; text-align:center;">
    <h3 style="margin:0; color:#a3b1c6; font-weight:500;">HEADLINE COST REDUCTION VS. GPT-4o ($2.50 / $10.00 per 1M tokens)</h3>
    <h1 style="margin:8px 0; font-size:3.2rem; color:#00e676;">{reduction_pct:.1f}% Cost Reduction</h1>
    <p style="margin:0; font-size:1.2rem; color:#ffffff;">
        You spent <b>${total_actual:.6f}</b> instead of <b>${total_gpt4o:.6f}</b> — <b>You saved ${total_saved:.6f}</b> across {len(df)} requests
    </p>
</div>
""", unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Requests Routed", f"{len(df)}")
m2.metric("Actual Router Spend", f"${total_actual:.6f}")
m3.metric("GPT-4o Baseline Spend", f"${total_gpt4o:.6f}", delta=f"-${total_saved:.6f} saved", delta_color="normal")
m4.metric("Avg Latency / Escalation Rate", f"{avg_latency:.2f}s", delta=f"{escalation_rate:.1f}% escalated", delta_color="off")

st.divider()

# --- Row 1: Spend Comparison + Routing Distribution ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("Spend Comparison: Router vs. GPT-4o Baseline")
    granularity = st.radio("Group spend by:", ["Daily", "Weekly"], horizontal=True)
    group_col = "date" if granularity == "Daily" else "week"

    spend_df = df.groupby(group_col, as_index=False)[["actual_cost", "gpt4o_cost"]].sum()
    spend_melted = spend_df.melt(
        id_vars=[group_col],
        value_vars=["actual_cost", "gpt4o_cost"],
        var_name="System",
        value_name="Cost ($)"
    )
    spend_melted["System"] = spend_melted["System"].replace({
        "actual_cost": "LLM Cost Autopilot (Actual)",
        "gpt4o_cost": "All-GPT-4o Baseline"
    })
    fig_spend = px.bar(
        spend_melted,
        x=group_col,
        y="Cost ($)",
        color="System",
        barmode="group",
        color_discrete_map={
            "LLM Cost Autopilot (Actual)": "#00e676",
            "All-GPT-4o Baseline": "#ff5252"
        }
    )
    st.plotly_chart(fig_spend, width="stretch")

with col2:
    st.subheader("Routing Distribution by Model")
    model_counts = df["routed_model"].value_counts().reset_index()
    model_counts.columns = ["Model", "Requests"]
    fig_pie = px.pie(
        model_counts,
        names="Model",
        values="Requests",
        hole=0.4
    )
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(fig_pie, width="stretch")

# --- Row 2: Quality Score Distribution + Escalation Rate Over Time ---
col3, col4 = st.columns(2)

with col3:
    st.subheader("Quality Score Distribution (Verifier 1–5 Scale)")
    scored_df = df.dropna(subset=["quality_score"]).copy()
    if scored_df.empty:
        st.info("No quality scores recorded yet.")
    else:
        scored_df["quality_score"] = scored_df["quality_score"].astype(int)
        q_counts = scored_df["quality_score"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0).reset_index()
        q_counts.columns = ["Quality Score", "Count"]
        fig_qual = px.bar(
            q_counts,
            x="Quality Score",
            y="Count",
            color="Quality Score",
            color_continuous_scale=["#ff5252", "#ffab40", "#00e676"]
        )
        fig_qual.update_xaxes(type="category")
        st.plotly_chart(fig_qual, width="stretch")

with col4:
    st.subheader("Escalation Rate Over Time (%)")
    esc_df = df.groupby("date", as_index=False).agg(
        total_requests=("id", "count"),
        escalated_count=("escalated", "sum")
    )
    esc_df["escalation_rate_pct"] = (esc_df["escalated_count"] / esc_df["total_requests"]) * 100
    fig_esc = px.line(
        esc_df,
        x="date",
        y="escalation_rate_pct",
        markers=True,
        labels={"date": "Date", "escalation_rate_pct": "Escalation Rate (%)"}
    )
    fig_esc.update_yaxes(range=[0, 105])
    st.plotly_chart(fig_esc, width="stretch")

# --- Full Audit Trail Table ---
st.divider()
st.subheader("Database Audit Trail (`router_audit.db`)")
display_cols = [
    "id", "timestamp", "prompt_hash", "complexity_tier", "routed_model",
    "actual_cost", "gpt4o_cost", "latency", "quality_score", "escalated"
]
st.dataframe(df[display_cols].sort_values(by="id", ascending=False), width="stretch")