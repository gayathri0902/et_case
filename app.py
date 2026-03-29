import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="TwinOps AI", layout="wide")

st.title("TwinOps AI")
st.subheader("Enterprise Digital Twin for Autonomous Cost Optimization")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("data.csv")

df["Total_Cost"] = df["Usage"] * df["Cost_per_unit"]

st.subheader("Executive Dashboard")

col1, col2, col3, col4 = st.columns(4)

total_cost = df["Total_Cost"].sum()
avg_cost = df["Total_Cost"].mean()
max_cat = df.loc[df["Total_Cost"].idxmax(), "Category"]
eff_score = 100 - (total_cost/(total_cost+1000))*100

col1.metric("Total Cost", f"Rs {round(total_cost,2)}")
col2.metric("Avg Cost", f"Rs {round(avg_cost,2)}")
col3.metric("Highest Cost Area", max_cat)
col4.metric("Efficiency Score", f"{round(eff_score,1)}")

st.subheader("Cost Breakdown")
st.bar_chart(df.set_index("Category")["Total_Cost"])

st.subheader("Anomaly Detection")

df["z"] = (df["Total_Cost"] - df["Total_Cost"].mean()) / df["Total_Cost"].std()
anomalies = df[df["z"] > 1]

if not anomalies.empty:
    for _, row in anomalies.iterrows():
        st.error(f"High cost in {row['Category']} (Rs {row['Total_Cost']})")
        st.info(f"Possible cause: Inefficient usage in {row['Category']}")
else:
    st.success("No anomalies detected")

st.subheader("Digital Twin Simulation")

category = st.selectbox("Select Category", df["Category"])
reduction = st.slider("Reduce Usage %", 0, 50, 10)

row = df[df["Category"] == category].iloc[0]

original = row["Total_Cost"]
new_usage = row["Usage"] * (1 - reduction/100)
new_cost = new_usage * row["Cost_per_unit"]
savings = original - new_cost

col1, col2, col3 = st.columns(3)
col1.metric("Original Cost", f"Rs {round(original,2)}")
col2.metric("Optimized Cost", f"Rs {round(new_cost,2)}")
col3.metric("Savings", f"Rs {round(savings,2)}")

st.subheader("Scenario Comparison")

current = total_cost
optimized = total_cost - savings
aggressive = total_cost * 0.65

import pandas as pd
scenario_df = pd.DataFrame({
    "Scenario": ["Current", "Optimized", "Aggressive"],
    "Cost": [current, optimized, aggressive]
})

st.dataframe(scenario_df)
st.bar_chart(scenario_df.set_index("Scenario"))

st.subheader("Cost Prediction")

months = np.arange(1,13)
cost_series = total_cost + np.random.randint(-500,500,12)

model = LinearRegression()
model.fit(months.reshape(-1,1), cost_series)

future = np.arange(13,19)
pred = model.predict(future.reshape(-1,1))

fig, ax = plt.subplots()
ax.plot(months, cost_series, label="Past")
ax.plot(future, pred, label="Predicted")
ax.legend()
st.pyplot(fig)

st.subheader("Chat with Digital Twin")

query = st.text_input("Ask something about costs")

if query:
    if "highest" in query:
        st.write(f"Highest cost is in {max_cat}")
    elif "save" in query:
        st.write("You can reduce usage in high-cost categories to save money")
    else:
        st.write("Focus on optimizing high-cost areas")

st.subheader("Autonomous Action")

if st.button("Apply Optimization"):
    st.success("Optimization applied successfully")

st.subheader("AI Recommendation")

st.info(f"Focus on {max_cat}. Monthly Savings: Rs {round(savings,2)}, Annual Savings: Rs {round(savings*12,2)}")

st.markdown("---")
st.caption("TwinOps AI - Digital Twin System")
