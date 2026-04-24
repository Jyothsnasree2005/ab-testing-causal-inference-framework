import os
import sys
import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from core.stats_engine import (
    compute_sample_size,
    srm_check,
    frequentist_binary_test,
    fisher_test,
    multiple_testing_correction,
    bayesian_ab,
    apply_cuped,
    continuous_metric_tests,
    run_did,
    propensity_score_matching,
    decision_engine,
)

LOG_FILE = "experiment_log.csv"

st.set_page_config(
    page_title="Experimentation Intelligence Platform",
    page_icon="🧪",
    layout="wide"
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; }
    .hero {
        padding: 24px;
        border-radius: 20px;
        background: linear-gradient(135deg, #f5f3ff, #eff6ff);
        border: 1px solid #e5e7eb;
        margin-bottom: 20px;
    }
    .hero-title { font-size: 40px; font-weight: 800; color: #111827; }
    .hero-subtitle { color: #4b5563; font-size: 18px; }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="hero">
        <div class="hero-title">🧪 Experimentation Intelligence Platform</div>
        <div class="hero-subtitle">A/B Testing • Bayesian Inference • Causal Impact • Decision Engine</div>
    </div>
    """,
    unsafe_allow_html=True
)


def save_experiment(result):
    df = pd.DataFrame([result])
    if os.path.exists(LOG_FILE):
        df.to_csv(LOG_FILE, mode="a", header=False, index=False)
    else:
        df.to_csv(LOG_FILE, index=False)


st.sidebar.header("⚙️ Experiment Design")
experiment_name = st.sidebar.text_input("Experiment Name", "checkout_ui_test")
primary_metric = st.sidebar.text_input("Primary Metric", "converted")
baseline = st.sidebar.number_input("Baseline Conversion", min_value=0.001, max_value=1.0, value=0.10)
mde = st.sidebar.number_input("MDE Absolute", min_value=0.001, max_value=1.0, value=0.02)
alpha = st.sidebar.number_input("Alpha", min_value=0.001, max_value=0.5, value=0.05)
power = st.sidebar.number_input("Power", min_value=0.5, max_value=0.99, value=0.80)

sample_needed = compute_sample_size(baseline, mde, alpha, power)
st.sidebar.success(f"Required sample size per group: {sample_needed}")

uploaded_file = st.file_uploader("📁 Upload experiment CSV")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 A/B Testing",
    "🧠 Bayesian",
    "📈 Causal Impact",
    "🧩 Segments",
    "📜 History",
    "🚀 Deployment"
])

if uploaded_file:
    data = pd.read_csv(uploaded_file)

    if "converted" not in data.columns:
        st.error("❌ Required column missing: converted")
        st.stop()

    with tab1:
        st.header("📊 Frequentist A/B Testing")
        st.dataframe(data.head())

        if "day" in data.columns and "variant" in data.columns:
            daily = data.groupby(["day", "variant"])["converted"].mean().reset_index()
            fig_time = px.line(daily, x="day", y="converted", color="variant", markers=True,
                               title="Novelty Effect / Conversion Over Time")
            st.plotly_chart(fig_time, use_container_width=True)

        if "variant" in data.columns:
            results = frequentist_binary_test(data)
            A, B = results["A"], results["B"]
            p, cr_A, cr_B, lift = results["p_value"], results["cr_A"], results["cr_B"], results["lift"]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Conversion A", f"{cr_A:.2%}")
            c2.metric("Conversion B", f"{cr_B:.2%}")
            c3.metric("Lift", f"{lift:.2f}%")
            c4.metric("p-value", round(p, 5))

            st.subheader("Confidence Intervals")
            st.write("95% CI A:", tuple(round(x, 4) for x in results["ci_A"]))
            st.write("95% CI B:", tuple(round(x, 4) for x in results["ci_B"]))

            fig = px.bar(x=["Control A", "Variant B"], y=[cr_A, cr_B],
                         text=[f"{cr_A:.2%}", f"{cr_B:.2%}"], title="Conversion Rate Comparison")
            fig.update_traces(textposition="outside")
            fig.update_layout(yaxis_title="Conversion Rate", xaxis_title="Variant")
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("SRM Check")
            srm_p = srm_check(len(A), len(B))
            st.write("SRM p-value:", round(srm_p, 5))
            if srm_p < 0.05:
                st.error("⚠️ Sample Ratio Mismatch detected.")
            else:
                st.success("✅ No SRM issue detected.")

            st.subheader("Fisher Exact Test")
            fisher_p = fisher_test(A, B)
            st.write("Fisher Exact p-value:", round(fisher_p, 5))

            st.subheader("Multiple Testing Correction")
            p_values = [p, fisher_p, min(p * 1.2, 1.0)]
            bonf, fdr = multiple_testing_correction(p_values)
            correction_df = pd.DataFrame({
                "Metric/Test": ["Primary z-test", "Fisher Exact", "Secondary Metric Demo"],
                "Original p-value": p_values,
                "Bonferroni": bonf,
                "Benjamini-Hochberg FDR": fdr
            })
            st.dataframe(correction_df)

            st.subheader("Continuous Metric Testing")
            continuous = continuous_metric_tests(data)
            if continuous is not None:
                t_p, mw_p = continuous
                d1, d2 = st.columns(2)
                d1.metric("Welch t-test p-value", round(t_p, 5))
                d2.metric("Mann-Whitney p-value", round(mw_p, 5))
            else:
                st.info("No revenue column found.")

            st.subheader("CUPED Variance Reduction")
            cuped_result = apply_cuped(data)
            if cuped_result:
                _, reduction = cuped_result
                st.success(f"CUPED variance reduction: {round(reduction, 2)}%")
            else:
                st.info("No pre_metric column found. CUPED skipped.")
        else:
            st.warning("No variant column found. A/B testing skipped.")

    with tab2:
        st.header("🧠 Bayesian A/B Testing")
        if "variant" in data.columns:
            results = frequentist_binary_test(data)
            A, B = results["A"], results["B"]
            p, lift = results["p_value"], results["lift"]
            prob, expected_loss, samples_A, samples_B, ci_A, ci_B = bayesian_ab(A, B)

            b1, b2, b3 = st.columns(3)
            b1.metric("P(B > A)", f"{prob:.2%}")
            b2.metric("Expected Loss", round(expected_loss, 5))
            b3.metric("Confidence", "High" if prob > 0.95 else "Low")

            st.write("Credible Interval A:", tuple(round(x, 4) for x in ci_A))
            st.write("Credible Interval B:", tuple(round(x, 4) for x in ci_B))

            fig_post = go.Figure()
            fig_post.add_trace(go.Histogram(x=samples_A, name="A", opacity=0.6))
            fig_post.add_trace(go.Histogram(x=samples_B, name="B", opacity=0.6))
            fig_post.update_layout(barmode="overlay", title="Posterior Distributions",
                                   xaxis_title="Conversion Rate", yaxis_title="Frequency")
            st.plotly_chart(fig_post, use_container_width=True)

            if "day" in data.columns:
                st.subheader("Sequential Bayesian Monitoring")
                seq_rows = []
                for day in sorted(data["day"].unique()):
                    temp = data[data["day"] <= day]
                    A_t = temp[temp["variant"] == "A"]["converted"]
                    B_t = temp[temp["variant"] == "B"]["converted"]
                    if len(A_t) > 10 and len(B_t) > 10:
                        prob_t, _, _, _, _, _ = bayesian_ab(A_t, B_t, samples=3000)
                        seq_rows.append({"day": day, "P(B>A)": prob_t})
                if seq_rows:
                    seq_df = pd.DataFrame(seq_rows)
                    fig_seq = px.line(seq_df, x="day", y="P(B>A)", markers=True)
                    fig_seq.add_hline(y=0.95, line_dash="dash")
                    st.plotly_chart(fig_seq, use_container_width=True)

            srm_p = srm_check(len(A), len(B))
            decision, reason = decision_engine(p, prob, srm_p, lift)
            st.header("Automated Decision Engine")
            st.subheader(decision)
            st.write(reason)
            st.json({"p_value": round(p, 5), "P(B>A)": round(prob, 4),
                     "expected_loss": round(expected_loss, 5), "SRM p-value": round(srm_p, 5),
                     "lift_%": round(lift, 2)})

            if st.button("💾 Save Experiment"):
                result = {
                    "timestamp": datetime.datetime.now(),
                    "experiment_name": experiment_name,
                    "primary_metric": primary_metric,
                    "decision": decision,
                    "reason": reason,
                    "cr_A": results["cr_A"],
                    "cr_B": results["cr_B"],
                    "lift_%": lift,
                    "p_value": p,
                    "bayesian_prob_B_superior": prob,
                    "expected_loss": expected_loss,
                    "srm_p": srm_p,
                    "sample_A": len(A),
                    "sample_B": len(B)
                }
                save_experiment(result)
                st.success("✅ Experiment saved.")
        else:
            st.warning("No variant column found. Bayesian A/B skipped.")

    with tab3:
        st.header("📈 Causal Inference")
        if all(col in data.columns for col in ["group", "period", "converted"]):
            st.subheader("Difference-in-Differences")
            did = run_did(data)
            d1, d2 = st.columns(2)
            d1.metric("DiD Effect", round(did, 4))
            d2.metric("Effect in % Points", f"{did * 100:.2f}%")
            did_summary = data.groupby(["group", "period"])["converted"].mean().reset_index()
            fig_did = px.bar(did_summary, x="period", y="converted", color="group", barmode="group",
                             title="Before vs After: Treatment vs Control")
            st.plotly_chart(fig_did, use_container_width=True)
            if "day" in data.columns:
                event_df = data.groupby(["day", "group"])["converted"].mean().reset_index()
                fig_event = px.line(event_df, x="day", y="converted", color="group", markers=True,
                                    title="Event Study / Parallel Trends Check")
                st.plotly_chart(fig_event, use_container_width=True)
        else:
            st.info("Need group, period, converted columns for DiD.")

        st.subheader("Propensity Score Matching")
        psm_effect = propensity_score_matching(data)
        if psm_effect is not None:
            st.metric("Matched Treatment Effect", round(psm_effect, 4))
        else:
            st.info("Need treated, converted, and cov_* columns for PSM.")

        st.subheader("Synthetic Control")
        required_synth = ["unit", "time", "treated_unit", "converted"]
        if all(col in data.columns for col in required_synth):
            synth = data.groupby(["time", "treated_unit"])["converted"].mean().reset_index()
            fig_synth = px.line(synth, x="time", y="converted", color="treated_unit",
                                title="Synthetic Control Style Trend")
            st.plotly_chart(fig_synth, use_container_width=True)
        else:
            st.info("Synthetic control requires: unit, time, treated_unit, converted.")

    with tab4:
        st.header("🧩 Segment Analysis")
        if "variant" in data.columns:
            possible_segments = ["device", "country", "user_tenure"]
            found_segment = False
            for col in possible_segments:
                if col in data.columns:
                    found_segment = True
                    st.subheader(f"Segment: {col}")
                    seg = data.groupby(["variant", col])["converted"].mean().reset_index()
                    st.dataframe(seg)
                    fig_seg = px.bar(seg, x=col, y="converted", color="variant", barmode="group",
                                     title=f"Conversion by {col}")
                    st.plotly_chart(fig_seg, use_container_width=True)
            if not found_segment:
                st.info("No segment columns found.")
        else:
            st.warning("No variant column found. Segment analysis skipped.")
else:
    st.info("Upload a CSV file to begin analysis.")

with tab5:
    st.header("📜 Experiment History")
    if os.path.exists(LOG_FILE):
        history = pd.read_csv(LOG_FILE)
        if "timestamp" in history.columns:
            history = history.sort_values(by="timestamp", ascending=False)
        st.dataframe(history)
        st.download_button("⬇️ Download Experiment History", history.to_csv(index=False),
                           file_name="experiment_history.csv")
    else:
        st.info("No experiments saved yet.")

with tab6:
    st.header("🚀 Deployment")
    st.write("Main file path for Streamlit Cloud:")
    st.code("dashboard/app.py")
    st.write("Install dependencies locally:")
    st.code("pip install -r requirements.txt")
    st.write("Run locally:")
    st.code("streamlit run dashboard/app.py")
