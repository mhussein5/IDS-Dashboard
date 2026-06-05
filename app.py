"""
app.py — Main Streamlit Dashboard
===================================
Explainable Interactive Visual Analytics Dashboard
for Cybersecurity Analytics Dashboard + XAI

Run with:
    streamlit run app.py

Tabs:
  1. 📊 Overview & KPIs
  2. 🕸 Network Graph
  3. 📈 Temporal Analysis
  4. 🤖 XAI — Explainability
  5. 📋 Data Explorer
  6. 📐 Evaluation
"""

import streamlit as st
import pandas as pd
import numpy as np
import time

# ─────────────────────────────────────────────────────
# Page config — MUST be first Streamlit call
# ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cybersecurity Analytics Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background: linear-gradient(160deg, rgba(49, 51, 63, 0.2) 0%, rgba(49, 51, 63, 0.2) 50%, rgba(49, 51, 63, 0.2) 100%); min-height: 100vh; }
    .stApp { background: linear-gradient(160deg, #eaf2fb 0%, #eef6f0 50%, #f5f0fb 100%); min-height: 100vh; }

    
    .kpi-card {
        background: white; border-radius: 12px; padding: 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1); text-align: center;
        border-left: 5px solid #3498db;
    }
    .kpi-card h2 { margin: 0; font-size: 2.2rem; color: #2c3e50; }
    .kpi-card p  { margin: 0; font-size: 0.9rem; color: #7f8c8d; font-weight: 500; }
    
    .kpi-alert  { border-left-color: #e74c3c; }
    .kpi-warn   { border-left-color: #f39c12; }
    .kpi-safe   { border-left-color: #2ecc71; }
    .kpi-info   { border-left-color: #3498db; }
    
    .section-header {
        background: linear-gradient(135deg, #2c3e50, #3498db);
        color: white; padding: 10px 20px; border-radius: 8px;
        margin-bottom: 15px; font-size: 1.1rem; font-weight: bold;
    }
    
    .insight-box {
        background: #eaf4fb; border-left: 4px solid #3498db;
        padding: 10px 15px; border-radius: 5px; margin: 10px 0;
        font-size: 0.9rem; color: #2c3e50;
    }
    
    .alert-box {
        background: #fdecea; border-left: 4px solid #e74c3c;
        padding: 10px 15px; border-radius: 5px; margin: 10px 0;
        font-size: 0.9rem; color: #922b21;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────
# Imports (local modules)
# ─────────────────────────────────────────────────────
from data_loader import load_dataset, ATTACK_COLOR_MAP
from graph_builder import (
    build_network_graph, compute_graph_metrics,
    get_node_positions, get_adjacency_matrix,
    get_top_nodes_by_centrality, get_degree_distribution
)
from visualizations import (
    plot_node_link_graph, plot_adjacency_matrix,
    plot_temporal_series, plot_attack_distribution,
    plot_attack_heatmap, plot_threat_pie,
    plot_degree_distribution, plot_top_services,
    plot_src_bytes_vs_dst_bytes, generate_wordcloud
)
from xai_module import (
    train_model, get_model_metrics, compute_shap_values,
    plot_feature_importance, plot_shap_summary, plot_shap_local,
    plot_shap_scatter, plot_confusion_matrix, plot_roc_curve,
    SHAP_AVAILABLE
)
from evaluation import (
    evaluate_graph_metrics, plot_graph_metrics_radar, plot_ml_metrics_bar,
    simulate_sus_study, plot_sus_comparison, plot_accuracy_comparison,
    simulate_task_study, plot_task_comparison, calculate_sus_score,
    SUS_QUESTIONS, interpret_sus, generate_evaluation_summary
)


# ─────────────────────────────────────────────────────
# Cached Data Loading
# ─────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def get_data(n_samples):
    return load_dataset(n_samples)


@st.cache_data(show_spinner=False)
def get_model(_df):
    result = train_model(_df, binary=True)
    metrics = get_model_metrics(result)
    return result, metrics


@st.cache_data(show_spinner=False)
def get_shap(_result, n_explain):
    return compute_shap_values(_result, n_explain=n_explain)


# ─────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ Cybersecurity Analytics Dashboard")
    st.markdown("PAK-AUSTRIA Fachhochschule")

    # Dataset size
    n_samples = st.slider("Dataset Size", 1000, 10000, 3000, step=500,
                          help="Number of network connections to analyze")

    st.markdown("#### 🎯 Threat Filter")
    threat_levels = st.multiselect(
        "Threat Levels",
        ['Normal', 'Suspicious', 'Attack'],
        default=['Normal', 'Suspicious', 'Attack']
    )

    st.markdown("#### 🔴 Attack Categories")
    attack_cats = st.multiselect(
        "Attack Types",
        ['Normal', 'DoS', 'Probe', 'R2L', 'U2R'],
        default=['Normal', 'DoS', 'Probe', 'R2L', 'U2R']
    )

    st.markdown("#### 🌐 Protocol Filter")
    protocols = st.multiselect(
        "Protocols",
        ['tcp', 'udp', 'icmp'],
        default=['tcp', 'udp', 'icmp']
    )

    st.markdown("#### 🕸 Network View")
    max_nodes = st.slider("Max Graph Nodes", 20, 100, 60, step=10)
    graph_layout = st.selectbox("Layout Algorithm",
        ['spring', 'kamada_kawai', 'circular', 'spectral'])
    color_by = st.selectbox("Color Nodes By",
        ['attack', 'threat', 'community'])
    show_labels = st.checkbox("Show IP Labels", value=True)

    st.markdown("#### 📈 Time Resolution")
    time_res = st.selectbox("Temporal Aggregation", ['h', 'D', '6h', '12h'],
        format_func=lambda x: {'h': 'Hourly', 'D': 'Daily', '6h': '6-Hour', '12h': '12-Hour'}.get(x, x))

    st.markdown("---")
    st.markdown("#### ℹ️ About")
    st.info(
        "**Dataset:** NSL-KDD Intrusion Detection\n\n"
        "**Model:** Random Forest + SHAP XAI\n\n"
        "**Framework:** Streamlit + Plotly + NetworkX\n\n"
        "**Course:** COMP-834 Advanced Data Visualization\n\n"
    )


# ─────────────────────────────────────────────────────
# LOAD & FILTER DATA
# ─────────────────────────────────────────────────────
with st.spinner("⏳ Loading dataset..."):
    df_full = get_data(n_samples)

# Apply filters
df = df_full[
    df_full['threat_level'].isin(threat_levels) &
    df_full['attack_category'].isin(attack_cats) &
    df_full['protocol'].isin(protocols)
].copy()

if df.empty:
    st.error("⚠️ No data matches the current filters. Please adjust sidebar filters.")
    st.stop()


# ─────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────
st.markdown("""
<div style="background: linear-gradient(135deg, #1a252f, #2c3e50, #2980b9);
     padding: 20px 30px; border-radius: 12px; margin-bottom: 20px;">
    <h1 style="color: white; margin: 0; font-size: 1.8rem;">
        🛡️ Explainable AI-Powered Interactive Analytics Dashboard 
    </h1>
    <p style="color: #bdc3c7; margin: 5px 0 0 0; font-size: 0.95rem;">
        Cybersecurity Analytics · NSL-KDD Dataset · Random Forest + SHAP XAI <br>
            Developed by: Syeda Mamuna  |  Supervised by: Dr Muhammad Zeeshan
    </p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────
tabs = st.tabs([
    "📊 Overview & KPIs",
    "🕸 Network Graph",
    "📈 Temporal Analysis",
    "🤖 XAI — Explainability",
    "📋 Data Explorer",
    "📐 Evaluation"
])


# ═══════════════════════════════════════════════════════
# TAB 1: OVERVIEW & KPIs
# ═══════════════════════════════════════════════════════
with tabs[0]:
    st.markdown('<div class="section-header">📊 Real-Time KPI Dashboard</div>', unsafe_allow_html=True)

    total = len(df)
    attacks = (df['attack_category'] != 'Normal').sum()
    attack_rate = attacks / total * 100
    dos_count = (df['attack_category'] == 'DoS').sum()
    probe_count = (df['attack_category'] == 'Probe').sum()

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.markdown(f"""<div class="kpi-card kpi-info">
            <h2>{total:,}</h2><p>Total Connections</p></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="kpi-card kpi-alert">
            <h2>{attacks:,}</h2><p>Total Attacks</p></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="kpi-card kpi-warn">
            <h2>{attack_rate:.1f}%</h2><p>Attack Rate</p></div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class="kpi-card kpi-alert">
            <h2>{dos_count:,}</h2><p>DoS Attacks</p></div>""", unsafe_allow_html=True)
    with col5:
        st.markdown(f"""<div class="kpi-card kpi-safe">
            <h2>{probe_count:,}</h2><p>Probe Scans</p></div>""", unsafe_allow_html=True)

    st.markdown("---")

    col_l, col_r = st.columns([2, 1])
    with col_l:
        st.plotly_chart(plot_attack_distribution(df), use_container_width=True, key="overview_attack_dist")
    with col_r:
        st.plotly_chart(plot_threat_pie(df), use_container_width=True, key="overview_threat_pie")

    col_l2, col_r2 = st.columns([2, 1])
    with col_l2:
        st.plotly_chart(plot_src_bytes_vs_dst_bytes(df), use_container_width=True, key="overview_scatter")
    with col_r2:
        st.plotly_chart(plot_top_services(df), use_container_width=True, key="overview_services")

    # Insights
    st.markdown("---")
    st.markdown('<div class="section-header">💡 Automated Insights</div>', unsafe_allow_html=True)
    top_attack = df[df['attack_category'] != 'Normal']['attack_category'].value_counts()
    if not top_attack.empty:
        dom_attack = top_attack.index[0]
        dom_count = top_attack.iloc[0]
        st.markdown(f'<div class="alert-box">⚠️ <b>Dominant Attack:</b> {dom_attack} accounts for {dom_count} events ({dom_count/attacks*100:.1f}% of all attacks)</div>', unsafe_allow_html=True)
    
    top_src = df[df['attack_category'] != 'Normal']['src_ip'].value_counts().head(1)
    if not top_src.empty:
        st.markdown(f'<div class="alert-box">🔴 <b>Top Attacker IP:</b> {top_src.index[0]} with {top_src.iloc[0]} malicious connections</div>', unsafe_allow_html=True)
    
    st.markdown(f'<div class="insight-box">✅ <b>Normal Traffic:</b> {total - attacks:,} connections ({100-attack_rate:.1f}%) classified as benign</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
# TAB 2: NETWORK GRAPH
# ═══════════════════════════════════════════════════════
with tabs[1]:
    st.markdown('<div class="section-header">🕸 Network Intrusion Graph</div>', unsafe_allow_html=True)

    with st.spinner("Building network graph..."):
        G = build_network_graph(df, max_nodes=max_nodes)
        graph_metrics = compute_graph_metrics(G)
        pos = get_node_positions(G, layout=graph_layout)
        matrix, node_labels, comm_colors = get_adjacency_matrix(G, max_nodes=35)

    # Graph KPIs
    g1, g2, g3, g4 = st.columns(4)
    with g1:
        st.metric("Nodes", graph_metrics.get('num_nodes', 0))
    with g2:
        st.metric("Edges", graph_metrics.get('num_edges', 0))
    with g3:
        st.metric("Modularity", f"{graph_metrics.get('modularity', 0):.3f}")
    with g4:
        st.metric("Communities", graph_metrics.get('num_communities', 0))

    st.markdown("---")

    # View selector
    view = st.radio("Visualization Type", ["Node-Link Diagram", "Adjacency Matrix", "Both (Side-by-Side)"],
                    horizontal=True)

    if view == "Node-Link Diagram":
        fig_nl = plot_node_link_graph(G, graph_metrics, pos,
                                      show_labels=show_labels, color_by=color_by)
        st.plotly_chart(fig_nl, use_container_width=True, key="graph_nl_single")

    elif view == "Adjacency Matrix":
        fig_am = plot_adjacency_matrix(matrix, node_labels, comm_colors)
        st.plotly_chart(fig_am, use_container_width=True, key="graph_am_single")

    else:  # Both
        col_a, col_b = st.columns(2)
        with col_a:
            st.caption("**Node-Link Diagram** — Intuitive, best for sparse networks")
            fig_nl = plot_node_link_graph(G, graph_metrics, pos,
                                          show_labels=show_labels, color_by=color_by)
            st.plotly_chart(fig_nl, use_container_width=True, key="graph_nl_both")
        with col_b:
            st.caption("**Adjacency Matrix** — Better for dense networks, community-ordered")
            fig_am = plot_adjacency_matrix(matrix, node_labels, comm_colors)
            st.plotly_chart(fig_am, use_container_width=True, key="graph_am_both")

    st.markdown("---")

    # Top nodes + degree distribution
    col_top, col_deg = st.columns(2)
    with col_top:
        st.markdown("**🎯 Top Nodes by Betweenness Centrality**")
        top_nodes_df = get_top_nodes_by_centrality(G, graph_metrics, top_n=10)
        if not top_nodes_df.empty:
            st.dataframe(top_nodes_df, use_container_width=True, height=300)

    with col_deg:
        deg_df = get_degree_distribution(G)
        st.plotly_chart(plot_degree_distribution(deg_df), use_container_width=True, key="graph_degree_dist")

    # Graph metrics table
    with st.expander("📊 Full Graph Metrics Report"):
        metrics_df = evaluate_graph_metrics(G, graph_metrics)
        st.dataframe(metrics_df, use_container_width=True)


# ═══════════════════════════════════════════════════════
# TAB 3: TEMPORAL ANALYSIS
# ═══════════════════════════════════════════════════════
with tabs[2]:
    st.markdown('<div class="section-header">📈 Temporal Attack Evolution</div>', unsafe_allow_html=True)

    # Date range filter
    if not df['timestamp'].empty:
        min_date = df['timestamp'].min().date()
        max_date = df['timestamp'].max().date()
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            start_date = st.date_input("Start Date", min_date, min_value=min_date, max_value=max_date)
        with col_d2:
            end_date = st.date_input("End Date", max_date, min_value=min_date, max_value=max_date)

        df_time = df[(df['timestamp'].dt.date >= start_date) &
                     (df['timestamp'].dt.date <= end_date)]
    else:
        df_time = df

    st.plotly_chart(plot_temporal_series(df_time, resample=time_res), use_container_width=True, key="temporal_series")

    col_heat, col_log = st.columns([3, 2])
    with col_heat:
        st.plotly_chart(plot_attack_heatmap(df_time), use_container_width=True, key="temporal_heatmap")
    with col_log:
        st.markdown("**🗒️ Recent Log Messages**")
        if 'log_message' in df.columns:
            log_sample = df[df['attack_category'] != 'Normal'][['timestamp', 'attack_category', 'log_message']]\
                .sort_values('timestamp', ascending=False).head(15)
            for _, row in log_sample.iterrows():
                cat = row['attack_category']
                icon = {'DoS': '🔴', 'Probe': '🟠', 'R2L': '🟣', 'U2R': '⚫'}.get(cat, '🟢')
                st.markdown(f"{icon} `{row['log_message'][:90]}...`")

    # Word cloud
    st.markdown("---")
    st.markdown('<div class="section-header">☁️ Log Message Word Cloud</div>', unsafe_allow_html=True)
    wc_buf = generate_wordcloud(df_time)
    if wc_buf:
        st.image(wc_buf, use_container_width=True)


# ═══════════════════════════════════════════════════════
# TAB 4: XAI — EXPLAINABILITY
# ═══════════════════════════════════════════════════════
with tabs[3]:
    st.markdown('<div class="section-header">🤖 XAI — Explainable AI for Intrusion Detection</div>',
                unsafe_allow_html=True)

    with st.spinner("Training Random Forest model..."):
        result, model_metrics = get_model(df_full)

    # ML KPIs
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("Accuracy", f"{model_metrics['accuracy']}%")
    with m2:
        st.metric("Precision", f"{model_metrics['precision']}%")
    with m3:
        st.metric("Recall", f"{model_metrics['recall']}%")
    with m4:
        st.metric("F1-Score", f"{model_metrics['f1_score']}%")
    with m5:
        st.metric("ROC-AUC", f"{model_metrics.get('roc_auc', 'N/A')}%")

    st.markdown("---")

    # Feature Importance + ROC
    col_fi, col_roc = st.columns(2)
    with col_fi:
        st.plotly_chart(plot_feature_importance(result, top_n=12), use_container_width=True, key="xai_feat_importance")
    with col_roc:
        st.plotly_chart(plot_roc_curve(result), use_container_width=True, key="xai_roc")

    # Confusion Matrix
    st.plotly_chart(
        plot_confusion_matrix(model_metrics['conf_matrix'], class_names=['Normal', 'Attack']),
        use_container_width=True,
        key="cm_xai"
    )

    # SHAP Section
    st.markdown("---")
    st.markdown('<div class="section-header">🔍 SHAP Explainability</div>', unsafe_allow_html=True)

    if SHAP_AVAILABLE:
        n_explain = st.slider("Number of samples to explain", 50, 300, 150, step=50)
        with st.spinner("Computing SHAP values (this may take 10–20 seconds)..."):
            shap_values, explainer, X_explain = get_shap(result, n_explain)

        if shap_values is not None:
            col_sg, col_sd = st.columns(2)
            with col_sg:
                st.plotly_chart(
                    plot_shap_summary(shap_values, X_explain, result['feature_names']),
                    use_container_width=True,
                    key="shap_summary"
                )
            with col_sd:
                feat_names = result['feature_names']
                selected_feat = st.selectbox("Select feature for dependence plot:", feat_names)
                feat_idx = feat_names.index(selected_feat)
                st.plotly_chart(
                    plot_shap_scatter(shap_values, X_explain, feat_names, feat_idx),
                    use_container_width=True,
                    key="shap_scatter"
                )

            # Local explanation
            st.markdown("**🔬 Local Explanation — Single Prediction**")
            sample_idx = st.slider("Select sample to explain:", 0, len(X_explain) - 1, 0)
            st.plotly_chart(
                plot_shap_local(shap_values, X_explain, feat_names, sample_idx),
                use_container_width=True,
                key="shap_local"
            )

            # Show raw prediction
            y_pred = result['model'].predict(X_explain.iloc[[sample_idx]])
            y_prob = result['model'].predict_proba(X_explain.iloc[[sample_idx]])[0]
            prediction = "⚠️ ATTACK" if y_pred[0] == 1 else "✅ NORMAL"
            confidence = max(y_prob) * 100
            st.markdown(f"**Prediction:** {prediction} | **Confidence:** {confidence:.1f}%")
        else:
            st.warning("SHAP computation failed. Try reducing the dataset size.")
    else:
        st.warning("SHAP library not installed. Run: `pip install shap`")

    # Classification report
    with st.expander("📄 Full Classification Report"):
        st.code(model_metrics['report'])


# ═══════════════════════════════════════════════════════
# TAB 5: DATA EXPLORER
# ═══════════════════════════════════════════════════════
with tabs[4]:
    st.markdown('<div class="section-header">📋 Interactive Data Explorer</div>', unsafe_allow_html=True)

    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        search_ip = st.text_input("🔍 Search IP Address", "")
    with col_s2:
        sort_col = st.selectbox("Sort By", ['timestamp', 'src_bytes', 'dst_bytes', 'count', 'attack_category'])
    with col_s3:
        sort_order = st.radio("Order", ["Descending", "Ascending"], horizontal=True)

    df_display = df.copy()
    if search_ip:
        df_display = df_display[
            df_display['src_ip'].str.contains(search_ip, na=False) |
            df_display['dst_ip'].str.contains(search_ip, na=False)
        ]

    df_display = df_display.sort_values(sort_col, ascending=(sort_order == "Ascending"))

    # Stats
    c1, c2, c3 = st.columns(3)
    c1.metric("Filtered Records", f"{len(df_display):,}")
    c2.metric("Unique Src IPs", df_display['src_ip'].nunique())
    c3.metric("Unique Dst IPs", df_display['dst_ip'].nunique())

    # Display columns
    display_cols = ['timestamp', 'src_ip', 'src_port', 'dst_ip', 'dst_port',
                    'protocol', 'service', 'attack_category', 'threat_level',
                    'src_bytes', 'dst_bytes', 'count', 'flag']
    show_cols = [c for c in display_cols if c in df_display.columns]

    st.dataframe(df_display[show_cols].head(500),
                 use_container_width=True, height=400)

    # Download
    csv = df_display[show_cols].to_csv(index=False).encode('utf-8')
    st.download_button(
        "📥 Download Filtered Data (CSV)",
        csv, "ids_filtered_data.csv", "text/csv",
        use_container_width=False
    )

    st.markdown("---")
    st.markdown("**📊 Feature Statistics**")
    numeric_cols = ['duration', 'src_bytes', 'dst_bytes', 'count', 'serror_rate',
                    'rerror_rate', 'same_srv_rate', 'diff_srv_rate']
    stat_cols = [c for c in numeric_cols if c in df_display.columns]
    if stat_cols:
        st.dataframe(df_display[stat_cols].describe().round(4), use_container_width=True)


# ═══════════════════════════════════════════════════════
# TAB 6: EVALUATION
# ═══════════════════════════════════════════════════════
with tabs[5]:
    st.markdown('<div class="section-header">📐 System Evaluation Framework</div>', unsafe_allow_html=True)

    eval_tabs = st.tabs(["A. Graph Metrics", "B. ML Performance", "C. SUS Usability", "D. Comparative Study"])

    # A. Graph Metrics
    with eval_tabs[0]:
        st.markdown("**Analytical Graph Metrics**")
        if 'G' in dir() and 'graph_metrics' in dir():
            col_radar, col_table = st.columns([1, 2])
            with col_radar:
                st.plotly_chart(plot_graph_metrics_radar(graph_metrics), use_container_width=True, key="eval_graph_radar")
            with col_table:
                metrics_df = evaluate_graph_metrics(G, graph_metrics)
                st.dataframe(metrics_df, use_container_width=True)
        else:
            st.info("Visit the Network Graph tab first to compute graph metrics.")

    # B. ML Performance
    with eval_tabs[1]:
        if 'model_metrics' in dir():
            st.plotly_chart(plot_ml_metrics_bar(model_metrics), use_container_width=True, key="eval_ml_bar")
            col_cm, col_roc2 = st.columns(2)
            with col_cm:
                st.plotly_chart(
                    plot_confusion_matrix(model_metrics['conf_matrix']),
                    use_container_width=True,
                    key="cm_eval"
                )
            with col_roc2:
                st.plotly_chart(plot_roc_curve(result), use_container_width=True, key="eval_roc")
        else:
            st.info("Visit the XAI tab first to train the model.")

    # C. SUS Usability
    with eval_tabs[2]:
        st.markdown("### System Usability Scale (SUS) Study")
        st.markdown("""
        The SUS is a 10-item Likert questionnaire (1=Strongly Disagree, 5=Strongly Agree).
        Complete the questionnaire below to rate this dashboard.
        """)

        responses = []
        for i, q in enumerate(SUS_QUESTIONS):
            val = st.slider(f"Q{i+1}. {q}", 1, 5, 3, key=f"sus_{i}")
            responses.append(val)

        if st.button("Calculate SUS Score", type="primary"):
            score = calculate_sus_score(responses)
            label, color = interpret_sus(score)
            st.markdown(f"""
            <div style="background: white; border-radius: 12px; padding: 20px; text-align: center;
                 border: 3px solid {color}; margin-top: 15px;">
                <h2 style="color: {color}; font-size: 3rem; margin: 0;">{score:.1f}</h2>
                <p style="font-size: 1.3rem; color: #2c3e50; margin: 5px 0;">SUS Score</p>
                <p style="font-size: 1.1rem; color: {color}; font-weight: bold;">{label}</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("**Simulated Multi-User SUS Study (n=12 participants)**")
        sus_df = simulate_sus_study(n_participants=12)
        st.plotly_chart(plot_sus_comparison(sus_df), use_container_width=True, key="eval_sus_comparison")
        st.dataframe(
            sus_df.groupby('Condition')['SUS_Score']
                  .agg(['mean', 'std', 'min', 'max'])
                  .round(2).reset_index()
                  .rename(columns={'mean': 'Mean', 'std': 'Std Dev', 'min': 'Min', 'max': 'Max'}),
            use_container_width=True
        )

    # D. Comparative Study
    with eval_tabs[3]:
        st.markdown("### Comparative Evaluation: Node-Link vs Matrix / Static vs Interactive")
        task_df = simulate_task_study()

        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.plotly_chart(plot_task_comparison(task_df), use_container_width=True, key="eval_task_comparison")
        with col_t2:
            st.plotly_chart(plot_accuracy_comparison(task_df), use_container_width=True, key="eval_accuracy_comparison")

        st.markdown("---")
        if 'model_metrics' in dir() and 'graph_metrics' in dir():
            summary = generate_evaluation_summary(graph_metrics, model_metrics)
            st.code(summary, language=None)


# ─────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #7f8c8d; font-size: 0.85rem; padding: 10px;">
            Developer: Syeda Mamuna | Supervisor: Dr. Muhammad Zeeshan <br>
© 2026 All Rights Reserved
</div>
""", unsafe_allow_html=True)
