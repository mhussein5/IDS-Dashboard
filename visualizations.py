"""
visualizations.py
=================
All visualization functions for the IDS dashboard.

Includes:
  - Node-link network graph (Plotly)
  - Adjacency matrix heatmap (Plotly)
  - Temporal time series (Plotly)
  - Attack distribution charts (Plotly)
  - Word cloud (Matplotlib)
  - Degree distribution (Plotly)
  - KPI cards (HTML)
"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from io import BytesIO

from data_loader import ATTACK_COLOR_MAP, THREAT_COLOR_MAP


# ─────────────────────────────────────────────────────
# 1. NODE-LINK GRAPH
# ─────────────────────────────────────────────────────
def plot_node_link_graph(G, metrics, pos, show_labels=True, color_by='attack'):
    """
    Create interactive Plotly node-link diagram.

    Args:
        G: NetworkX DiGraph
        metrics: dict from compute_graph_metrics
        pos: dict of node positions
        show_labels: whether to show IP labels
        color_by: 'attack' | 'community' | 'threat'
    Returns:
        Plotly Figure
    """
    if G.number_of_nodes() == 0:
        return go.Figure().update_layout(title="No data to display")

    communities = metrics.get('communities', {})
    degree_centrality = metrics.get('degree_centrality', {})
    betweenness = metrics.get('betweenness_centrality', {})
    pagerank = metrics.get('pagerank', {})

    palette = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6',
               '#1abc9c', '#e67e22', '#34495e', '#c0392b', '#16a085']

    # ── Edges ──
    edge_x, edge_y, edge_colors, edge_widths = [], [], [], []
    for src, dst, data in G.edges(data=True):
        if src not in pos or dst not in pos:
            continue
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]
        edge_colors.append(ATTACK_COLOR_MAP.get(data.get('attack_category', 'Normal'), '#7f8c8d'))
        w = min(data.get('weight', 1) / 5, 4)
        edge_widths.append(max(0.5, w))

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y, mode='lines',
        line=dict(width=1, color='rgba(150,150,150,0.4)'),
        hoverinfo='none', name='Connections'
    )

    # ── Nodes ──
    node_x, node_y, node_sizes, node_colors = [], [], [], []
    node_text, node_hover = [], []

    for node in G.nodes():
        if node not in pos:
            continue
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)

        attr = G.nodes[node]
        cat = attr.get('attack_category', 'Normal')
        threat = attr.get('threat', 'Normal')

        # Color assignment
        if color_by == 'attack':
            color = ATTACK_COLOR_MAP.get(cat, '#7f8c8d')
        elif color_by == 'threat':
            color = THREAT_COLOR_MAP.get(threat, '#7f8c8d')
        elif color_by == 'community':
            comm_id = communities.get(node, 0)
            color = palette[comm_id % len(palette)]
        else:
            color = '#7f8c8d'

        node_colors.append(color)

        # Node size based on degree
        deg = G.degree(node)
        node_sizes.append(max(10, min(30, 8 + deg * 2)))

        # Labels and hover
        label = node if show_labels else ''
        node_text.append(label)
        node_hover.append(
            f"<b>IP:</b> {node}<br>"
            f"<b>Category:</b> {cat}<br>"
            f"<b>Threat:</b> {threat}<br>"
            f"<b>Degree:</b> {G.degree(node)}<br>"
            f"<b>Betweenness:</b> {betweenness.get(node, 0):.4f}<br>"
            f"<b>PageRank:</b> {pagerank.get(node, 0):.4f}<br>"
            f"<b>Community:</b> {communities.get(node, 0)}"
        )

    node_trace = go.Scatter(
        x=node_x, y=node_y, mode='markers+text' if show_labels else 'markers',
        marker=dict(
            size=node_sizes,
            color=node_colors,
            line=dict(width=1.5, color='#ffffff'),
            opacity=0.9
        ),
        text=node_text if show_labels else [],
        textposition='top center',
        textfont=dict(size=8, color='#2c3e50'),
        hovertext=node_hover,
        hoverinfo='text',
        name='Network Nodes'
    )

    # ── Legend ──
    legend_traces = []
    for cat, color in ATTACK_COLOR_MAP.items():
        legend_traces.append(go.Scatter(
            x=[None], y=[None], mode='markers',
            marker=dict(size=10, color=color),
            name=cat, showlegend=True
        ))

    fig = go.Figure(
        data=[edge_trace, node_trace] + legend_traces,
        layout=go.Layout(
            title=dict(text='Network Intrusion Graph — Node-Link View', font=dict(size=16, color='#2c3e50')),
            showlegend=True,
            hovermode='closest',
            plot_bgcolor='#f8f9fa',
            paper_bgcolor='white',
            margin=dict(l=20, r=20, t=50, b=20),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            legend=dict(x=1.02, y=1, bgcolor='rgba(255,255,255,0.8)',
                        bordercolor='#cccccc', borderwidth=1)
        )
    )
    return fig


# ─────────────────────────────────────────────────────
# 2. ADJACENCY MATRIX
# ─────────────────────────────────────────────────────
def plot_adjacency_matrix(matrix, node_labels, community_colors):
    """
    Create an interactive adjacency matrix heatmap.
    Rows/columns ordered by community for visual clustering.
    """
    if matrix.size == 0:
        return go.Figure().update_layout(title="No adjacency data")

    # Shorten labels for display
    short_labels = [lbl.split('.')[-1] if '.' in lbl else lbl for lbl in node_labels]

    fig = go.Figure(data=go.Heatmap(
        z=matrix,
        x=short_labels,
        y=short_labels,
        colorscale='YlOrRd',
        hoverongaps=False,
        hovertemplate='<b>Src:</b> %{y}<br><b>Dst:</b> %{x}<br><b>Connections:</b> %{z}<extra></extra>',
        showscale=True,
        colorbar=dict(title='Connection<br>Frequency', len=0.7)
    ))

    fig.update_layout(
        title=dict(text='Adjacency Matrix — Community-Ordered View', font=dict(size=16, color='#2c3e50')),
        xaxis=dict(title='Destination IP', tickangle=-45, tickfont=dict(size=8)),
        yaxis=dict(title='Source IP', tickfont=dict(size=8), autorange='reversed'),
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(l=80, r=20, t=60, b=100),
        height=500
    )
    return fig


# ─────────────────────────────────────────────────────
# 3. TEMPORAL ANALYSIS
# ─────────────────────────────────────────────────────
def plot_temporal_series(df, resample='h'):
    """
    Multi-line time series of attacks per hour by category.
    Robust version with datetime validation and fallback.
    """
    if df.empty:
        return go.Figure().update_layout(title="No temporal data")

    # Ensure timestamp is datetime and drop invalid
    df_ts = df.copy()
    if 'timestamp' not in df_ts.columns:
        return go.Figure().update_layout(title="No timestamp column available")

    df_ts['timestamp'] = pd.to_datetime(df_ts['timestamp'], errors='coerce')
    df_ts = df_ts.dropna(subset=['timestamp'])

    if df_ts.empty:
        return go.Figure().update_layout(title="No valid timestamps after conversion")

    # Set as index for resampling
    df_ts = df_ts.set_index('timestamp')

    # Validate and map resample frequency
    valid_freqs = {'H': 'h', 'h': 'h', 'D': 'D', '6H': '6h', '6h': '6h', '12H': '12h', '12h': '12h'}
    freq = valid_freqs.get(resample, 'h')

    try:
        # Group by attack category and resample
        groups = df_ts.groupby('attack_category').resample(freq).size().reset_index(name='count')
        groups.columns = ['attack_category', 'timestamp', 'count']
    except Exception as e:
        # Fallback to hourly if any error occurs
        print(f"Resampling error: {e}. Falling back to 'H'.")
        groups = df_ts.groupby('attack_category').resample('h').size().reset_index(name='count')
        groups.columns = ['attack_category', 'timestamp', 'count']

    # Create figure
    fig = go.Figure()
    for cat, color in ATTACK_COLOR_MAP.items():
        subset = groups[groups['attack_category'] == cat]
        if subset.empty:
            continue
        fig.add_trace(go.Scatter(
            x=subset['timestamp'], y=subset['count'],
            mode='lines+markers',
            name=cat,
            line=dict(color=color, width=2),
            marker=dict(size=5),
            fill='tonexty' if cat == 'Normal' else None,
            hovertemplate=f'<b>{cat}</b><br>Time: %{{x}}<br>Count: %{{y}}<extra></extra>'
        ))

    freq_label = {'H': 'Hourly', 'D': 'Daily', '6H': '6-Hour', '12H': '12-Hour'}.get(resample, 'Hourly')
    fig.update_layout(
        title=dict(text=f'Attack Timeline — {freq_label} Event Distribution', font=dict(size=16, color='#2c3e50')),
        xaxis=dict(title='Time', rangeslider=dict(visible=True), type='date'),
        yaxis=dict(title='Connection Count'),
        hovermode='x unified',
        plot_bgcolor='#f8f9fa',
        paper_bgcolor='white',
        legend=dict(x=1.02, y=1),
        margin=dict(l=50, r=20, t=60, b=50),
        height=380
    )
    return fig


def plot_attack_distribution(df):
    """Stacked bar chart of attack categories per protocol."""
    if df.empty:
        return go.Figure()

    group = df.groupby(['protocol', 'attack_category']).size().reset_index(name='count')

    fig = px.bar(
        group, x='protocol', y='count', color='attack_category',
        color_discrete_map=ATTACK_COLOR_MAP,
        title='Attack Distribution by Protocol',
        labels={'protocol': 'Protocol', 'count': 'Connection Count', 'attack_category': 'Category'},
        barmode='stack'
    )
    fig.update_layout(
        plot_bgcolor='#f8f9fa', paper_bgcolor='white',
        title_font=dict(size=16, color='#2c3e50'),
        legend=dict(title='Category'),
        margin=dict(l=50, r=20, t=60, b=50),
        height=350
    )
    return fig


def plot_attack_heatmap(df):
    """Hour × Day of week attack heatmap."""
    if df.empty:
        return go.Figure()

    df_h = df[df['attack_category'] != 'Normal'].copy()
    if df_h.empty:
        fig = go.Figure()
        fig.update_layout(title="No attack data for heatmap")
        return fig

    df_h['hour'] = df_h['timestamp'].dt.hour
    df_h['day'] = df_h['timestamp'].dt.day_name()

    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    heat = df_h.groupby(['day', 'hour']).size().reset_index(name='count')
    heat_pivot = heat.pivot(index='day', columns='hour', values='count').fillna(0)
    # Reindex to ensure all days appear
    heat_pivot = heat_pivot.reindex([d for d in day_order if d in heat_pivot.index])

    fig = go.Figure(data=go.Heatmap(
        z=heat_pivot.values,
        x=[f'{h:02d}:00' for h in heat_pivot.columns],
        y=heat_pivot.index.tolist(),
        colorscale='Reds',
        hovertemplate='<b>Day:</b> %{y}<br><b>Hour:</b> %{x}<br><b>Attacks:</b> %{z}<extra></extra>',
        colorbar=dict(title='Attack Count')
    ))
    fig.update_layout(
        title=dict(text='Attack Heatmap — Hour × Day of Week', font=dict(size=16, color='#2c3e50')),
        xaxis=dict(title='Hour of Day'),
        yaxis=dict(title='Day of Week'),
        plot_bgcolor='white', paper_bgcolor='white',
        margin=dict(l=80, r=20, t=60, b=60),
        height=320
    )
    return fig


def plot_threat_pie(df):
    """Pie chart of threat level distribution."""
    if df.empty:
        return go.Figure()

    counts = df['threat_level'].value_counts()
    fig = go.Figure(data=go.Pie(
        labels=counts.index,
        values=counts.values,
        marker=dict(colors=[THREAT_COLOR_MAP.get(l, '#7f8c8d') for l in counts.index]),
        hole=0.4,
        hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>'
    ))
    fig.update_layout(
        title=dict(text='Threat Level Distribution', font=dict(size=14, color='#2c3e50')),
        showlegend=True,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor='white',
        height=300
    )
    return fig


# ─────────────────────────────────────────────────────
# 4. DEGREE DISTRIBUTION
# ─────────────────────────────────────────────────────
def plot_degree_distribution(degree_df):
    """Log-log scatter plot of degree distribution to detect power law."""
    if degree_df.empty:
        return go.Figure()

    fig = go.Figure(data=go.Scatter(
        x=degree_df['degree'], y=degree_df['count'],
        mode='markers+lines',
        marker=dict(size=8, color='#3498db', opacity=0.8),
        line=dict(color='#3498db', width=1.5),
        hovertemplate='<b>Degree:</b> %{x}<br><b>Count:</b> %{y}<extra></extra>'
    ))
    fig.update_layout(
        title=dict(text='Degree Distribution (Power-Law Check)', font=dict(size=14, color='#2c3e50')),
        xaxis=dict(title='Degree (log)', type='log'),
        yaxis=dict(title='Frequency (log)', type='log'),
        plot_bgcolor='#f8f9fa', paper_bgcolor='white',
        margin=dict(l=60, r=20, t=50, b=60),
        height=300
    )
    return fig


# ─────────────────────────────────────────────────────
# 5. WORD CLOUD FROM LOGS
# ─────────────────────────────────────────────────────
def generate_wordcloud(df, max_words=100):
    """
    Generate word cloud from log messages.
    Returns a matplotlib Figure rendered as PNG bytes.
    """
    try:
        from wordcloud import WordCloud
    except ImportError:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, 'WordCloud library not installed.\nRun: pip install wordcloud',
                ha='center', va='center', fontsize=14, transform=ax.transAxes)
        ax.axis('off')
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        plt.close()
        return buf

    if df.empty or 'log_message' not in df.columns:
        return None

    text = ' '.join(df['log_message'].dropna().astype(str).tolist())
    # Remove technical noise words
    stopwords = {'INFO', 'ALERT', 'WARNING', 'CRITICAL', 'SF', 'S0', 'REJ', 'None', 'TCP', 'UDP', 'ICMP'}

    wc = WordCloud(
        width=800, height=350, background_color='white',
        colormap='RdYlGn_r', max_words=max_words,
        stopwords=stopwords, prefer_horizontal=0.9,
        collocations=False
    )
    wc.generate(text)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    ax.set_title('Network Log Word Cloud', fontsize=14, fontweight='bold', color='#2c3e50')
    plt.tight_layout()

    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight')
    buf.seek(0)
    plt.close()
    return buf


# ─────────────────────────────────────────────────────
# 6. SERVICE / PORT ANALYSIS
# ─────────────────────────────────────────────────────
def plot_top_services(df, top_n=10):
    """Horizontal bar chart: top attacked services."""
    if df.empty:
        return go.Figure()

    attacks = df[df['attack_category'] != 'Normal']
    if attacks.empty:
        return go.Figure()

    service_counts = attacks['service'].value_counts().head(top_n).reset_index()
    service_counts.columns = ['service', 'count']

    fig = go.Figure(data=go.Bar(
        x=service_counts['count'],
        y=service_counts['service'],
        orientation='h',
        marker=dict(
            color=service_counts['count'],
            colorscale='Reds',
            showscale=False
        ),
        hovertemplate='<b>%{y}</b><br>Attack count: %{x}<extra></extra>'
    ))
    fig.update_layout(
        title=dict(text='Top Targeted Services', font=dict(size=14, color='#2c3e50')),
        xaxis=dict(title='Attack Count'),
        yaxis=dict(title='Service', autorange='reversed'),
        plot_bgcolor='#f8f9fa', paper_bgcolor='white',
        margin=dict(l=80, r=20, t=50, b=50),
        height=320
    )
    return fig


def plot_src_bytes_vs_dst_bytes(df, sample=500):
    """Scatter plot of src_bytes vs dst_bytes colored by attack category."""
    if df.empty:
        return go.Figure()

    sample_df = df.sample(min(sample, len(df)), random_state=42)

    fig = px.scatter(
        sample_df, x='src_bytes', y='dst_bytes',
        color='attack_category', color_discrete_map=ATTACK_COLOR_MAP,
        opacity=0.6, log_x=True, log_y=True,
        title='Src Bytes vs Dst Bytes by Attack Category',
        labels={'src_bytes': 'Source Bytes (log)', 'dst_bytes': 'Destination Bytes (log)',
                'attack_category': 'Category'},
        hover_data=['src_ip', 'dst_ip', 'protocol']
    )
    fig.update_layout(
        plot_bgcolor='#f8f9fa', paper_bgcolor='white',
        title_font=dict(size=14, color='#2c3e50'),
        margin=dict(l=60, r=20, t=60, b=60),
        height=360
    )
    return fig


if __name__ == '__main__':
    from data_loader import load_dataset
    from graph_builder import build_network_graph, compute_graph_metrics, get_node_positions, get_adjacency_matrix

    df = load_dataset(1000)
    G = build_network_graph(df, max_nodes=40)
    metrics = compute_graph_metrics(G)
    pos = get_node_positions(G)
    matrix, labels, comm_colors = get_adjacency_matrix(G)

    print("Visualizations module loaded OK.")
    print(f"  Node-link graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"  Adjacency matrix: {matrix.shape}")