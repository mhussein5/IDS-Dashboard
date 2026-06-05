"""
graph_builder.py
================
Builds NetworkX graphs from the network intrusion dataset.
Computes graph metrics: centrality, modularity, clustering.
Supports community detection via Louvain algorithm.
"""

import networkx as nx
import numpy as np
import pandas as pd
from collections import defaultdict

try:
    import community as community_louvain  # python-louvain
    LOUVAIN_AVAILABLE = True
except ImportError:
    LOUVAIN_AVAILABLE = False

from data_loader import ATTACK_COLOR_MAP, THREAT_COLOR_MAP


def build_network_graph(df, max_nodes=80, weight_threshold=1):
    """
    Build a directed NetworkX graph from connection dataframe.
    
    Args:
        df: Filtered dataframe with src_ip, dst_ip, attack_category columns
        max_nodes: Max nodes to include (performance limit)
        weight_threshold: Min edge frequency to include
    
    Returns:
        G: NetworkX DiGraph
        node_metadata: dict of per-node attributes
        edge_metadata: dict of per-edge attributes
    """
    G = nx.DiGraph()
    
    # Aggregate connections: count per (src_ip, dst_ip, attack_category)
    edge_counts = (
        df.groupby(['src_ip', 'dst_ip', 'attack_category'])
        .size()
        .reset_index(name='weight')
    )
    edge_counts = edge_counts[edge_counts['weight'] >= weight_threshold]
    
    # Prioritize high-weight edges
    edge_counts = edge_counts.sort_values('weight', ascending=False)
    
    # Collect top nodes
    all_nodes = set()
    selected_edges = []
    for _, row in edge_counts.iterrows():
        if len(all_nodes) >= max_nodes and (
            row['src_ip'] not in all_nodes or row['dst_ip'] not in all_nodes
        ):
            continue
        all_nodes.add(row['src_ip'])
        all_nodes.add(row['dst_ip'])
        selected_edges.append(row)
        if len(all_nodes) > max_nodes:
            break

    # Node threat level: worst threat seen from this IP
    ip_threat = {}
    for _, row in df.iterrows():
        ip = row['src_ip']
        cat = row['attack_category']
        if ip not in ip_threat or cat != 'Normal':
            ip_threat[ip] = cat

    # Add nodes
    for node in all_nodes:
        cat = ip_threat.get(node, 'Normal')
        G.add_node(node,
            attack_category=cat,
            color=ATTACK_COLOR_MAP.get(cat, '#7f8c8d'),
            threat=('Normal' if cat == 'Normal' else
                    'Suspicious' if cat == 'Probe' else 'Attack')
        )

    # Add edges
    for row in selected_edges:
        src, dst = row['src_ip'], row['dst_ip']
        if src in all_nodes and dst in all_nodes:
            G.add_edge(src, dst,
                weight=int(row['weight']),
                attack_category=row['attack_category'],
                color=ATTACK_COLOR_MAP.get(row['attack_category'], '#7f8c8d')
            )

    return G


def compute_graph_metrics(G):
    """
    Compute comprehensive graph-level and node-level metrics.
    
    Returns dict with:
        - density, avg_degree, modularity, clustering, diameter
        - per-node: degree_centrality, betweenness_centrality, pagerank
    """
    metrics = {}

    # Graph-level metrics
    metrics['num_nodes'] = G.number_of_nodes()
    metrics['num_edges'] = G.number_of_edges()
    metrics['density'] = nx.density(G)
    
    if G.number_of_nodes() == 0:
        return metrics

    # Convert to undirected for some metrics
    G_undirected = G.to_undirected()

    # Clustering coefficient
    metrics['avg_clustering'] = nx.average_clustering(G_undirected)

    # Degree stats
    degrees = dict(G.degree())
    metrics['avg_degree'] = np.mean(list(degrees.values())) if degrees else 0
    metrics['max_degree'] = max(degrees.values()) if degrees else 0

    # Centrality measures
    try:
        metrics['degree_centrality'] = nx.degree_centrality(G)
        metrics['betweenness_centrality'] = nx.betweenness_centrality(G, normalized=True)
        metrics['in_degree_centrality'] = nx.in_degree_centrality(G)
        metrics['out_degree_centrality'] = nx.out_degree_centrality(G)
        metrics['pagerank'] = nx.pagerank(G, alpha=0.85, max_iter=100)
    except Exception:
        metrics['degree_centrality'] = {n: 0 for n in G.nodes()}
        metrics['betweenness_centrality'] = {n: 0 for n in G.nodes()}
        metrics['pagerank'] = {n: 0 for n in G.nodes()}

    # Community detection
    if LOUVAIN_AVAILABLE and G_undirected.number_of_edges() > 0:
        try:
            partition = community_louvain.best_partition(G_undirected)
            metrics['communities'] = partition
            metrics['modularity'] = community_louvain.modularity(partition, G_undirected)
            metrics['num_communities'] = len(set(partition.values()))
        except Exception:
            metrics['communities'] = {n: 0 for n in G.nodes()}
            metrics['modularity'] = 0.0
            metrics['num_communities'] = 1
    else:
        # Fallback: connected components as communities
        components = list(nx.connected_components(G_undirected))
        partition = {}
        for i, comp in enumerate(components):
            for node in comp:
                partition[node] = i
        metrics['communities'] = partition
        metrics['modularity'] = 0.0
        metrics['num_communities'] = len(components)

    # Connected components
    metrics['num_components'] = nx.number_weakly_connected_components(G)

    return metrics


def get_node_positions(G, layout='spring', seed=42):
    """
    Compute node positions for visualization.
    
    Layouts: spring (force-directed), kamada_kawai, circular, spectral
    """
    if G.number_of_nodes() == 0:
        return {}

    layout_map = {
        'spring': lambda: nx.spring_layout(G, k=1.5, iterations=50, seed=seed),
        'kamada_kawai': lambda: nx.kamada_kawai_layout(G.to_undirected()),
        'circular': lambda: nx.circular_layout(G),
        'spectral': lambda: nx.spectral_layout(G.to_undirected()),
    }

    try:
        pos = layout_map.get(layout, layout_map['spring'])()
    except Exception:
        pos = nx.spring_layout(G, seed=seed)

    return pos


def get_adjacency_matrix(G, max_nodes=30):
    """
    Get adjacency matrix with node ordering by community.
    Returns: matrix (np array), node_labels, community_colors
    """
    if G.number_of_nodes() == 0:
        return np.array([]), [], []

    metrics = compute_graph_metrics(G)
    communities = metrics.get('communities', {})

    # Sort nodes by community
    nodes = sorted(G.nodes(), key=lambda n: (communities.get(n, 0), n))
    nodes = nodes[:max_nodes]

    n = len(nodes)
    matrix = np.zeros((n, n))
    node_idx = {node: i for i, node in enumerate(nodes)}

    for src, dst, data in G.edges(data=True):
        if src in node_idx and dst in node_idx:
            i, j = node_idx[src], node_idx[dst]
            matrix[i][j] = data.get('weight', 1)

    # Community colors (cycle through palette)
    palette = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6',
               '#1abc9c', '#e67e22', '#34495e']
    community_colors = [
        palette[communities.get(n, 0) % len(palette)] for n in nodes
    ]

    return matrix, nodes, community_colors


def get_top_nodes_by_centrality(G, metrics, top_n=10):
    """
    Return top N nodes ranked by betweenness centrality.
    Useful for identifying key network hubs (potential attackers or victims).
    """
    centrality = metrics.get('betweenness_centrality', {})
    if not centrality:
        return pd.DataFrame()

    rows = []
    for node, bc in sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:top_n]:
        attr = G.nodes[node]
        rows.append({
            'IP Address': node,
            'Attack Category': attr.get('attack_category', 'Unknown'),
            'Threat Level': attr.get('threat', 'Unknown'),
            'Betweenness Centrality': round(bc, 4),
            'Degree Centrality': round(metrics['degree_centrality'].get(node, 0), 4),
            'PageRank': round(metrics['pagerank'].get(node, 0), 4),
            'Community': metrics.get('communities', {}).get(node, 0)
        })

    return pd.DataFrame(rows)


def get_degree_distribution(G):
    """Return degree distribution as a DataFrame for plotting."""
    degrees = [d for _, d in G.degree()]
    if not degrees:
        return pd.DataFrame({'degree': [], 'count': []})
    
    degree_counts = pd.Series(degrees).value_counts().sort_index()
    return pd.DataFrame({'degree': degree_counts.index, 'count': degree_counts.values})


if __name__ == '__main__':
    from data_loader import load_dataset
    df = load_dataset(n_samples=2000)
    G = build_network_graph(df, max_nodes=60)
    metrics = compute_graph_metrics(G)
    print(f"Nodes: {metrics['num_nodes']}, Edges: {metrics['num_edges']}")
    print(f"Density: {metrics['density']:.4f}")
    print(f"Modularity: {metrics.get('modularity', 0):.4f}")
    print(f"Communities: {metrics.get('num_communities', 0)}")
    print(f"Avg Clustering: {metrics['avg_clustering']:.4f}")
    top = get_top_nodes_by_centrality(G, metrics, top_n=5)
    print("\nTop 5 Nodes by Centrality:")
    print(top)
