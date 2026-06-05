"""
xai_module.py
=============
Machine Learning model training (Random Forest) on NSL-KDD features
and SHAP-based explainable AI for intrusion detection.

Provides:
  - Binary classifier (Normal vs Attack)
  - Multi-class classifier (Normal, DoS, Probe, R2L, U2R)
  - SHAP feature importance (global)
  - SHAP force plots (local - per prediction)
  - Confusion matrix
  - ROC curves
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from io import BytesIO
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, accuracy_score, precision_score, recall_score, f1_score
)

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

from data_loader import get_feature_matrix

# ─────────────────────────────────────────────────────
# MODEL TRAINING
# ─────────────────────────────────────────────────────

def train_model(df, binary=True, n_estimators=100, max_depth=10, test_size=0.2, random_state=42):
    """
    Train a Random Forest classifier on the NSL-KDD features.
    
    Args:
        df: preprocessed dataframe from data_loader
        binary: if True, train binary classifier (Normal vs Attack)
        n_estimators: number of trees
        max_depth: max tree depth
    
    Returns:
        model, X_test, y_test, X_train, y_train, feature_names, predictions
    """
    X, y_binary, y_multi = get_feature_matrix(df)
    y = y_binary if binary else LabelEncoder().fit_transform(y_multi)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
        class_weight='balanced'
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if binary else None

    return {
        'model': model,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'feature_names': list(X.columns),
        'label_names': ['Normal', 'Attack'] if binary else list(y_multi.unique())
    }


def get_model_metrics(result, binary=True):
    """
    Compute and return a dict of model performance metrics.
    """
    y_test = result['y_test']
    y_pred = result['y_pred']
    y_prob = result['y_prob']

    metrics = {}
    metrics['accuracy'] = round(accuracy_score(y_test, y_pred) * 100, 2)
    metrics['precision'] = round(precision_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2)
    metrics['recall'] = round(recall_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2)
    metrics['f1_score'] = round(f1_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2)

    if binary and y_prob is not None:
        try:
            metrics['roc_auc'] = round(roc_auc_score(y_test, y_prob) * 100, 2)
        except Exception:
            metrics['roc_auc'] = 0.0

    metrics['report'] = classification_report(y_test, y_pred, zero_division=0)
    metrics['conf_matrix'] = confusion_matrix(y_test, y_pred)
    return metrics


# ─────────────────────────────────────────────────────
# FEATURE IMPORTANCE (sklearn built-in)
# ─────────────────────────────────────────────────────

def plot_feature_importance(result, top_n=15):
    """
    Plotly bar chart of sklearn feature importances.
    """
    model = result['model']
    feature_names = result['feature_names']

    importances = pd.Series(model.feature_importances_, index=feature_names)
    importances = importances.nlargest(top_n).sort_values()

    fig = go.Figure(data=go.Bar(
        x=importances.values,
        y=importances.index,
        orientation='h',
        marker=dict(
            color=importances.values,
            colorscale='Blues',
            showscale=False
        ),
        hovertemplate='<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>'
    ))
    fig.update_layout(
        title=dict(text=f'Top {top_n} Feature Importances (Random Forest)',
                   font=dict(size=15, color='#2c3e50')),
        xaxis=dict(title='Feature Importance Score'),
        yaxis=dict(title='Feature Name'),
        plot_bgcolor='#f8f9fa', paper_bgcolor='white',
        margin=dict(l=160, r=20, t=60, b=50),
        height=420
    )
    return fig


# ─────────────────────────────────────────────────────
# SHAP EXPLAINABILITY
# ─────────────────────────────────────────────────────

def compute_shap_values(result, n_background=100, n_explain=200):
    """
    Compute SHAP values using TreeExplainer (fast for Random Forest).
    
    Returns:
        shap_values: SHAP value array
        explainer: shap.TreeExplainer object
        X_explain: DataFrame used for SHAP computation
    """
    if not SHAP_AVAILABLE:
        return None, None, None

    model = result['model']
    X_test = result['X_test']
    feature_names = result['feature_names']

    X_explain = X_test.iloc[:n_explain] if len(X_test) > n_explain else X_test
    X_background = result['X_train'].iloc[:n_background]

    try:
        explainer = shap.TreeExplainer(model, data=X_background, feature_perturbation='interventional')
        shap_values = explainer.shap_values(X_explain)
        # For binary: shap_values is a list [class0, class1] → use class1
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        return shap_values, explainer, X_explain
    except Exception as e:
        print(f"[SHAP] Error computing values: {e}")
        return None, None, None


def plot_shap_summary(shap_values, X_explain, feature_names, max_features=15):
    """
    SHAP summary bar plot (mean absolute SHAP values per feature).
    Returns a Plotly figure.
    """
    if shap_values is None:
        return go.Figure().update_layout(title="SHAP not available")

    mean_shap = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame({
        'feature': feature_names,
        'mean_shap': mean_shap
    }).nlargest(max_features, 'mean_shap').sort_values('mean_shap')

    fig = go.Figure(data=go.Bar(
        x=shap_df['mean_shap'],
        y=shap_df['feature'],
        orientation='h',
        marker=dict(
            color=shap_df['mean_shap'],
            colorscale='RdBu_r',
            showscale=True,
            colorbar=dict(title='Mean |SHAP|')
        ),
        hovertemplate='<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>'
    ))
    fig.update_layout(
        title=dict(text='SHAP Feature Impact (Global Explanation)',
                   font=dict(size=15, color='#2c3e50')),
        xaxis=dict(title='Mean |SHAP Value|'),
        yaxis=dict(title='Feature'),
        plot_bgcolor='#f8f9fa', paper_bgcolor='white',
        margin=dict(l=160, r=20, t=60, b=50),
        height=420
    )
    return fig


def plot_shap_scatter(shap_values, X_explain, feature_names, feature_index=0):
    """
    SHAP dependence scatter plot for a single feature.
    Shows how SHAP value varies with feature value.
    """
    if shap_values is None:
        return go.Figure().update_layout(title="SHAP not available")

    feat_name = feature_names[feature_index]
    feat_vals = X_explain.iloc[:, feature_index].values
    shap_vals = shap_values[:, feature_index]

    fig = go.Figure(data=go.Scatter(
        x=feat_vals, y=shap_vals,
        mode='markers',
        marker=dict(
            size=6, opacity=0.7,
            color=shap_vals, colorscale='RdBu',
            showscale=True, colorbar=dict(title='SHAP Value')
        ),
        hovertemplate=f'<b>{feat_name}:</b> %{{x:.3f}}<br>SHAP: %{{y:.4f}}<extra></extra>'
    ))
    fig.add_hline(y=0, line_dash='dash', line_color='grey', opacity=0.5)
    fig.update_layout(
        title=dict(text=f'SHAP Dependence — {feat_name}', font=dict(size=14, color='#2c3e50')),
        xaxis=dict(title=feat_name),
        yaxis=dict(title='SHAP Value (impact on prediction)'),
        plot_bgcolor='#f8f9fa', paper_bgcolor='white',
        margin=dict(l=60, r=20, t=60, b=60),
        height=360
    )
    return fig


def plot_shap_local(shap_values, X_explain, feature_names, sample_idx=0):
    """
    Local SHAP explanation for a single prediction (waterfall-like bar chart).
    Shows which features pushed the prediction toward Attack or Normal.
    """
    if shap_values is None:
        return go.Figure().update_layout(title="SHAP not available")

    sample_shap = shap_values[sample_idx]
    top_idx = np.argsort(np.abs(sample_shap))[-12:]
    
    feats = [feature_names[i] for i in top_idx]
    vals = sample_shap[top_idx]
    feat_vals = [round(X_explain.iloc[sample_idx, i], 3) for i in top_idx]

    colors = ['#e74c3c' if v > 0 else '#2ecc71' for v in vals]

    fig = go.Figure(data=go.Bar(
        x=vals, y=[f"{f}={fv}" for f, fv in zip(feats, feat_vals)],
        orientation='h',
        marker=dict(color=colors, opacity=0.85),
        hovertemplate='<b>%{y}</b><br>SHAP: %{x:.4f}<extra></extra>'
    ))
    fig.add_vline(x=0, line_dash='solid', line_color='#2c3e50', line_width=1.5)
    fig.update_layout(
        title=dict(text=f'Local SHAP — Sample #{sample_idx} (red=→Attack, green=→Normal)',
                   font=dict(size=13, color='#2c3e50')),
        xaxis=dict(title='SHAP Value'),
        yaxis=dict(title='Feature = Value', autorange='reversed'),
        plot_bgcolor='#f8f9fa', paper_bgcolor='white',
        margin=dict(l=200, r=20, t=60, b=50),
        height=400
    )
    return fig


# ─────────────────────────────────────────────────────
# CONFUSION MATRIX
# ─────────────────────────────────────────────────────

def plot_confusion_matrix(conf_matrix, class_names=None):
    """Interactive heatmap confusion matrix."""
    if class_names is None:
        class_names = ['Normal', 'Attack']

    # Normalize
    row_sums = conf_matrix.sum(axis=1, keepdims=True)
    conf_norm = np.round(conf_matrix / np.where(row_sums == 0, 1, row_sums) * 100, 1)

    hover_text = [[
        f"True: {class_names[i]}<br>Pred: {class_names[j]}<br>Count: {conf_matrix[i][j]}<br>Pct: {conf_norm[i][j]}%"
        for j in range(len(class_names))
    ] for i in range(len(class_names))]

    fig = go.Figure(data=go.Heatmap(
        z=conf_norm,
        x=class_names,
        y=class_names,
        text=conf_norm,
        texttemplate='%{text}%',
        hovertext=hover_text,
        hoverinfo='text',
        colorscale='Blues',
        showscale=True,
        colorbar=dict(title='Accuracy %')
    ))
    fig.update_layout(
        title=dict(text='Confusion Matrix (Normalized %)', font=dict(size=15, color='#2c3e50')),
        xaxis=dict(title='Predicted Label'),
        yaxis=dict(title='True Label', autorange='reversed'),
        plot_bgcolor='white', paper_bgcolor='white',
        margin=dict(l=80, r=20, t=60, b=80),
        height=350
    )
    return fig


# ─────────────────────────────────────────────────────
# ROC CURVE
# ─────────────────────────────────────────────────────

def plot_roc_curve(result):
    """Interactive ROC curve plot."""
    y_test = result['y_test']
    y_prob = result['y_prob']

    if y_prob is None:
        return go.Figure().update_layout(title="ROC not available for multi-class")

    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr, mode='lines',
        line=dict(color='#e74c3c', width=2.5),
        name=f'ROC (AUC = {auc_val:.4f})',
        hovertemplate='FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>'
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode='lines',
        line=dict(color='grey', width=1, dash='dash'),
        name='Random Classifier', showlegend=True
    ))
    fig.add_annotation(
        x=0.6, y=0.2,
        text=f'AUC = {auc_val:.4f}',
        showarrow=False,
        font=dict(size=14, color='#e74c3c'),
        bgcolor='rgba(255,255,255,0.8)',
        bordercolor='#e74c3c', borderwidth=1
    )
    fig.update_layout(
        title=dict(text='ROC Curve — Intrusion Detection', font=dict(size=15, color='#2c3e50')),
        xaxis=dict(title='False Positive Rate'),
        yaxis=dict(title='True Positive Rate'),
        plot_bgcolor='#f8f9fa', paper_bgcolor='white',
        legend=dict(x=0.55, y=0.05),
        margin=dict(l=60, r=20, t=60, b=60),
        height=380
    )
    return fig


if __name__ == '__main__':
    from data_loader import load_dataset
    df = load_dataset(2000)
    print("[XAI] Training model...")
    result = train_model(df, binary=True)
    metrics = get_model_metrics(result)
    print(f"[XAI] Accuracy:  {metrics['accuracy']}%")
    print(f"[XAI] Precision: {metrics['precision']}%")
    print(f"[XAI] Recall:    {metrics['recall']}%")
    print(f"[XAI] F1-Score:  {metrics['f1_score']}%")
    print(f"[XAI] ROC-AUC:   {metrics.get('roc_auc', 'N/A')}%")

    if SHAP_AVAILABLE:
        print("[XAI] Computing SHAP values...")
        shap_vals, explainer, X_explain = compute_shap_values(result, n_explain=100)
        print(f"[XAI] SHAP values shape: {shap_vals.shape if shap_vals is not None else 'N/A'}")
    else:
        print("[XAI] SHAP not available. Install: pip install shap")
