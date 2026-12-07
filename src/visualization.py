"""
Visualization Module using Plotly.
Provides interactive, dark-blue themed charts for the Streamlit analytics interface:
- Transaction class distributions
- Fraud distribution across transaction types
- Amount distribution by class
- Hourly time-step transaction volume
- Model metric benchmark bar charts
- Interactive Confusion Matrix heatmaps
- Precision-Recall and ROC curves
- Single transaction risk score gauge
"""

from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Theme constants (Light Theme Palette)
BG_COLOR = "#FFFFFF"
PAPER_COLOR = "rgba(0, 0, 0, 0)"
TEXT_COLOR = "#0F172A"
GRID_COLOR = "#E2E8F0"
COLOR_LEGIT = "#10B981"
COLOR_FRAUD = "#EF4444"
COLOR_PALETTE = ["#3B82F6", "#10B981", "#F59E0B", "#8B5CF6", "#EC4899"]


def _apply_theme(fig: go.Figure, title: str = "") -> go.Figure:
    """Applies unified clean light styling to Plotly figures."""
    fig.update_layout(
        title={
            "text": f"<b>{title}</b>",
            "y": 0.95,
            "x": 0.05,
            "xanchor": "left",
            "yanchor": "top",
            "font": {"size": 15, "color": "#0F172A"},
        },
        paper_bgcolor=PAPER_COLOR,
        plot_bgcolor=BG_COLOR,
        font={"color": TEXT_COLOR, "family": "Inter, Segoe UI, sans-serif"},
        margin=dict(l=40, r=30, t=50, b=40),
        xaxis=dict(
            showgrid=True,
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            tickfont={"color": "#64748B"},
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            tickfont={"color": "#64748B"},
        ),
        legend=dict(
            bgcolor="rgba(255, 255, 255, 0.9)",
            bordercolor="#E2E8F0",
            borderwidth=1,
            font={"color": "#0F172A"},
        ),
    )
    return fig


def plot_class_distribution(df: pd.DataFrame) -> go.Figure:
    """Plots interactive pie/donut chart showing imbalanced class distribution."""
    if "isFraud" not in df.columns:
        fig = go.Figure()
        return _apply_theme(fig, "Class Distribution (Target column not found)")

    counts = df["isFraud"].value_counts().reset_index()
    counts.columns = ["Class", "Count"]
    counts["Label"] = counts["Class"].map({0: "Legitimate (0)", 1: "Fraudulent (1)"})

    fig = go.Figure(
        data=[
            go.Pie(
                labels=counts["Label"],
                values=counts["Count"],
                hole=0.55,
                marker=dict(colors=[COLOR_LEGIT, COLOR_FRAUD]),
                textinfo="label+percent",
                hoverinfo="label+value+percent",
                pull=[0, 0.1],
            )
        ]
    )
    return _apply_theme(fig, "Transaction Class Distribution (Fraud Imbalance)")


def plot_transaction_types(df: pd.DataFrame) -> go.Figure:
    """Plots breakdown of transactions by transaction type."""
    type_counts = df["type"].value_counts().reset_index()
    type_counts.columns = ["Transaction Type", "Count"]

    fig = px.bar(
        type_counts,
        x="Transaction Type",
        y="Count",
        color="Transaction Type",
        color_discrete_sequence=COLOR_PALETTE,
        text="Count",
    )
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    return _apply_theme(fig, "Transaction Volume by Type")


def plot_fraud_by_type(df: pd.DataFrame) -> go.Figure:
    """Plots fraud counts vs legitimate counts segmented by transaction type."""
    if "isFraud" not in df.columns:
        fig = go.Figure()
        return _apply_theme(fig, "Fraud by Type")

    grouped = (
        df.groupby(["type", "isFraud"])
        .size()
        .reset_index(name="Count")
    )
    grouped["Status"] = grouped["isFraud"].map({0: "Legitimate", 1: "Fraudulent"})

    fig = px.bar(
        grouped,
        x="type",
        y="Count",
        color="Status",
        barmode="group",
        color_discrete_map={"Legitimate": COLOR_LEGIT, "Fraudulent": COLOR_FRAUD},
        log_y=True,
    )
    fig.update_layout(yaxis_title="Count (Log Scale for Visibility)")
    return _apply_theme(fig, "Fraud vs Legitimate Count by Transaction Type (Log Scale)")


def plot_amount_distribution(df: pd.DataFrame, sample_size: int = 5000) -> go.Figure:
    """Plots box distribution of transaction amounts across classes."""
    plot_df = df
    if len(df) > sample_size:
        # Balanced sampling for readable visual comparison
        legit = df[df["isFraud"] == 0].sample(min(sample_size // 2, len(df[df["isFraud"] == 0])), random_state=42)
        fraud = df[df["isFraud"] == 1]
        plot_df = pd.concat([legit, fraud])

    plot_df = plot_df.copy()
    plot_df["Status"] = plot_df["isFraud"].map({0: "Legitimate", 1: "Fraudulent"})

    fig = px.box(
        plot_df,
        x="Status",
        y="amount",
        color="Status",
        color_discrete_map={"Legitimate": COLOR_LEGIT, "Fraudulent": COLOR_FRAUD},
        log_y=True,
        points="outliers",
    )
    fig.update_layout(yaxis_title="Amount in USD/INR (Log Scale)")
    return _apply_theme(fig, "Transaction Amount Distribution by Class")


def plot_step_trend(df: pd.DataFrame) -> go.Figure:
    """Plots transaction frequency across simulation steps."""
    step_counts = df.groupby("step").size().reset_index(name="Volume")
    fig = px.line(
        step_counts,
        x="step",
        y="Volume",
        color_discrete_sequence=["#38bdf8"],
    )
    fig.update_layout(xaxis_title="Time Step (Hour of Simulation)", yaxis_title="Transaction Count")
    return _apply_theme(fig, "Transaction Volume Trend Across Time Steps")


def plot_confusion_matrix(cm_data: Dict[str, Any], model_title: str) -> go.Figure:
    """Plots interactive heatmap for model confusion matrix."""
    matrix = cm_data.get("matrix", [[cm_data["tn"], cm_data["fp"]], [cm_data["fn"], cm_data["tp"]]])
    tn, fp = matrix[0]
    fn, tp = matrix[1]

    annotations = [
        [f"<b>TN: {tn:,}</b><br>Correct Legit", f"<b>FP: {fp:,}</b><br>False Alarm"],
        [f"<b>FN: {fn:,}</b><br>Missed Fraud", f"<b>TP: {tp:,}</b><br>Caught Fraud"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=["Predicted Legitimate", "Predicted Fraudulent"],
            y=["Actual Legitimate", "Actual Fraudulent"],
            colorscale=[[0, "#F1F5F9"], [0.5, "#93C5FD"], [1, "#3B82F6"]],
            text=annotations,
            texttemplate="%{text}",
            textfont={"size": 13, "color": "#0F172A"},
            showscale=False,
        )
    )
    return _apply_theme(fig, f"Confusion Matrix: {model_title}")


def plot_model_comparison(metrics_dict: Dict[str, Any]) -> go.Figure:
    """Plots multi-bar chart comparing accuracy, precision, recall, F1, and PR-AUC."""
    models_data = metrics_dict.get("models", {})
    categories = ["Accuracy", "Precision", "Recall", "F1 Score", "PR-AUC (Avg Prec)"]

    fig = go.Figure()

    model_colors = {
        "logistic_regression": "#38bdf8",
        "knn": "#a855f7",
        "random_forest": "#10b981",
    }

    model_labels = {
        "logistic_regression": "Logistic Regression",
        "knn": "K-Nearest Neighbors",
        "random_forest": "Random Forest",
    }

    for model_key, model_eval in models_data.items():
        vals = [
            model_eval.get("accuracy", 0.0),
            model_eval.get("precision", 0.0),
            model_eval.get("recall", 0.0),
            model_eval.get("f1_score", 0.0),
            model_eval.get("pr_auc", 0.0) or 0.0,
        ]
        fig.add_trace(
            go.Bar(
                name=model_labels.get(model_key, model_key),
                x=categories,
                y=vals,
                marker_color=model_colors.get(model_key, "#60a5fa"),
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
            )
        )

    fig.update_layout(
        barmode="group",
        yaxis=dict(range=[0, 1.15]),
        yaxis_title="Score (0.0 to 1.0)",
    )
    return _apply_theme(fig, "Model Performance Benchmark Comparison")


def plot_risk_gauge(score_pct: float) -> go.Figure:
    """Creates a sleek risk meter / gauge for single transaction predictions."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score_pct,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "<b>Fraud Risk Score</b>", "font": {"size": 20, "color": "#f8fafc"}},
            number={"suffix": "%", "font": {"size": 28, "color": "#f8fafc"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94a3b8"},
                "bar": {"color": "#38bdf8"},
                "bgcolor": "rgba(255,255,255,0.05)",
                "borderwidth": 1,
                "bordercolor": "rgba(255,255,255,0.1)",
                "steps": [
                    {"range": [0, 20], "color": "rgba(16, 185, 129, 0.35)"},
                    {"range": [20, 50], "color": "rgba(245, 158, 11, 0.35)"},
                    {"range": [50, 100], "color": "rgba(239, 68, 68, 0.45)"},
                ],
                "threshold": {
                    "line": {"color": "#ef4444", "width": 4},
                    "thickness": 0.8,
                    "value": score_pct,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor=PAPER_COLOR,
        font={"color": TEXT_COLOR},
        margin=dict(l=20, r=20, t=40, b=20),
        height=260,
    )
    return fig
