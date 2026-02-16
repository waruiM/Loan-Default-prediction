import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ── Color palette ──
COLORS = {
    "primary": "#667eea",
    "secondary": "#764ba2",
    "accent": "#f093fb",
    "success": "#00d2ff",
    "danger": "#EF553B",
    "seq": px.colors.sequential.Purp,
}
DISCRETE_SEQ = ["#667eea", "#764ba2", "#f093fb", "#00d2ff", "#43e97b",
                "#fa709a", "#fee140", "#30cfd0", "#a18cd1", "#fbc2eb"]


# ───────────────────────── KPI ROW ─────────────────────────
def show_top_kpi(df):
    """Top-level KPI metrics."""
    total_loans = len(df)
    total_default = int(df["Default"].sum())
    default_rate = total_default / total_loans * 100
    avg_loan = df["LoanAmount"].mean()
    avg_rate = df["InterestRate"].mean()
    avg_income = df["Income"].mean()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Loans", f"{total_loans:,}")
    c2.metric("Defaults", f"{total_default:,}")
    c3.metric("Default Rate", f"{default_rate:.2f}%")
    c4.metric("Avg Loan", f"${avg_loan:,.0f}")
    c5.metric("Avg Income", f"${avg_income:,.0f}")


# ───────────────────────── DATA OVERVIEW ─────────────────────────
def show_data_overview(df):
    st.markdown("### 🗂️ Raw Data Preview")
    st.dataframe(df.head(20), use_container_width=True, height=350)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Column Types")
        dtypes_df = (
            pd.DataFrame(df.dtypes, columns=["Type"])
            .reset_index()
            .rename(columns={"index": "Column"})
        )
        dtypes_df["Non-Null"] = df.notnull().sum().values
        st.dataframe(dtypes_df, use_container_width=True, height=300)

    with col2:
        st.markdown("#### Missing Values")
        miss = df.isnull().sum().reset_index()
        miss.columns = ["Column", "Missing"]
        miss["% Missing"] = (miss["Missing"] / len(df) * 100).round(2)
        st.dataframe(miss, use_container_width=True, height=300)

    st.markdown("#### Descriptive Statistics")
    st.dataframe(df.describe().T.style.format("{:.2f}"), use_container_width=True)


# ───────────────────────── UNIVARIATE ─────────────────────────
def show_univariate_analysis(df):
    numerical_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(include="object").columns.tolist()

    # ── Numerical ──
    st.markdown("### 📐 Numerical Distributions")

    selected = st.selectbox("Select a numerical feature", numerical_cols, key="uni_num")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(
            df, x=selected, nbins=60, marginal="box",
            color_discrete_sequence=[COLORS["primary"]],
            title=f"Distribution of {selected}",
        )
        fig.update_layout(template="plotly_white", title_font_size=16)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.violin(
            df, y=selected, box=True, points="outliers",
            color_discrete_sequence=[COLORS["secondary"]],
            title=f"Violin Plot — {selected}",
        )
        fig.update_layout(template="plotly_white", title_font_size=16)
        st.plotly_chart(fig, use_container_width=True)

    # All numerical distributions (small multiples)
    with st.expander("View All Numerical Distributions", expanded=False):
        num_no_target = [c for c in numerical_cols if c != "Default"]
        rows = (len(num_no_target) + 2) // 3
        fig = make_subplots(rows=rows, cols=3,
                            subplot_titles=num_no_target,
                            vertical_spacing=0.08)
        for idx, col in enumerate(num_no_target):
            r, c_pos = divmod(idx, 3)
            fig.add_trace(
                go.Histogram(x=df[col], marker_color=DISCRETE_SEQ[idx % len(DISCRETE_SEQ)],
                             name=col, showlegend=False),
                row=r + 1, col=c_pos + 1,
            )
        fig.update_layout(height=300 * rows, template="plotly_white",
                          title_text="All Numerical Feature Distributions")
        st.plotly_chart(fig, use_container_width=True)

    # ── Categorical ──
    if categorical_cols:
        st.markdown("### 🏷️ Categorical Distributions")
        sel_cat = st.selectbox("Select a categorical feature", categorical_cols, key="uni_cat")

        counts = df[sel_cat].value_counts().reset_index()
        counts.columns = [sel_cat, "Count"]

        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(
                counts, x=sel_cat, y="Count", color=sel_cat,
                color_discrete_sequence=DISCRETE_SEQ,
                title=f"Counts — {sel_cat}",
            )
            fig.update_layout(template="plotly_white", showlegend=False, title_font_size=16)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.pie(
                counts, values="Count", names=sel_cat,
                title=f"Proportions — {sel_cat}",
                color_discrete_sequence=DISCRETE_SEQ,
                hole=0.4,
            )
            fig.update_layout(title_font_size=16)
            st.plotly_chart(fig, use_container_width=True)

        # Categorical vs Default stacked bar
        if "Default" in df.columns:
            st.markdown(f"#### {sel_cat} vs Default Rate")
            cross = pd.crosstab(df[sel_cat], df["Default"], normalize="index").reset_index()
            cross.columns = [sel_cat, "No Default", "Default"]
            fig = px.bar(
                cross, x=sel_cat, y=["No Default", "Default"],
                barmode="stack",
                color_discrete_map={"No Default": "#667eea", "Default": "#EF553B"},
                title=f"Default Proportion by {sel_cat}",
            )
            fig.update_layout(template="plotly_white", yaxis_title="Proportion", title_font_size=16)
            st.plotly_chart(fig, use_container_width=True)


# ───────────────────────── BIVARIATE ─────────────────────────
def show_bivariate_analysis(df):
    numerical_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(include="object").columns.tolist()

    if "Default" in df.columns:
        df = df.copy()
        df["Default_Label"] = df["Default"].map({0: "No Default", 1: "Default"})

    # ── Correlation Heatmap ──
    st.markdown("### 🔥 Correlation Heatmap")
    corr = df[numerical_cols].corr()
    fig = px.imshow(
        corr, text_auto=".2f", aspect="auto",
        color_continuous_scale="RdBu_r",
        title="Feature Correlation Matrix",
    )
    fig.update_layout(height=550, template="plotly_white", title_font_size=16)
    st.plotly_chart(fig, use_container_width=True)

    # ── Scatter Plot Studio ──
    st.markdown("### 🔬 Scatter Plot Studio")
    sc1, sc2, sc3 = st.columns(3)
    x_ax = sc1.selectbox("X-Axis", numerical_cols, index=0, key="biv_x")
    y_ax = sc2.selectbox("Y-Axis", numerical_cols,
                         index=min(1, len(numerical_cols) - 1), key="biv_y")
    color_opts = ["Default_Label"] + categorical_cols + ["None"]
    color_by = sc3.selectbox("Color By", color_opts, key="biv_c")
    color = None if color_by == "None" else color_by

    fig = px.scatter(
        df, x=x_ax, y=y_ax, color=color, opacity=0.5,
        color_discrete_sequence=DISCRETE_SEQ,
        title=f"{x_ax} vs {y_ax}",
    )
    fig.update_layout(template="plotly_white", title_font_size=16)
    st.plotly_chart(fig, use_container_width=True)

    # ── Box Plots vs Target ──
    if "Default" in df.columns:
        st.markdown("### 📦 Feature Distribution by Default Status")
        feat = st.selectbox("Feature", numerical_cols, key="biv_box")
        fig = px.box(
            df, x="Default_Label", y=feat, color="Default_Label",
            color_discrete_map={"No Default": "#667eea", "Default": "#EF553B"},
            title=f"{feat} by Default Status",
            points="outliers",
        )
        fig.update_layout(template="plotly_white", title_font_size=16, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # ── Pair Plot (small multiples) ──
    with st.expander("Pair-wise Scatter Matrix (top features)", expanded=False):
        top_feats = [c for c in numerical_cols if c != "Default"][:5]
        fig = px.scatter_matrix(
            df, dimensions=top_feats,
            color="Default_Label" if "Default" in df.columns else None,
            color_discrete_map={"No Default": "#667eea", "Default": "#EF553B"},
            opacity=0.4,
            title="Pair Plot of Top Features",
        )
        fig.update_layout(height=800, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    # ── Grouped bar chart: mean of features by default ──
    if "Default" in df.columns:
        st.markdown("### 📊 Average Feature Values by Default Status")
        num_no_target = [c for c in numerical_cols if c != "Default"]
        means = df.groupby("Default_Label")[num_no_target].mean().T.reset_index()
        means.columns = ["Feature", "No Default", "Default"]
        fig = px.bar(
            means, x="Feature", y=["No Default", "Default"],
            barmode="group",
            color_discrete_map={"No Default": "#667eea", "Default": "#EF553B"},
            title="Mean Feature Values by Default",
        )
        fig.update_layout(template="plotly_white", title_font_size=16)
        st.plotly_chart(fig, use_container_width=True)


# ───────────────────────── MAIN EDA PAGE ─────────────────────────
def show_eda_page(data):
    st.markdown("# 📊 Exploratory Data Analysis")
    st.markdown(
        "<p style='color:#888;font-size:1.05rem;margin-bottom:20px;'>"
        "Interactively explore the loan dataset with rich visualizations.</p>",
        unsafe_allow_html=True,
    )

    show_top_kpi(data)
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs([
        "🗂️ Data Overview",
        "📐 Univariate Analysis",
        "🔬 Bivariate & Multivariate"
    ])

    with tab1:
        show_data_overview(data)
    with tab2:
        show_univariate_analysis(data)
    with tab3:
        show_bivariate_analysis(data)
