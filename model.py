import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc,
)
from sklearn.impute import SimpleImputer


DISCRETE_SEQ = ["#667eea", "#764ba2", "#f093fb", "#00d2ff", "#43e97b",
                "#fa709a", "#fee140", "#30cfd0", "#a18cd1", "#fbc2eb"]

MODEL_OPTIONS = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
}


# ───────────────────────── PREPROCESSING & TRAINING ─────────────────────────
def build_pipeline(model, numerical_cols, categorical_cols):
    """Builds an sklearn Pipeline with preprocessing + model."""
    num_tf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_tf = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_tf, numerical_cols),
        ("cat", cat_tf, categorical_cols),
    ])
    return Pipeline([("preprocessor", preprocessor), ("classifier", model)])


def preprocess_and_train(df, model_name, test_size):
    """Train selected model and return artefacts."""
    X = df.drop(columns=["Default"])
    y = df["Default"]

    numerical_cols = X.select_dtypes(include="number").columns.tolist()
    categorical_cols = X.select_dtypes(include="object").columns.tolist()

    pipe = build_pipeline(MODEL_OPTIONS[model_name], numerical_cols, categorical_cols)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    with st.spinner(f"Training **{model_name}**… this may take a moment."):
        pipe.fit(X_train, y_train)

    return pipe, X_train, X_test, y_train, y_test, numerical_cols, categorical_cols


# ───────────────────────── EVALUATION ─────────────────────────
def show_metrics(model, X_test, y_test, numerical_cols, categorical_cols):
    """Display comprehensive evaluation metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    # KPI row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy", f"{acc:.2%}")
    k2.metric("Precision", f"{prec:.2%}")
    k3.metric("Recall", f"{rec:.2%}")
    k4.metric("F1 Score", f"{f1:.2%}")

    st.markdown("---")

    col1, col2 = st.columns(2)

    # Confusion matrix
    with col1:
        st.markdown("#### Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        labels = ["No Default", "Default"]
        fig = ff.create_annotated_heatmap(
            z=cm, x=labels, y=labels,
            colorscale="Purp", showscale=True,
        )
        fig.update_layout(
            xaxis_title="Predicted", yaxis_title="Actual",
            template="plotly_white", height=400,
        )
        # fix axis direction
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)

    # ROC curve
    with col2:
        st.markdown("#### ROC Curve")
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr, mode="lines", fill="tozeroy",
            line=dict(color="#667eea", width=2),
            name=f"AUC = {roc_auc:.3f}",
        ))
        fig.add_shape(type="line", line=dict(dash="dash", color="#ccc"),
                      x0=0, x1=1, y0=0, y1=1)
        fig.update_layout(
            xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
            template="plotly_white", height=400,
            legend=dict(x=0.6, y=0.1),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Classification report
    st.markdown("#### Classification Report")
    report = classification_report(y_test, y_pred, output_dict=True)
    st.dataframe(
        pd.DataFrame(report).transpose().style.format("{:.3f}"),
        use_container_width=True,
    )

    # Feature importance (tree-based only)
    clf = model.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        st.markdown("#### 🌟 Feature Importance")
        preprocessor = model.named_steps["preprocessor"]
        # get feature names after transform
        try:
            feat_names = preprocessor.get_feature_names_out()
        except Exception:
            num_names = numerical_cols
            ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
            cat_names = list(ohe.get_feature_names_out(categorical_cols))
            feat_names = num_names + cat_names

        importances = clf.feature_importances_
        imp_df = pd.DataFrame({"Feature": feat_names, "Importance": importances})
        imp_df = imp_df.sort_values("Importance", ascending=True).tail(15)

        fig = px.bar(
            imp_df, x="Importance", y="Feature", orientation="h",
            color="Importance", color_continuous_scale="Purp",
            title="Top 15 Feature Importances",
        )
        fig.update_layout(template="plotly_white", height=500, title_font_size=16,
                          yaxis_title="", coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)


# ───────────────────────── PREDICTION PLAYGROUND ─────────────────────────
def prediction_form(model, df):
    st.markdown("### 🔮 Predict Default Risk")
    st.markdown(
        "<p style='color:#888;'>Fill in applicant details below, then click <b>Predict</b>.</p>",
        unsafe_allow_html=True,
    )

    X = df.drop(columns=["Default"])
    input_data = {}

    cols = st.columns(3)
    for i, col_name in enumerate(X.columns):
        c = cols[i % 3]
        if X[col_name].dtype == "object":
            input_data[col_name] = c.selectbox(col_name, sorted(X[col_name].unique()), key=f"pred_{col_name}")
        else:
            mean_v = float(X[col_name].mean())
            min_v = float(X[col_name].min())
            max_v = float(X[col_name].max())
            input_data[col_name] = c.slider(
                col_name, min_value=min_v, max_value=max_v, value=mean_v,
                key=f"pred_{col_name}",
            )

    if st.button("🚀 Predict", key="predict_btn"):
        inp = pd.DataFrame([input_data])
        pred = model.predict(inp)[0]
        prob = model.predict_proba(inp)[0][1]

        st.markdown("---")
        r1, r2 = st.columns([1, 2])
        with r1:
            if pred == 1:
                st.error(f"### ⚠️ High Risk\nDefault probability: **{prob:.1%}**")
            else:
                st.success(f"### ✅ Low Risk\nDefault probability: **{prob:.1%}**")
        with r2:
            # probability gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                title={"text": "Default Probability (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#764ba2"},
                    "steps": [
                        {"range": [0, 30], "color": "#d4edda"},
                        {"range": [30, 60], "color": "#fff3cd"},
                        {"range": [60, 100], "color": "#f8d7da"},
                    ],
                },
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)


# ───────────────────────── MAIN MODEL PAGE ─────────────────────────
def show_model_page(df):
    st.markdown("# 🤖 Machine Learning Modeling")
    st.markdown(
        "<p style='color:#888;font-size:1.05rem;margin-bottom:20px;'>"
        "Train, evaluate, and use a classifier to predict loan defaults.</p>",
        unsafe_allow_html=True,
    )

    # Session state
    for key in ("model", "X_test", "y_test", "num_cols", "cat_cols", "trained_name"):
        if key not in st.session_state:
            st.session_state[key] = None

    # Settings
    st.markdown("### ⚙️ Model Settings")
    s1, s2 = st.columns(2)
    model_name = s1.selectbox("Algorithm", list(MODEL_OPTIONS.keys()))
    test_size = s2.slider("Test Size", 0.1, 0.4, 0.2, 0.05)

    if st.button("🚀 Train Model", key="train_btn"):
        pipe, X_train, X_test, y_train, y_test, num_c, cat_c = preprocess_and_train(
            df, model_name, test_size
        )
        st.session_state.model = pipe
        st.session_state.X_test = X_test
        st.session_state.y_test = y_test
        st.session_state.num_cols = num_c
        st.session_state.cat_cols = cat_c
        st.session_state.trained_name = model_name
        st.success(f"✅ **{model_name}** trained on {len(X_train):,} samples!")

    if st.session_state.model is not None:
        st.markdown("---")
        tab1, tab2 = st.tabs(["📈 Evaluation", "🔮 Prediction Playground"])

        with tab1:
            show_metrics(
                st.session_state.model,
                st.session_state.X_test,
                st.session_state.y_test,
                st.session_state.num_cols,
                st.session_state.cat_cols,
            )
        with tab2:
            prediction_form(st.session_state.model, df)
    else:
        st.info("👆 Select an algorithm and click **Train Model** to get started.")
