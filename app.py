# app.py
import os
from datetime import datetime
from typing import Optional

import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import altair as alt
import joblib

# ------------------------------
# PAGE CONFIG & BASIC STYLING
# ------------------------------
st.set_page_config(
    page_title="Heart Health Risk Assistant",
    page_icon="❤️",
    layout="centered",
)

# Custom CSS for a cleaner look
st.markdown(
    """
    <style>
    :root {
        --primary: #2563eb;
        --primary-soft: rgba(37, 99, 235, 0.08);
        --primary-gradient: linear-gradient(135deg, #2563eb 0%, #4f46e5 40%, #0ea5e9 100%);
        --accent: #f97316;
        --bg: #0f172a;
        --bg-elevated: #020617;
        --card-bg: rgba(15, 23, 42, 0.94);
        --text-dark: #e5e7eb;
        --text-muted: #9ca3af;
        --border-subtle: rgba(148, 163, 184, 0.3);
        --border-strong: rgba(148, 163, 184, 0.6);
        --radius-lg: 1.25rem;
        --radius-md: 0.9rem;
        --shadow-soft: 0 18px 45px rgba(15, 23, 42, 0.55);
    }

    html, body, [class*="st-"] {
        color: var(--text-dark);
        font-family: system-ui, -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 0% 0%, rgba(59, 130, 246, 0.24), transparent 55%),
            radial-gradient(circle at 100% 0%, rgba(56, 189, 248, 0.2), transparent 55%),
            radial-gradient(circle at 0% 100%, rgba(79, 70, 229, 0.22), transparent 55%),
            radial-gradient(circle at 100% 100%, rgba(248, 113, 113, 0.12), transparent 55%),
            linear-gradient(145deg, #020617 0%, #020617 40%, #020617 100%);
        color: var(--text-dark);
    }

    #MainMenu, footer, header {visibility: hidden;}

    .glass-panel {
        border-radius: var(--radius-lg);
        padding: 1.5rem 1.75rem;
        background: radial-gradient(circle at top left, rgba(59,130,246,0.13), transparent 55%)
                    radial-gradient(circle at bottom right, rgba(79,70,229,0.18), transparent 60%),
                    var(--card-bg);
        backdrop-filter: blur(18px) saturate(140%);
        border: 1px solid var(--border-subtle);
        box-shadow: var(--shadow-soft);
        margin-bottom: 1.5rem;
    }

    .hero {
        text-align: center;
        padding: 2.3rem 1.5rem 2.1rem;
        border-radius: 1.6rem;
        background-image: radial-gradient(circle at 0% 0%, rgba(34,197,235,0.25), transparent 60%),
                          radial-gradient(circle at 100% 0%, rgba(129,140,248,0.36), transparent 60%),
                          var(--primary-gradient);
        color: white;
        box-shadow: 0 30px 80px rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(191, 219, 254, 0.5);
    }

    .hero h1 {
        font-size: clamp(2.05rem, 3.5vw, 2.7rem);
        margin-bottom: 0.35rem;
        font-weight: 650;
        letter-spacing: 0.02em;
    }

    .hero p {
        max-width: 620px;
        margin: 0 auto;
        font-size: 0.98rem;
        color: rgba(241,245,249,0.92);
    }

    .stat-pill {
        border-radius: 999px;
        padding: 0.9rem 1.05rem;
        border: 1px solid rgba(226, 232, 240, 0.6);
        background: linear-gradient(135deg, rgba(15,23,42,0.4), rgba(15,23,42,0.15));
        color: #e5e7eb;
        font-weight: 500;
        text-align: left;
        min-width: 155px;
    }

    .pill-label {
        display: block;
        font-size: 0.78rem;
        opacity: 0.78;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    .pill-value {
        font-size: 1.22rem;
        letter-spacing: 0.04em;
    }

    .card {
        padding: 1.4rem 1.6rem;
        border-radius: var(--radius-md);
        background: radial-gradient(circle at 0% 0%, rgba(37,99,235,0.1), transparent 55%),
                    radial-gradient(circle at 100% 100%, rgba(15,118,110,0.08), transparent 55%),
                    rgba(15,23,42,0.96);
        border: 1px solid var(--border-subtle);
        box-shadow: 0 18px 40px rgba(15, 23, 42, 0.7);
        margin-bottom: 1.25rem;
    }

    .card-header {
        font-size: 1.02rem;
        font-weight: 600;
        margin-bottom: 0.35rem;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        color: #e5e7eb;
    }

    .small-muted {
        color: var(--text-muted);
        font-size: 0.86rem;
    }

    .cta-btn {
        padding: 0.78rem 1rem;
        border-radius: 999px;
        width: 100%;
        color: white;
        font-weight: 600;
        font-size: 0.96rem;
        border: 1px solid rgba(191, 219, 254, 0.55);
        background-image: linear-gradient(135deg, #22c55e 0%, #16a34a 32%, #0ea5e9 100%);
        box-shadow: 0 16px 45px rgba(34, 197, 94, 0.45);
        transition: transform 120ms ease-out, box-shadow 120ms ease-out, filter 120ms ease-out;
    }

    .cta-btn:hover {
        filter: brightness(1.04);
        transform: translateY(-1px);
        box-shadow: 0 22px 55px rgba(34, 197, 94, 0.6);
    }

    .insight-chip {
        border-radius: 999px;
        padding: 0.55rem 0.9rem;
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid var(--border-subtle);
        margin-bottom: 0.4rem;
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        color: var(--text-muted);
        font-size: 0.88rem;
    }

    .risk-progress .stProgress > div > div > div {
        background-image: linear-gradient(120deg, #22c55e 0%, #eab308 50%, #ef4444 100%);
    }

    .history-tag {
        display: inline-flex;
        padding: 0.42rem 0.85rem;
        border-radius: 999px;
        background: rgba(15,23,42,0.35);
        color: #bfdbfe;
        font-weight: 500;
        margin-bottom: 0.7rem;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        border: 1px solid rgba(191, 219, 254, 0.5);
    }

    /* Tabs styling */
    .stTabs [role="tablist"] {
        gap: 0.25rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.4);
    }

    .stTabs [role="tab"] {
        padding: 0.5rem 1.1rem;
        border-radius: 999px;
        border: 1px solid transparent;
        color: var(--text-muted);
        font-size: 0.9rem;
        font-weight: 500;
    }

    .stTabs [aria-selected="true"] {
        background: var(--primary-soft);
        border-color: rgba(37, 99, 235, 0.75);
        color: #e5edff;
    }

    /* Form controls: labels & inputs */
    label {
        font-size: 0.86rem;
        font-weight: 500;
        color: var(--text-muted);
    }

    .stNumberInput input, .stTextInput input, .stSelectbox div[data-baseweb="select"], .stSlider > div > div {
        border-radius: 0.7rem !important;
        border: 1px solid rgba(148, 163, 184, 0.5);
        background: rgba(15, 23, 42, 0.9);
        color: var(--text-dark);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

LOG_FILE = "predictions_log.csv"  # For tracking history

# ------------------------------
# LOAD & TRAIN MODEL
# ------------------------------
@st.cache_resource
def train_model():
    """
    First try to load saved artifact at models/pipeline_artifact.joblib.
    If not present, train from the UCI CSV (original behavior).
    Returns:
      model, scaler, feature_columns, train_acc, test_acc, categorical_cols
    """
    ARTIFACT_PATH = "models/pipeline_artifact.joblib"
    if os.path.exists(ARTIFACT_PATH):
        try:
            artifact = joblib.load(ARTIFACT_PATH)
            model = artifact["model"]
            scaler = artifact["scaler"]
            feature_cols = artifact["feature_columns"]
            categorical_cols = artifact.get(
                "categorical_cols", ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
            )
            # we don't have train/test accuracy in artifact — set None
            return model, scaler, feature_cols, None, None, categorical_cols
        except Exception as e:
            # fallback to training if artifact load fails
            st.warning(f"Failed to load model artifact ({e}). Training from source...")
    # fallback training (original)
    DATA_URL = "https://raw.githubusercontent.com/amankharwal/Website-data/master/heart.csv"
    df = pd.read_csv(DATA_URL)

    X = df.drop("target", axis=1)
    y = df["target"]

    # Categorical columns in this dataset
    categorical_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

    # One-hot encode
    X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Logistic Regression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # Quick evaluation
    train_acc = accuracy_score(y_train, model.predict(X_train_scaled))
    test_acc = accuracy_score(y_test, model.predict(X_test_scaled))

    return model, scaler, X_encoded.columns, train_acc, test_acc, categorical_cols


model, scaler, feature_cols, train_acc, test_acc, categorical_cols = train_model()


# ------------------------------
# HELPERS
# ------------------------------
def categorize_risk(prob):
    if prob < 0.33:
        return "Low"
    elif prob < 0.66:
        return "Moderate"
    else:
        return "High"


def compute_bmi(weight_kg, height_cm):
    if height_cm <= 0:
        return None, "Invalid height"
    height_m = height_cm / 100.0
    bmi = weight_kg / (height_m ** 2)
    if bmi < 18.5:
        category = "Underweight"
    elif bmi < 25:
        category = "Normal"
    elif bmi < 30:
        category = "Overweight"
    else:
        category = "Obese"
    return bmi, category


def save_prediction_log(
    name,
    bmi,
    bmi_cat,
    age,
    sex,
    trestbps,
    chol,
    thalach,
    pred_class,
    prob_heart,
    risk_category,
    extra_dict,
):
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "name": name,
        "age": age,
        "sex": sex,
        "trestbps": trestbps,
        "chol": chol,
        "thalach": thalach,
        "bmi": bmi,
        "bmi_category": bmi_cat,
        "predicted_class": pred_class,
        "prob_heart_disease": prob_heart,
        "risk_category": risk_category,
    }
    row.update(extra_dict)

    df_row = pd.DataFrame([row])

    if os.path.exists(LOG_FILE):
        df_old = pd.read_csv(LOG_FILE)
        df_new = pd.concat([df_old, df_row], ignore_index=True)
    else:
        df_new = df_row

    df_new.to_csv(LOG_FILE, index=False)


def load_history(name: Optional[str] = None):
    if not os.path.exists(LOG_FILE):
        return None

    df = pd.read_csv(LOG_FILE)
    if name and name.strip():
        df = df[df["name"].str.lower() == name.strip().lower()]
    return df if not df.empty else None


def build_sample_df(inputs):
    sample_df = pd.DataFrame([inputs])
    sample_encoded = pd.get_dummies(sample_df, columns=categorical_cols, drop_first=True)
    sample_encoded = sample_encoded.reindex(columns=feature_cols, fill_value=0)
    return sample_encoded


def render_hero_section(train_acc, test_acc):
    # Format accuracies safely — if None show 'N/A'
    def fmt(acc):
        return f"{acc:.1%}" if (acc is not None) else "N/A"

    st.markdown(
        f"""
        <section class="hero">
            <span class="history-tag">AI Health Copilot</span>
            <h1>Heart Health Risk Assistant</h1>
            <p>
                An interactive ML companion that transforms clinical readings into
                actionable, human friendly insights. Designed for students, clinicians-in-training,
                and curious minds.
            </p>
            <div style="display:flex; gap:1rem; justify-content:center; flex-wrap:wrap; margin-top:1.5rem;">
                <div class="stat-pill">
                    <span class="pill-label">Accuracy • Test</span>
                    <span class="pill-value">{fmt(test_acc)}</span>
                </div>
                <div class="stat-pill">
                    <span class="pill-label">Accuracy • Train</span>
                    <span class="pill-value">{fmt(train_acc)}</span>
                </div>
                <div class="stat-pill">
                    <span class="pill-label">Realtime Predictions</span>
                    <span class="pill-value">~1 sec</span>
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_engagement_row():
    col1, col2, col3 = st.columns(3)
    col1.metric("Dataset Records", "303", "UCI archive")
    col2.metric("Features Processed", f"{len(feature_cols)}")
    col3.metric("Last Trained", datetime.now().strftime("%b %d, %Y"))


def render_wellness_tips():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-header">Wellness Focus Areas</div>', unsafe_allow_html=True)
    tips = [
        ("🫀 Cardiovascular Fitness", "150 mins of moderate activity or 75 mins of vigorous exercise weekly can improve heart health."),
        ("🥗 Nutrient Dense Plate", "Aim for colorful veggies, lean protein, and healthy fats to maintain a balanced lipid profile."),
        ("🧘 Stress Hygiene", "Mindfulness, sleep hygiene, and breaks can reduce chronic stress that burdens the heart.")
    ]
    for title, detail in tips:
        st.write(f"**{title}** — {detail}")
    st.caption("These are generic lifestyle nudges. Always consult certified professionals for personalized routines.")
    st.markdown('</div>', unsafe_allow_html=True)


render_hero_section(train_acc, test_acc)
with st.container():
    with st.columns([3, 2])[0]:
        render_engagement_row()
st.markdown("")

# ------------------------------
# MAIN LAYOUT: TABS IN GLASS PANEL
# ------------------------------
with st.container():
    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    tab_assess, tab_history = st.tabs(["🩺 Risk Assessment", "📊 My History"])

# ------------------------------
# TAB 1: ASSESSMENT
# ------------------------------
with tab_assess:
    left_col, right_col = st.columns([3, 2], gap="large")

    with left_col:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-header">Patient Information</div>', unsafe_allow_html=True)
        st.markdown('<p class="small-muted">Basic demographics and body metrics for BMI calculation.</p>', unsafe_allow_html=True)

        name = st.text_input("Name (for history tracking)", value="")
        col_info1, col_info2 = st.columns(2)
        with col_info1:
            height_cm = st.number_input("Height (cm)", min_value=100, max_value=250, value=170)
        with col_info2:
            weight_kg = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=70.0)

        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-header">Clinical Parameters</div>', unsafe_allow_html=True)
        st.markdown('<p class="small-muted">These fields mirror the UCI heart-disease dataset feature space.</p>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            age = st.slider("Age (years)", 18, 90, 50)
            sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
            cp = st.selectbox(
                "Chest Pain Type (cp)",
                options=[0, 1, 2, 3],
                format_func=lambda x: {
                    0: "Typical angina",
                    1: "Atypical angina",
                    2: "Non-anginal pain",
                    3: "Asymptomatic",
                }[x],
            )
            trestbps = st.slider("Resting Blood Pressure (mm Hg)", 80, 200, 130)
            chol = st.slider("Serum Cholesterol (mg/dl)", 100, 600, 240)
            fbs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dl (fbs)",
                options=[0, 1],
                format_func=lambda x: "False (≤ 120)" if x == 0 else "True (> 120)",
            )

        with col2:
            restecg = st.selectbox(
                "Resting ECG (restecg)",
                options=[0, 1, 2],
                format_func=lambda x: {
                    0: "Normal",
                    1: "ST-T wave abnormality",
                    2: "Left ventricular hypertrophy",
                }[x],
            )
            thalach = st.slider("Max Heart Rate Achieved (thalach)", 60, 220, 150)
            exang = st.selectbox(
                "Exercise Induced Angina (exang)",
                options=[0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes",
            )
            oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 6.5, 1.0, step=0.1)
            slope = st.selectbox(
                "Slope of Peak Exercise ST Segment (slope)",
                options=[0, 1, 2],
                format_func=lambda x: {
                    0: "Upsloping",
                    1: "Flat",
                    2: "Downsloping",
                }[x],
            )
            ca = st.selectbox("Number of Major Vessels (ca)", options=[0, 1, 2, 3])
            thal = st.selectbox(
                "Thalassemia (thal)",
                options=[0, 1, 2, 3],
                format_func=lambda x: {
                    0: "Unknown",
                    1: "Normal",
                    2: "Fixed defect",
                    3: "Reversible defect",
                }[x],
            )

        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<div style='margin-top:0.8rem;'>", unsafe_allow_html=True)
        submitted = st.button("🔍 Run ML Assessment", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-header">Live Assessment Summary</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="small-muted">Run the model to view probability, risk band and BMI insights for this profile.</p>',
            unsafe_allow_html=True,
        )

        if submitted:
            # Build input for model
            inputs = {
                "age": age,
                "sex": sex,
                "cp": cp,
                "trestbps": trestbps,
                "chol": chol,
                "fbs": fbs,
                "restecg": restecg,
                "thalach": thalach,
                "exang": exang,
                "oldpeak": oldpeak,
                "slope": slope,
                "ca": ca,
                "thal": thal,
            }

            X_sample = build_sample_df(inputs)
            X_sample_scaled = scaler.transform(X_sample)

            prob_heart = float(model.predict_proba(X_sample_scaled)[0, 1])
            pred_class = int(model.predict(X_sample_scaled)[0])
            risk_category = categorize_risk(prob_heart)

            bmi, bmi_cat = compute_bmi(weight_kg, height_cm)

            col_res1, col_res2 = st.columns([2, 1])

            with col_res1:
                st.write(
                    f"**Prediction:** "
                    f"{'🟥 Heart Disease likely' if pred_class == 1 else '🟩 No Heart Disease indicated'}"
                )
                st.write(f"**Estimated probability of heart disease:** `{prob_heart:.1%}`")

                st.write("**Risk Level:**")
                st.progress(min(max(prob_heart, 0.0), 1.0))

                if risk_category == "Low":
                    st.success("Low risk (model estimate)")
                elif risk_category == "Moderate":
                    st.warning("Moderate risk (model estimate)")
                else:
                    st.error("High risk (model estimate)")

            with col_res2:
                if bmi is not None:
                    st.metric("BMI", f"{bmi:.1f}", label_visibility="visible")
                    st.write(f"**Category:** {bmi_cat}")
                else:
                    st.metric("BMI", "N/A")

            st.info(
                "This is an ML-based educational estimate, **not** a diagnosis. "
                "Please consult a health professional for medical advice."
            )

            st.markdown('<hr style="border-color: rgba(148,163,184,0.35); margin: 1rem 0;">', unsafe_allow_html=True)

            st.markdown('<div class="card-header">Quick Health Insights</div>', unsafe_allow_html=True)
            st.markdown('<p class="small-muted">Simple rules based on typical ranges, not medical guidelines.</p>', unsafe_allow_html=True)

            insights = []

            if trestbps > 140:
                insights.append("Resting blood pressure is on the higher side ( > 140 mm Hg ).")
            if chol > 240:
                insights.append("Cholesterol level is in a high range ( > 240 mg/dl ).")
            if bmi is not None and bmi_cat in ["Overweight", "Obese"]:
                insights.append("BMI suggests overweight/obesity; regular activity and diet changes may help.")
            if exang == 1:
                insights.append("You reported exercise-induced angina; this should be discussed with a doctor.")

            if not insights:
                insights.append(
                    "Your inputs do not flag extreme ranges, but only a doctor can properly assess your health."
                )

            for line in insights:
                st.markdown(f"<div class='insight-chip'>⚪ {line}</div>", unsafe_allow_html=True)

            st.caption(
                "These insights are rough, educational hints only. "
                "They do not replace professional medical evaluation."
            )

            extra_for_log = {
                "cp": cp,
                "fbs": fbs,
                "restecg": restecg,
                "exang": exang,
                "oldpeak": oldpeak,
                "slope": slope,
                "ca": ca,
                "thal": thal,
            }

            save_prediction_log(
                name=name if name else "Anonymous",
                bmi=bmi,
                bmi_cat=bmi_cat,
                age=age,
                sex=sex,
                trestbps=trestbps,
                chol=chol,
                thalach=thalach,
                pred_class=pred_class,
                prob_heart=prob_heart,
                risk_category=risk_category,
                extra_dict=extra_for_log,
            )
        else:
            st.write("Configure the patient profile on the left, then run the ML assessment to see results here.")

        st.markdown('</div>', unsafe_allow_html=True)

    render_wellness_tips()

# ------------------------------
# TAB 2: HISTORY
# ------------------------------
with tab_history:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-header">View Past Assessments</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="small-muted">Filter by name (optional). Leave empty to see all saved records on this device.</p>',
        unsafe_allow_html=True,
    )

    hist_name = st.text_input("Filter by name (same as used in assessment):", value="")
    show_btn = st.button("🔄 Load History")

    if show_btn:
        history_df = load_history(hist_name if hist_name else None)

        if history_df is None:
            st.write("No previous records found.")
        else:
            history_df = history_df.sort_values("timestamp", ascending=False)
            history_df["timestamp_dt"] = pd.to_datetime(history_df["timestamp"], errors="coerce")

            st.write(
                "Showing history for "
                + (f"**{hist_name}**" if hist_name.strip() else "**all users**")
            )

            col_hist1, col_hist2, col_hist3 = st.columns(3)
            col_hist1.metric("Records stored", len(history_df))
            col_hist2.metric(
                "Avg. probability",
                f"{history_df['prob_heart_disease'].mean():.1%}" if "prob_heart_disease" in history_df else "N/A",
            )
            high_risk = (history_df["risk_category"] == "High").sum() if "risk_category" in history_df else 0
            col_hist3.metric("High risk cases", int(high_risk))

            display_df = history_df.drop(columns=["timestamp_dt"])
            st.dataframe(display_df, use_container_width=True)

            if history_df["timestamp_dt"].notna().any():
                chart_df = history_df.dropna(subset=["timestamp_dt"])
                chart_df = chart_df.sort_values("timestamp_dt")

                if "prob_heart_disease" in chart_df:
                    chart = (
                        alt.Chart(chart_df)
                        .mark_line(point=True)
                        .encode(
                            x=alt.X("timestamp_dt:T", title="Timestamp"),
                            y=alt.Y("prob_heart_disease:Q", title="Predicted probability"),
                            tooltip=["timestamp", "prob_heart_disease", "risk_category"],
                            color=alt.value("#ff5660"),
                        )
                        .properties(height=280)
                    )
                    st.altair_chart(chart, use_container_width=True)

# Close glass panel container
    st.markdown('</div>', unsafe_allow_html=True)

# ------------------------------
# FOOTER
# ------------------------------
st.markdown("")
st.caption(
    "Project: Heart Disease Risk Assessment & Tracking System using Machine Learning · "
    "Built with Streamlit (Educational Use Only)"
)
