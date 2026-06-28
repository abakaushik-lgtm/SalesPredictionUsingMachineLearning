import streamlit as st
import pandas as pd
import numpy as np
import os
import datetime
import utils
import plotly.express as px
import plotly.graph_objects as go

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Sales Dynamics Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- GLOBAL STYLING (GLASSMORPHISM & PREMIUM AESTHETIC) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    /* Root font override */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Elegant Title Styling */
    .app-title {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(135deg, #3B82F6 0%, #10B981 50%, #8B5CF6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 2px 2px 10px rgba(0,0,0,0.05);
        margin-bottom: 5px;
    }
    .app-subtitle {
        font-size: 1.2rem;
        font-weight: 400;
        color: #6B7280;
        margin-bottom: 25px;
    }
    
    /* Glassmorphic Metrics Card */
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.08);
        transition: transform 0.3s ease, border-color 0.3s ease;
        text-align: center;
        margin-bottom: 15px;
    }
    .glass-card:hover {
        transform: translateY(-5px);
        border-color: rgba(59, 130, 246, 0.4);
        box-shadow: 0 10px 40px 0 rgba(59, 130, 246, 0.15);
    }
    .glass-value {
        font-size: 24px;
        font-weight: 700;
        color: #3B82F6;
        margin-top: 5px;
    }
    .glass-title {
        font-size: 13px;
        font-weight: 500;
        color: #8E9AA6;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .glass-icon {
        font-size: 22px;
        margin-bottom: 8px;
    }
    
    /* Result prediction card */
    .prediction-card {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.1) 0%, rgba(16, 185, 129, 0.1) 100%);
        border: 2px solid rgba(59, 130, 246, 0.2);
        border-radius: 20px;
        padding: 30px;
        text-align: center;
        box-shadow: 0 12px 40px 0 rgba(59, 130, 246, 0.1);
        margin: 20px 0px;
    }
    .prediction-val {
        font-size: 3.5rem;
        font-weight: 800;
        color: #10B981;
        margin: 10px 0;
    }
    
    /* Custom Sidebar styling */
    .css-1633qao {
        background-color: #0F172A;
    }
</style>
""", unsafe_allow_html=True)

# --- SESSION STATE INITIALIZATION ---
if 'raw_df' not in st.session_state:
    st.session_state.raw_df = None
if 'cleaned_df' not in st.session_state:
    st.session_state.cleaned_df = None
if 'clean_info' not in st.session_state:
    st.session_state.clean_info = None
if 'trained_models' not in st.session_state:
    st.session_state.trained_models = None
if 'metrics_df' not in st.session_state:
    st.session_state.metrics_df = None
if 'best_model_name' not in st.session_state:
    st.session_state.best_model_name = None
if 'best_model' not in st.session_state:
    st.session_state.best_model = None
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'theme_mode' not in st.session_state:
    st.session_state.theme_mode = 'dark'

# --- LOAD SAMPLE DATA BY DEFAULT ---
def load_default_data():
    sample_path = 'dataset/Advertising.csv'
    if os.path.exists(sample_path):
        df = utils.load_data(sample_path)
        st.session_state.raw_df = df
        cleaned, info = utils.clean_data(df)
        st.session_state.cleaned_df = cleaned
        st.session_state.clean_info = info
        
        # Train models automatically on load
        trained, metrics, best_name, best_model, X_train, X_test, y_train, y_test = utils.train_and_evaluate_models(cleaned)
        st.session_state.trained_models = trained
        st.session_state.metrics_df = metrics
        st.session_state.best_model_name = best_name
        st.session_state.best_model = best_model
        st.session_state.X_train = X_train
        st.session_state.X_test = X_test
        st.session_state.y_train = y_train
        st.session_state.y_test = y_test

if st.session_state.raw_df is None:
    load_default_data()

# --- SIDEBAR INTERFACES ---
st.sidebar.markdown("## 📈 Navigation")
menu = st.sidebar.radio(
    "Select a section:",
    [
        "Dashboard Overview",
        "Dataset Explorer",
        "Data Cleaning",
        "Exploratory Data Analysis (EDA)",
        "Correlation Analysis",
        "Model Training",
        "Model Comparison",
        "Sales Prediction",
        "Prediction History",
        "Project Information"
    ]
)

# Custom color theme selector
st.sidebar.markdown("---")
st.sidebar.markdown("### 🎨 Visual Theme")
theme_select = st.sidebar.selectbox("Choose visual color scheme:", ["Dark Mode", "Light Mode"])
st.session_state.theme_mode = 'dark' if theme_select == "Dark Mode" else 'light'

st.sidebar.markdown("---")
st.sidebar.info("""
**Dataset Details:**
Advertising spend on TV, Radio, and Newspaper channels with the corresponding Sales units.
""")

# --- MAIN DASHBOARD PAGES ---

# Title header block
st.markdown('<div class="app-title">Sales Prediction Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">Machine Learning modeling for marketing attribution and sales forecasting</div>', unsafe_allow_html=True)

# ----------------- 1. DASHBOARD OVERVIEW -----------------
if menu == "Dashboard Overview":
    st.markdown("### 📊 Overview & Insights")
    
    # KPI Grid
    kpi = utils.get_kpis(st.session_state.cleaned_df)
    b_model = st.session_state.best_model_name if st.session_state.best_model_name else "N/A"
    
    if st.session_state.metrics_df is not None:
        b_r2 = f"{st.session_state.metrics_df[st.session_state.metrics_df['Model'] == b_model]['R2'].values[0]:.4f}"
    else:
        b_r2 = "N/A"
        
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="glass-card">
            <div class="glass-icon">📂</div>
            <div class="glass-title">Total Records</div>
            <div class="glass-value">{kpi['total_records']}</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="glass-card">
            <div class="glass-icon">💵</div>
            <div class="glass-title">Avg TV Spend</div>
            <div class="glass-value">${kpi['avg_tv']:.2f}k</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="glass-card">
            <div class="glass-icon">📻</div>
            <div class="glass-title">Avg Radio Spend</div>
            <div class="glass-value">${kpi['avg_radio']:.2f}k</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="glass-card">
            <div class="glass-icon">📰</div>
            <div class="glass-title">Avg Newspaper Spend</div>
            <div class="glass-value">${kpi['avg_newspaper']:.2f}k</div>
        </div>
        """, unsafe_allow_html=True)
        
    c5, c6, c7 = st.columns([1, 2, 1])
    with c5:
        st.markdown(f"""
        <div class="glass-card">
            <div class="glass-icon">🎯</div>
            <div class="glass-title">Average Sales</div>
            <div class="glass-value">{kpi['avg_sales']:.2f}k units</div>
        </div>
        """, unsafe_allow_html=True)
    with c6:
        st.markdown(f"""
        <div class="glass-card" style="background: linear-gradient(135deg, rgba(59, 130, 246, 0.05) 0%, rgba(139, 92, 246, 0.05) 100%); border-color: rgba(59, 130, 246, 0.2);">
            <div class="glass-icon">🏆</div>
            <div class="glass-title">Best Performing Model</div>
            <div class="glass-value" style="color: #8B5CF6;">{b_model}</div>
        </div>
        """, unsafe_allow_html=True)
    with c7:
        st.markdown(f"""
        <div class="glass-card">
            <div class="glass-icon">⚡</div>
            <div class="glass-title">Best Model R² Score</div>
            <div class="glass-value">{b_r2}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    ### 🚀 Getting Started
    Welcome to the **Sales Dynamics Predictor**! This dashboard is designed to analyze marketing channel budgets (TV, Radio, Newspaper) and evaluate how they contribute to product sales.
    
    1. **Explore & Clean Data**: Check the data layout in **Dataset Explorer** or review automatic cleaning metrics in **Data Cleaning**. You can also upload a custom CSV here!
    2. **Discover Relationships**: View data distributions in **EDA** or inspect correlations in **Correlation Analysis**.
    3. **Train & Predict**: Go to **Model Training** to train standard regression algorithms, review evaluation benchmarks in **Model Comparison**, and predict sales interactively in **Sales Prediction**.
    4. **Track Insights**: Download predictions in **Prediction History**.
    """)

# ----------------- 2. DATASET EXPLORER -----------------
elif menu == "Dataset Explorer":
    st.markdown("### 📂 Dataset Explorer")
    
    # Custom file uploader
    uploaded_file = st.file_uploader("Upload custom CSV file:", type=['csv'])
    if uploaded_file is not None:
        try:
            df = utils.load_data(uploaded_file)
            st.session_state.raw_df = df
            cleaned, info = utils.clean_data(df)
            st.session_state.cleaned_df = cleaned
            st.session_state.clean_info = info
            
            # Retrain models for uploaded dataset
            trained, metrics, best_name, best_model, X_train, X_test, y_train, y_test = utils.train_and_evaluate_models(cleaned)
            st.session_state.trained_models = trained
            st.session_state.metrics_df = metrics
            st.session_state.best_model_name = best_name
            st.session_state.best_model = best_model
            st.session_state.X_train = X_train
            st.session_state.X_test = X_test
            st.session_state.y_train = y_train
            st.session_state.y_test = y_test
            
            st.success("Custom CSV uploaded and models successfully updated!")
        except Exception as e:
            st.error(f"Error loading custom dataset: {e}")
            
    # Preview Dataset
    df_to_show = st.session_state.raw_df
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Data Head")
        st.dataframe(df_to_show.head(10), use_container_width=True)
    with col2:
        st.subheader("Data Tail")
        st.dataframe(df_to_show.tail(10), use_container_width=True)
        
    st.markdown("---")
    st.subheader("Dataset Shape & Features")
    
    r_cols = df_to_show.columns.tolist()
    
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Number of Rows", df_to_show.shape[0])
    with c2:
        st.metric("Number of Columns", df_to_show.shape[1])
    with c3:
        st.markdown("**Features:**")
        st.write(", ".join(r_cols[:-1]))
    with c4:
        st.markdown("**Target Variable:**")
        st.write(r_cols[-1])
        
    st.markdown("---")
    st.subheader("Feature Data Types & Details")
    types_df = pd.DataFrame({
        'Data Type': df_to_show.dtypes.astype(str),
        'Non-Null Count': df_to_show.count(),
        'Missing Values': df_to_show.isnull().sum()
    })
    st.dataframe(types_df, use_container_width=True)

# ----------------- 3. DATA CLEANING -----------------
elif menu == "Data Cleaning":
    st.markdown("### 🧹 Data Cleaning Report")
    
    info = st.session_state.clean_info
    cleaned_df = st.session_state.cleaned_df
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Data Cleaning Summary")
        st.write(f"**Original Shape:** {info['initial_shape']}")
        st.write(f"**Final Cleaned Shape:** {info['final_shape']}")
        st.write(f"**Duplicates Found & Removed:** {info['duplicates_removed']}")
        
        if len(info['errors']) > 0:
            st.error(f"Validation errors: {', '.join(info['errors'])}")
        else:
            st.success("Numeric features validation checks passed successfully!")
            
    with col2:
        st.subheader("Missing Values Report")
        missing_df = pd.DataFrame({
            'Before Cleaning': info['missing_values_before'].values(),
            'After Cleaning': info['missing_values_after'].values()
        }, index=info['missing_values_before'].keys())
        st.dataframe(missing_df, use_container_width=True)
        
    st.markdown("---")
    st.subheader("Descriptive Statistics (Cleaned Data)")
    st.dataframe(cleaned_df.describe(), use_container_width=True)
    
    st.markdown("""
    > **Cleaning Details & Strategy:**
    > - Columns corresponding to record indices (like `Unnamed: 0`) were automatically detected and dropped.
    > - Column labels were trimmed and standardized to uppercase/capitalized forms: `TV`, `Radio`, `Newspaper`, and `Sales`.
    > - Datatypes were validated. Any non-numeric cells would be converted to `NaN` and imputed using column medians to maintain model sanity.
    > - Duplicate records were detected and filtered out.
    """)

# ----------------- 4. EXPLORATORY DATA ANALYSIS (EDA) -----------------
elif menu == "Exploratory Data Analysis (EDA)":
    st.markdown("### 📈 Exploratory Data Analysis (EDA)")
    
    cleaned_df = st.session_state.cleaned_df
    theme = st.session_state.theme_mode
    
    tab1, tab2, tab3 = st.tabs(["Distributions", "Outliers Analysis", "Scatter Relationships"])
    
    with tab1:
        st.subheader("Feature Distributions")
        selected_dist_col = st.selectbox("Select variable to plot distribution:", ['Sales', 'TV', 'Radio', 'Newspaper'])
        fig_dist = utils.plot_distribution(cleaned_df, selected_dist_col, theme)
        st.plotly_chart(fig_dist, use_container_width=True)
        
        st.markdown(f"""
        **Written Observations on {selected_dist_col} Distribution:**
        - **Sales**: The sales distributions typically exhibit a bell-curve (approximately normal distribution) with average sales around 14k units.
        - **TV**: Displays a relatively uniform distribution across the range (0 to 300), showing that budget allocations are spread evenly across low, medium, and high spends.
        - **Radio**: Spends are also fairly uniform, peaking at various points and extending up to about 50.
        - **Newspaper**: Highly right-skewed, showing that higher marketing budgets for newspapers are infrequent, and most budgets are concentrated below $40k.
        """)
        
    with tab2:
        st.subheader("Spread and Outliers Box Plots")
        fig_box = utils.plot_box_plots(cleaned_df, theme)
        st.plotly_chart(fig_box, use_container_width=True)
        
        st.markdown("""
        **Written Observations on Outliers:**
        - The box plots show the spread and interquartile range of spends compared to sales.
        - Notice that **Newspaper** has a few outlier points at the upper end (above $80-100k), indicating high spend runs that are out of the ordinary.
        - **TV**, **Radio**, and **Sales** do not exhibit any notable outliers. The median budgets for TV are significantly higher than for Radio and Newspaper.
        """)
        
    with tab3:
        st.subheader("Bivariate Relationships (Spend vs Sales)")
        x_channel = st.selectbox("Select marketing channel:", ['TV', 'Radio', 'Newspaper'])
        fig_scat = utils.plot_scatter(cleaned_df, x_channel, 'Sales', theme)
        st.plotly_chart(fig_scat, use_container_width=True)
        
        st.markdown(f"""
        **Written Observations on Sales vs {x_channel}:**
        - **TV**: Shows a strong, clear linear relationship with Sales. As TV spending increases, Sales rise steadily. This indicates TV is likely a major driver of sales.
        - **Radio**: Shows a positive linear relationship, but with higher variance compared to TV, indicating it helps sales but has more noise.
        - **Newspaper**: Displays a very weak, scattered relationship. Budget increases do not clearly translate to sales growth, implying newspaper spending may be less efficient.
        """)

# ----------------- 5. CORRELATION ANALYSIS -----------------
elif menu == "Correlation Analysis":
    st.markdown("### 🔗 Correlation Analysis")
    
    cleaned_df = st.session_state.cleaned_df
    theme = st.session_state.theme_mode
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Correlation Matrix")
        fig_heat = utils.plot_correlation_heatmap(cleaned_df, theme)
        st.plotly_chart(fig_heat, use_container_width=True)
    with col2:
        st.subheader("Scatter Plot Matrix (Pairplot)")
        fig_pair = utils.plot_pairplot(cleaned_df, theme)
        st.plotly_chart(fig_pair, use_container_width=True)
        
    st.markdown("---")
    st.markdown("""
    ### 📝 Correlation Reflections
    - **TV and Sales** have the highest positive correlation coefficient (~0.782), reinforcing that TV budgets are strongly aligned with sales volume.
    - **Radio and Sales** also share a notable positive correlation (~0.576).
    - **Newspaper and Sales** have a weaker positive correlation (~0.228).
    - Inter-feature correlation (collinearity) between the channels is very low (e.g., TV and Radio correlation is ~0.05), which indicates that multi-collinearity issues will not severely impact our standard linear modeling.
    """)

# ----------------- 6. MODEL TRAINING -----------------
elif menu == "Model Training":
    st.markdown("### ⚙️ Machine Learning Model Training")
    
    cleaned_df = st.session_state.cleaned_df
    
    st.info("""
    **Dataset Split Strategy:**
    - Train-Test Split ratio: **80% Training / 20% Testing** (`test_size=0.2`)
    - Random state seeded at **42** (`random_state=42`) to guarantee reproducibility.
    """)
    
    if st.button("Re-train All Regression Models", type="primary"):
        with st.spinner("Training models and saving outputs..."):
            trained, metrics, best_name, best_model, X_train, X_test, y_train, y_test = utils.train_and_evaluate_models(cleaned_df)
            st.session_state.trained_models = trained
            st.session_state.metrics_df = metrics
            st.session_state.best_model_name = best_name
            st.session_state.best_model = best_model
            st.session_state.X_train = X_train
            st.session_state.X_test = X_test
            st.session_state.y_train = y_train
            st.session_state.y_test = y_test
        st.success("All models successfully trained and serialized to the `models/` directory!")
        
    if st.session_state.metrics_df is not None:
        st.subheader("Trained Model Algorithms")
        st.write("- **Linear Regression (Baseline)**: Models straight-line relationships.")
        st.write("- **Random Forest Regressor**: Ensembles multiple decision trees using bagging to handle non-linear structures.")
        st.write("- **Polynomial Regression (Degree 2)**: Captures curved patterns by adding quadratic terms of variables.")
        st.write("- **Decision Tree Regressor**: Splits records recursively according to regression criteria.")
        st.write("- **Gradient Boosting Regressor**: Builds trees sequentially to minimize residuals.")

# ----------------- 7. MODEL COMPARISON -----------------
elif menu == "Model Comparison":
    st.markdown("### 📊 Model Evaluation and Comparison")
    
    metrics_df = st.session_state.metrics_df
    theme = st.session_state.theme_mode
    
    if metrics_df is not None:
        col1, col2 = st.columns([3, 2])
        with col1:
            st.subheader("Model Evaluation Metrics")
            st.dataframe(metrics_df.style.highlight_max(subset=['R2'], color='#10B981').highlight_min(subset=['MAE', 'MSE', 'RMSE'], color='#EF4444'), use_container_width=True)
            
            st.markdown(f"""
            > **👑 Best Model Highlight:**
            > **{st.session_state.best_model_name}** is identified as the best-performing model based on the test set.
            > - It scores an R² score of **{metrics_df.loc[0, 'R2']:.4f}**, explaining **{metrics_df.loc[0, 'R2']*100:.2f}%** of the variance in product sales.
            > - It minimizes prediction error with a Root Mean Squared Error (RMSE) of **{metrics_df.loc[0, 'RMSE']:.4f}**.
            """)
            
        with col2:
            st.subheader("R² Scores Comparison")
            fig_r2 = px.bar(
                metrics_df, x='R2', y='Model', orientation='h',
                color='R2', color_continuous_scale='Viridis',
                title="R² Scores (Higher is Better)"
            )
            fig_r2.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#F3F4F6' if theme == 'dark' else '#1F2937')
            st.plotly_chart(fig_r2, use_container_width=True)
            
        st.markdown("---")
        st.subheader("Performance Diagnostics (Best Model)")
        
        # Plot Residuals and Predicted vs Actual for Best Model
        y_test = st.session_state.y_test
        best_model = st.session_state.best_model
        y_pred = best_model.predict(st.session_state.X_test)
        
        c1, c2 = st.columns(2)
        with c1:
            fig_p_a = utils.plot_predicted_vs_actual(y_test, y_pred, st.session_state.best_model_name, theme)
            st.plotly_chart(fig_p_a, use_container_width=True)
        with c2:
            fig_res = utils.plot_residuals(y_test, y_pred, st.session_state.best_model_name, theme)
            st.plotly_chart(fig_res, use_container_width=True)
            
    else:
        st.warning("Please train the models first from the 'Model Training' tab.")

# ----------------- 8. SALES PREDICTION -----------------
elif menu == "Sales Prediction":
    st.markdown("### 🔮 Real-time Sales Prediction")
    
    if st.session_state.trained_models is not None:
        model_names = list(st.session_state.trained_models.keys())
        
        # Select prediction model
        selected_model_name = st.selectbox(
            "Select Regression Model for Prediction:",
            model_names,
            index=model_names.index(st.session_state.best_model_name) if st.session_state.best_model_name in model_names else 0
        )
        
        selected_model = st.session_state.trained_models[selected_model_name]
        
        col1, col2 = st.columns([1, 1])
        with col1:
            st.subheader("Configure Advertising Budgets")
            
            # Numeric inputs + Sliders for spending
            tv_budget = st.slider("TV Advertising Budget ($k):", 0.0, 350.0, 150.0, step=1.0)
            radio_budget = st.slider("Radio Advertising Budget ($k):", 0.0, 100.0, 25.0, step=1.0)
            newspaper_budget = st.slider("Newspaper Advertising Budget ($k):", 0.0, 150.0, 20.0, step=1.0)
            
            # Button to predict
            predict_btn = st.button("Predict Product Sales", type="primary", use_container_width=True)
            
        with col2:
            st.subheader("Prediction Output")
            
            # Automatically run prediction on slider adjust or button click
            input_data = pd.DataFrame({
                'TV': [tv_budget],
                'Radio': [radio_budget],
                'Newspaper': [newspaper_budget]
            })
            
            prediction = selected_model.predict(input_data)[0]
            
            # Save predictions to session state history on button click
            if predict_btn:
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                st.session_state.prediction_history.append({
                    'TV': tv_budget,
                    'Radio': radio_budget,
                    'Newspaper': newspaper_budget,
                    'Predicted Sales': round(prediction, 4),
                    'Model Used': selected_model_name,
                    'Date': timestamp
                })
                st.toast("Prediction successfully saved to history!")
            
            # Confidence interval metrics
            # We estimate standard deviation of errors (RMSE) for the chosen model to draw a 95% interval
            model_metrics = st.session_state.metrics_df[st.session_state.metrics_df['Model'] == selected_model_name]
            rmse = model_metrics['RMSE'].values[0] if not model_metrics.empty else 1.0
            r2 = model_metrics['R2'].values[0] if not model_metrics.empty else 0.5
            
            lower_bound = max(0.0, prediction - 1.96 * rmse)
            upper_bound = prediction + 1.96 * rmse
            
            # Confidence rating mapping based on R2 score
            if r2 >= 0.95:
                confidence_rating = "Excellent (R² > 95%)"
                rating_color = "#10B981"
            elif r2 >= 0.85:
                confidence_rating = "High (R² > 85%)"
                rating_color = "#3B82F6"
            elif r2 >= 0.70:
                confidence_rating = "Moderate (R² > 70%)"
                rating_color = "#F59E0B"
            else:
                confidence_rating = "Low (R² < 70%)"
                rating_color = "#EF4444"
            
            st.markdown(f"""
            <div class="prediction-card">
                <div class="glass-title">Predicted Sales Units</div>
                <div class="prediction-val">{prediction:.2f}k</div>
                <div style="font-size: 14px; margin-top: 10px; color: #8E9AA6;">
                    <b>95% Prediction Interval:</b><br/>
                    [{lower_bound:.2f}k - {upper_bound:.2f}k] units
                </div>
                <hr style="margin: 15px 0; border: 0; border-top: 1px solid rgba(255,255,255,0.1);"/>
                <div style="font-size: 14px; color: #8E9AA6;">
                    <b>Model Confidence Indicator:</b> <span style="color: {rating_color}; font-weight: 700;">{confidence_rating}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            st.info("""
            *Note: Predictions are in thousands of units. The 95% Prediction Interval indicates that 95% of actual sales points are expected to fall within this range under similar budget allocations.*
            """)
    else:
        st.warning("Please train the models first from the 'Model Training' tab.")

# ----------------- 9. PREDICTION HISTORY -----------------
elif menu == "Prediction History":
    st.markdown("### ⏳ Prediction History")
    
    history_list = st.session_state.prediction_history
    
    if len(history_list) > 0:
        history_df = pd.DataFrame(history_list)
        
        st.dataframe(history_df, use_container_width=True)
        
        # Download prediction history as CSV
        csv_data = history_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Prediction History (CSV)",
            data=csv_data,
            file_name="sales_predictions_history.csv",
            mime="text/csv",
            type="secondary"
        )
        
        if st.button("Clear Prediction History"):
            st.session_state.prediction_history = []
            st.experimental_rerun()
    else:
        st.info("No predictions stored in this session yet. Run predictions in the 'Sales Prediction' tab to populate this list.")

# ----------------- 10. PROJECT INFORMATION -----------------
elif menu == "Project Information":
    st.markdown("### ℹ️ Project Information & Interpretations")
    
    theme = st.session_state.theme_mode
    
    tab1, tab2 = st.tabs(["Feature Importance & Coefficients", "Model Methodology & Summary"])
    
    with tab1:
        st.subheader("Attribution Analysis: Channel Influence")
        
        if st.session_state.trained_models is not None:
            models_dict = st.session_state.trained_models
            
            # Show Linear Regression coefficients first
            st.markdown("#### 1. Linear Regression Coefficients")
            lin_model = models_dict['Linear Regression']
            coef_df = pd.DataFrame({
                'Channel': ['TV', 'Radio', 'Newspaper'],
                'Coefficient': lin_model.coef_
            })
            st.table(coef_df)
            
            st.write(f"Intercept: {lin_model.intercept_:.4f}")
            st.markdown(f"""
            **Interpretation of Linear Coefficients:**
            - **TV ({lin_model.coef_[0]:.4f})**: For every $1,000 increase in the TV advertising budget, product sales are predicted to increase by **{lin_model.coef_[0]*1000:.2f}** units, assuming other spends remain constant.
            - **Radio ({lin_model.coef_[1]:.4f})**: For every $1,000 increase in the Radio advertising budget, product sales increase by **{lin_model.coef_[1]*1000:.2f}** units. Radio has a higher return per dollar spent, but a lower total budget limit.
            - **Newspaper ({lin_model.coef_[2]:.4f})**: The coefficient is close to zero, suggesting that newspaper spending has almost no positive effect on sales when accounting for TV and Radio budgets.
            """)
            
            st.markdown("---")
            # Show Random Forest Feature Importance Chart
            st.markdown("#### 2. Random Forest Feature Importance")
            rf_model = models_dict['Random Forest']
            fig_rf_imp = utils.plot_feature_importance(rf_model, ['TV', 'Radio', 'Newspaper'], 'Random Forest', theme)
            st.plotly_chart(fig_rf_imp, use_container_width=True)
            
            st.markdown("""
            **Interpretation of Tree Importance:**
            - The Random Forest importance measures how much each feature decreases prediction impurity across all decision trees.
            - **TV** is overwhelmingly the most important feature (typically > 60-70%), indicating it holds the highest predictive power.
            - **Radio** comes second, while **Newspaper** contributes almost negligible value.
            """)
            
            st.markdown("---")
            st.markdown("""
            ### 🏆 Final Attribution Conclusion
            Based on both the baseline linear regression coefficients and the tree-based feature importances:
            1. **TV is the most critical driver** of total volume. It has the strongest correlation and highest tree-based feature importance.
            2. **Radio is highly cost-effective** per unit spent, acting as a secondary sales booster.
            3. **Newspaper spending is highly inefficient**. Both coefficients and feature importances suggest newspaper advertising budgets should be reallocated to TV or Radio to maximize ROI.
            """)
        else:
            st.warning("Please train the models first.")
            
    with tab2:
        st.subheader("Methodology Summary")
        st.markdown("""
        #### Machine Learning Algorithms
        - **Linear Regression**: A parametric model that fits a linear relationship. Good baseline but lacks capacity for non-linear relationships and synergy effects.
        - **Polynomial Regression**: Adds interactive terms (e.g. `TV * Radio`). This model performs exceptionally well on this dataset because the synergy between TV and Radio advertising is strong (they amplify each other's impact).
        - **Random Forest / Decision Tree**: Non-parametric models that build decision splits. They handle non-linear curves well but can overfit.
        - **Gradient Boosting**: A boosting ensemble technique that trains trees sequentially, yielding highly optimized predictions.
        
        #### Evaluation Protocol
        We use test metrics from unseen data (20% split) to rank models:
        - **MAE**: Mean Absolute Error represents the average absolute scale of errors.
        - **RMSE**: Root Mean Squared Error penalizes larger errors more heavily, reflecting prediction volatility.
        - **R² Score**: Coefficient of Determination indicates the proportion of variance explained by features.
        """)
