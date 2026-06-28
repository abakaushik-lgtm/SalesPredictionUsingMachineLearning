import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

def load_data(file_path_or_buffer):
    """
    Load dataset from a file path or uploaded buffer.
    """
    df = pd.read_csv(file_path_or_buffer)
    
    # Check for index-like columns (e.g., Unnamed: 0) and drop them
    unnamed_cols = [col for col in df.columns if 'Unnamed' in col]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)
    
    # Standardize column names (capitalize first letter, e.g., TV, Radio, Newspaper, Sales)
    df.columns = [col.strip().capitalize() for col in df.columns]
    
    # Handle lowercase 'sales' -> 'Sales'
    rename_dict = {}
    for col in df.columns:
        if col.lower() == 'sales':
            rename_dict[col] = 'Sales'
        elif col.lower() == 'tv':
            rename_dict[col] = 'TV'
        elif col.lower() == 'radio':
            rename_dict[col] = 'Radio'
        elif col.lower() == 'newspaper':
            rename_dict[col] = 'Newspaper'
            
    df = df.rename(columns=rename_dict)
    return df

def clean_data(df):
    """
    Cleans the dataset:
    - Reports and drops duplicates
    - Reports and handles missing values (imputes with median or drops)
    - Validates numeric columns
    """
    info = {
        'initial_shape': df.shape,
        'duplicates_removed': 0,
        'missing_values_before': df.isnull().sum().to_dict(),
        'missing_values_after': {},
        'errors': []
    }
    
    cleaned_df = df.copy()
    
    # Validate numeric columns
    numeric_cols = ['TV', 'Radio', 'Newspaper', 'Sales']
    for col in numeric_cols:
        if col in cleaned_df.columns:
            # Force conversion to numeric, replace invalid values with NaN
            cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors='coerce')
        else:
            info['errors'].append(f"Missing required column: {col}")
            
    # Count & Remove Duplicates
    duplicates = cleaned_df.duplicated().sum()
    if duplicates > 0:
        cleaned_df = cleaned_df.drop_duplicates()
        info['duplicates_removed'] = int(duplicates)
        
    # Handle Null values (if any)
    for col in numeric_cols:
        if col in cleaned_df.columns:
            nulls = cleaned_df[col].isnull().sum()
            if nulls > 0:
                # Impute missing values with the median
                median_val = cleaned_df[col].median()
                cleaned_df[col] = cleaned_df[col].fillna(median_val)
                
    info['missing_values_after'] = cleaned_df.isnull().sum().to_dict()
    info['final_shape'] = cleaned_df.shape
    
    return cleaned_df, info

def get_kpis(df):
    """
    Get summary KPIs for dashboard cards.
    """
    kpis = {
        'total_records': len(df),
        'avg_sales': df['Sales'].mean() if 'Sales' in df.columns else 0.0,
        'avg_tv': df['TV'].mean() if 'TV' in df.columns else 0.0,
        'avg_radio': df['Radio'].mean() if 'Radio' in df.columns else 0.0,
        'avg_newspaper': df['Newspaper'].mean() if 'Newspaper' in df.columns else 0.0
    }
    return kpis

def get_polynomial_regression(degree=2):
    """
    Create a Polynomial Regression Pipeline.
    """
    return Pipeline([
        ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
        ('linear', LinearRegression())
    ])

def train_and_evaluate_models(df, models_dir='models'):
    """
    Splits the dataset and trains:
    - Linear Regression
    - Random Forest Regressor
    - Polynomial Regression (Degree 2)
    - Decision Tree Regressor
    - Gradient Boosting Regressor
    
    Evaluates each and saves them in the models directory.
    """
    os.makedirs(models_dir, exist_ok=True)
    
    X = df[['TV', 'Radio', 'Newspaper']]
    y = df['Sales']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Polynomial Regression (Deg 2)': get_polynomial_regression(degree=2),
        'Decision Tree': DecisionTreeRegressor(random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(random_state=42)
    }
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        # Train model
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # Save model
        model_path = os.path.join(models_dir, f"{name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.joblib")
        joblib.dump(model, model_path)
        
        # Predict & Evaluate
        y_pred = model.predict(X_test)
        
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        results.append({
            'Model': name,
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'R2': r2
        })
        
    metrics_df = pd.DataFrame(results).sort_values(by='R2', ascending=False).reset_index(drop=True)
    
    best_model_name = metrics_df.loc[0, 'Model']
    best_model = trained_models[best_model_name]
    
    return trained_models, metrics_df, best_model_name, best_model, X_train, X_test, y_train, y_test

# --- Visualizations ---

def plot_distribution(df, column, theme='light'):
    """
    Histogram and density representation for a column.
    """
    bg_color = 'rgba(0,0,0,0)'
    grid_color = '#E5E7EB' if theme == 'light' else '#374151'
    text_color = '#1F2937' if theme == 'light' else '#F3F4F6'
    bar_color = '#3B82F6'
    
    fig = px.histogram(
        df, x=column, marginal="box", 
        title=f"Distribution of {column}",
        labels={column: f"{column} Spend ($)" if column != 'Sales' else "Sales (Units)"},
        opacity=0.75,
        color_discrete_sequence=[bar_color]
    )
    fig.update_layout(
        plot_bgcolor=bg_color,
        paper_bgcolor=bg_color,
        font_color=text_color,
        xaxis=dict(showgrid=True, gridcolor=grid_color),
        yaxis=dict(showgrid=True, gridcolor=grid_color),
        margin=dict(l=40, r=40, t=50, b=40),
        bargap=0.05
    )
    return fig

def plot_box_plots(df, theme='light'):
    """
    Box plots for all numerical features side-by-side.
    """
    bg_color = 'rgba(0,0,0,0)'
    grid_color = '#E5E7EB' if theme == 'light' else '#374151'
    text_color = '#1F2937' if theme == 'light' else '#F3F4F6'
    
    df_melt = pd.melt(df[['TV', 'Radio', 'Newspaper', 'Sales']])
    fig = px.box(
        df_melt, x="variable", y="value", color="variable",
        title="Box Plot of Advertising Spend & Sales",
        labels={"variable": "Feature", "value": "Value"},
        color_discrete_sequence=['#3B82F6', '#10B981', '#F59E0B', '#EF4444']
    )
    fig.update_layout(
        plot_bgcolor=bg_color,
        paper_bgcolor=bg_color,
        font_color=text_color,
        xaxis=dict(showgrid=True, gridcolor=grid_color),
        yaxis=dict(showgrid=True, gridcolor=grid_color),
        margin=dict(l=40, r=40, t=50, b=40),
        showlegend=False
    )
    return fig

def plot_scatter(df, x_col, y_col='Sales', theme='light'):
    """
    Scatter plot between advertising channel and Sales with a trendline.
    """
    bg_color = 'rgba(0,0,0,0)'
    grid_color = '#E5E7EB' if theme == 'light' else '#374151'
    text_color = '#1F2937' if theme == 'light' else '#F3F4F6'
    
    color_map = {'TV': '#3B82F6', 'Radio': '#10B981', 'Newspaper': '#F59E0B'}
    marker_color = color_map.get(x_col, '#6B7280')
    
    fig = px.scatter(
        df, x=x_col, y=y_col, trendline="ols",
        title=f"{y_col} vs {x_col} Expenditure",
        labels={x_col: f"{x_col} Spend ($)", y_col: "Sales (Units)"},
        color_discrete_sequence=[marker_color]
    )
    fig.update_layout(
        plot_bgcolor=bg_color,
        paper_bgcolor=bg_color,
        font_color=text_color,
        xaxis=dict(showgrid=True, gridcolor=grid_color),
        yaxis=dict(showgrid=True, gridcolor=grid_color),
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_correlation_heatmap(df, theme='light'):
    """
    Correlation matrix heatmap.
    """
    bg_color = 'rgba(0,0,0,0)'
    text_color = '#1F2937' if theme == 'light' else '#F3F4F6'
    
    corr = df[['TV', 'Radio', 'Newspaper', 'Sales']].corr()
    
    colorscale = 'RdBu' if theme == 'light' else 'Viridis'
    
    fig = px.imshow(
        corr,
        text_auto=".3f",
        aspect="auto",
        color_continuous_scale=colorscale,
        title="Correlation Heatmap",
        labels=dict(color="Correlation Coefficient")
    )
    
    fig.update_layout(
        plot_bgcolor=bg_color,
        paper_bgcolor=bg_color,
        font_color=text_color,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_pairplot(df, theme='light'):
    """
    Interactive Scatter Matrix representing pairplot.
    """
    bg_color = 'rgba(0,0,0,0)'
    grid_color = '#E5E7EB' if theme == 'light' else '#374151'
    text_color = '#1F2937' if theme == 'light' else '#F3F4F6'
    
    fig = px.scatter_matrix(
        df,
        dimensions=['TV', 'Radio', 'Newspaper', 'Sales'],
        title="Pairplot of Features & Sales",
        color="Sales",
        color_continuous_scale=px.colors.sequential.Viridis
    )
    fig.update_layout(
        plot_bgcolor=bg_color,
        paper_bgcolor=bg_color,
        font_color=text_color,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    # Style axes
    fig.update_traces(diagonal_visible=False)
    return fig

def plot_predicted_vs_actual(y_test, y_pred, model_name, theme='light'):
    """
    Plot predicted sales against actual sales.
    """
    bg_color = 'rgba(0,0,0,0)'
    grid_color = '#E5E7EB' if theme == 'light' else '#374151'
    text_color = '#1F2937' if theme == 'light' else '#F3F4F6'
    
    fig = go.Figure()
    
    # Scatter points
    fig.add_trace(go.Scatter(
        x=y_test, y=y_pred,
        mode='markers',
        marker=dict(color='#3B82F6', size=8, opacity=0.7),
        name='Predictions'
    ))
    
    # Perfect fit line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    fig.add_trace(go.Scatter(
        x=[min_val, max_val], y=[min_val, max_val],
        mode='lines',
        line=dict(color='#EF4444', width=2, dash='dash'),
        name='Perfect Agreement (1:1)'
    ))
    
    fig.update_layout(
        title=f"Predicted vs Actual Sales - {model_name}",
        xaxis_title="Actual Sales",
        yaxis_title="Predicted Sales",
        plot_bgcolor=bg_color,
        paper_bgcolor=bg_color,
        font_color=text_color,
        xaxis=dict(showgrid=True, gridcolor=grid_color),
        yaxis=dict(showgrid=True, gridcolor=grid_color),
        margin=dict(l=40, r=40, t=50, b=40),
        showlegend=True
    )
    
    return fig

def plot_residuals(y_test, y_pred, model_name, theme='light'):
    """
    Plot residuals vs predicted values.
    """
    bg_color = 'rgba(0,0,0,0)'
    grid_color = '#E5E7EB' if theme == 'light' else '#374151'
    text_color = '#1F2937' if theme == 'light' else '#F3F4F6'
    
    residuals = y_test - y_pred
    
    fig = go.Figure()
    
    # Scatter points
    fig.add_trace(go.Scatter(
        x=y_pred, y=residuals,
        mode='markers',
        marker=dict(color='#10B981', size=8, opacity=0.7),
        name='Residuals'
    ))
    
    # Zero line
    fig.add_trace(go.Scatter(
        x=[y_pred.min(), y_pred.max()], y=[0, 0],
        mode='lines',
        line=dict(color='#EF4444', width=2),
        name='Zero Residual Line'
    ))
    
    fig.update_layout(
        title=f"Residual Plot - {model_name}",
        xaxis_title="Predicted Sales",
        yaxis_title="Residuals (Actual - Predicted)",
        plot_bgcolor=bg_color,
        paper_bgcolor=bg_color,
        font_color=text_color,
        xaxis=dict(showgrid=True, gridcolor=grid_color),
        yaxis=dict(showgrid=True, gridcolor=grid_color),
        margin=dict(l=40, r=40, t=50, b=40),
        showlegend=True
    )
    
    return fig

def plot_feature_importance(model, feature_names, model_name, theme='light'):
    """
    Plots feature importance for tree/ensemble models or coefficients for Linear Regression.
    """
    bg_color = 'rgba(0,0,0,0)'
    grid_color = '#E5E7EB' if theme == 'light' else '#374151'
    text_color = '#1F2937' if theme == 'light' else '#F3F4F6'
    
    importance_type = 'Feature Importance'
    values = []
    
    if hasattr(model, 'coef_'):
        # Linear Regression
        values = model.coef_
        importance_type = 'Regression Coefficient'
    elif hasattr(model, 'feature_importances_'):
        # Random Forest / Decision Tree / Gradient Boosting
        values = model.feature_importances_
        importance_type = 'Feature Importance Score'
    elif isinstance(model, Pipeline):
        # Polynomial Regression pipeline: get linear model coefficients
        linear_model = model.named_steps['linear']
        poly_features = model.named_steps['poly']
        feature_names = poly_features.get_feature_names_out(feature_names)
        values = linear_model.coef_
        importance_type = 'Polynomial Coefficient'
        
    df_imp = pd.DataFrame({
        'Feature': feature_names,
        'Value': values
    })
    
    if importance_type != 'Polynomial Coefficient':
        df_imp = df_imp.sort_values(by='Value', key=abs, ascending=True)
    else:
        df_imp = df_imp.sort_values(by='Value', key=abs, ascending=False).head(10).sort_values(by='Value', key=abs, ascending=True)
        importance_type = 'Top 10 Polynomial Coefficients'
        
    fig = px.bar(
        df_imp, x='Value', y='Feature', orientation='h',
        title=f"{importance_type} - {model_name}",
        color='Value',
        color_continuous_scale=px.colors.diverging.Tealrose if any(v < 0 for v in values) else px.colors.sequential.Viridis,
        labels={'Value': importance_type, 'Feature': 'Features/Terms'}
    )
    
    fig.update_layout(
        plot_bgcolor=bg_color,
        paper_bgcolor=bg_color,
        font_color=text_color,
        xaxis=dict(showgrid=True, gridcolor=grid_color),
        yaxis=dict(showgrid=True, gridcolor=grid_color),
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig
