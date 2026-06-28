# Sales Prediction Using Machine Learning 📈

An end-to-end regression-based machine learning web application to analyze and predict product sales volume based on advertising expenditures across TV, Radio, and Newspaper channels. Built using Python, Streamlit, Scikit-learn, Pandas, and interactive Plotly visualization libraries.

## 🚀 Project Overview

Marketing teams face the constant challenge of allocating budgets effectively across different channels. This application acts as a decision support system by:
1. Conducting Exploratory Data Analysis (EDA) to understand distribution spreads, identify outliers, and check feature correlations.
2. Training and validating multiple regression algorithms (`Linear Regression`, `Polynomial Regression (Degree 2)`, `Random Forest Regressor`, `Decision Tree Regressor`, and `Gradient Boosting Regressor`).
3. Generating comparative evaluation metrics (MAE, MSE, RMSE, R² score) to identify the optimal model.
4. Allowing interactive, real-time sales forecasting with robust confidence indicators based on statistical intervals.
5. Tracking prediction history during active sessions and allowing exports to CSV.

---

## 📂 Project Structure

```text
Sales-Prediction/
│
├── app.py                  # Main Streamlit web application dashboard
├── utils.py                # Data loading, cleaning, modeling, and visualization helpers
├── dataset/
│   └── Advertising.csv     # Local sample dataset
├── models/                 # Serialized trained model objects (.joblib format)
├── notebooks/
│   └── Sales_Prediction.ipynb # Jupyter notebook documenting raw analytics & models
├── requirements.txt        # Python package dependencies
└── README.md               # Professional project documentation
```

---

## 🛠️ Technologies Used

- **User Interface**: Streamlit (Premium dark/light responsive layout)
- **Data Manipulation**: Pandas, NumPy
- **Machine Learning**: Scikit-Learn
- **Serialization**: Joblib
- **Data Visualizations**: Plotly (Interactive scatter matrix, histograms, box plots, heatmaps, residual diagnostics)
- **Static Plots (Notebook)**: Matplotlib, Seaborn

---

## 📊 Model Performance Comparison

The models trained on the Advertising dataset achieve the following test performance (sorted by R²):

| Regression Model | Mean Absolute Error (MAE) | Mean Squared Error (MSE) | Root Mean Squared Error (RMSE) | R² Score |
| :--- | :---: | :---: | :---: | :---: |
| **Polynomial Regression (Deg 2)** | **0.5262** | **0.4129** | **0.6426** | **98.69%** |
| **Gradient Boosting Regressor** | 0.6187 | 0.5326 | 0.7298 | 98.31% |
| **Random Forest Regressor** | 0.6201 | 0.5907 | 0.7686 | 98.13% |
| **Decision Tree Regressor** | 0.9850 | 2.1750 | 1.4748 | 93.11% |
| **Linear Regression (Baseline)** | 1.4608 | 3.1741 | 1.7816 | 89.94% |

### Key Analytical Takeaways:
- **Synergy Effects**: Polynomial Regression achieves the highest accuracy (R² = 98.69%), indicating significant non-linear interaction features (e.g. joint effects of running TV and Radio campaigns simultaneously).
- **TV Dominance**: Feature importance and coefficients reveal that TV advertising holds the highest predictive power, followed by Radio. Newspaper spending represents low returns and negligible attribution.

---

## 💻 Installation & Setup

### Prerequisites
Ensure you have Python 3.9+ installed on your computer.

### Step 1: Clone or Navigate to the Workspace
Open your terminal/command prompt and navigate to the project directory:
```bash
cd "Sales Prediction Using Machine Learning"
```

### Step 2: Install Dependencies
Install all the required python libraries using pip:
```bash
pip install -r requirements.txt
```

### Step 3: Run the Streamlit Application
Launch the local web server:
```bash
streamlit run app.py
```
The application will open automatically in your browser at `http://localhost:8501`.

---

## 🔮 Interactive Prediction Module

Input your prospective budgets:
- **TV Spend Range**: $0k to $350k
- **Radio Spend Range**: $0k to $100k
- **Newspaper Spend Range**: $0k to $150k

The application returns the predicted sales volume accompanied by a **95% Prediction Interval Range** and a **Model Confidence Rating** mapped directly from the model's test performance metrics.

---

## 📝 Prediction History Logs

All inputs and forecasted sales are logged inside the current session. Users can click the **Download Prediction History (CSV)** button to save predictions.

---

## 🔮 Future Improvements

1. **Time-series Forecasting**: Incorporate seasonality indicators if temporal stamps become available.
2. **Diminishing Returns (Hill Functions)**: Implement ad-stock models to capture saturation limits for TV/Radio expenditures.
3. **Advanced Ensemble Models**: Integrate XGBoost or LightGBM regressors for enhanced predictive capabilities.
