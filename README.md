# Influencer ROI Prediction (Regression ML + Gradio + Plotly)

A full end-to-end machine learning app that predicts **product sales** from influencer campaign inputs and computes an **estimated ROI** based on campaign cost.

## Features
- Predict **Product Sales** using a trained Regression model (XGBoost)
- Compute **Estimated ROI %** from predicted sales and campaign cost
- Interactive Plotly visualization: **Spend vs Predicted Return**
- Modern Gradio UI with dropdowns, sliders, and clean output formatting

## Tech Stack
- Python, Pandas, NumPy
- Scikit-learn
- XGBoost
- Gradio
- Plotly
- Joblib

## How to Run Locally
```bash
pip install -r requirements.txt
python app.py
