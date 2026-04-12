# Project-AITDS

# AI-Based Network Intrusion Detection System

This project is an AI-based Network Intrusion Detection System (IDS) developed using the **NSL-KDD dataset**, a **Random Forest classifier**, and a **Streamlit dashboard**.[file:42] It was created for the IU course **Project: Computer Science (CSEMCSPCSP01)**, which requires code assets, installation steps, and run instructions in a public GitHub repository.[file:1]

## Project Overview

The system performs **binary classification** of network traffic into:

- Normal
- Attack[file:42]

The workflow includes:

- data preprocessing in Google Colab,
- one-hot encoding of categorical features,
- feature scaling,
- Random Forest model training,
- artifact saving,
- and dashboard-based visualisation.[file:42]

## Files

- `app.py` – Streamlit dashboard
- `requirements.txt` – required Python libraries
- `rf_model.joblib` – trained model
- `scaler.joblib` – saved scaler
- `feature_cols.joblib` – encoded feature columns
- `dashboard_data.csv` – processed test data for the dashboard[file:42]

## Model Performance

Current test performance on NSL-KDD:[file:42]

- Accuracy: 0.7802
- Precision: 0.9689
- Recall: 0.6341
- F1-score: 0.7666[file:42]

## Run the Project

Install the required libraries:

```powershell
python -m pip install -r requirements.txt
```

Run the dashboard:

```powershell
python -m streamlit run app.py
```

## Notes

Make sure `app.py` and all artifact files are kept in the same folder, or update the file paths in the code.[file:42] The current version supports **binary intrusion detection only**; multi-class attack classification can be added in future work.[file:8]
