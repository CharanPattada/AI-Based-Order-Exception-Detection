# 📦 AI-Based Order Exception Detection and Prioritization

An intelligent order monitoring and prioritization application using rule-based exception detection, machine learning, and interactive dashboards.

**Live Application:** https://order-exception-detection-charan.streamlit.app/

**GitHub Repository:** https://github.com/CharanPattada/AI-Based-Order-Exception-Detection

---

## 1. Project Overview

The AI-Based Order Exception Detection and Prioritization system is an academic project designed to identify potentially problematic e-commerce orders and support their prioritization for review.

The application combines rule-based exception detection with a historically evaluated machine learning model. It provides interactive dashboards, order-level analysis, risk scoring, and workflow tracking.

The project uses the Brazilian Olist e-commerce dataset for historical analysis and model evaluation.

## 2. Project Objectives

- Identify exceptions in historical e-commerce order records.
- Detect late deliveries, cancellations, and unavailable orders.
- Classify exceptions according to priority.
- Apply machine learning to identify orders that may require additional review.
- Provide interactive dashboards for operational analysis.
- Support order-level investigation and workflow tracking.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data processing and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Streamlit | Web application development |
| Plotly | Interactive visualizations |
| SQLite | Workflow record storage |
| Joblib | Model serialization |
| Git and GitHub | Version control and source management |
| Streamlit Community Cloud | Application deployment |

## 4. Dataset

The project uses the Olist Brazilian E-Commerce Public Dataset.

- Total historical orders: 99,441
- Dataset period: 2016–2018
- Source: Olist Brazilian E-Commerce Public Dataset
- Format: CSV files

The dataset contains information about customers, orders, payments, reviews, products, sellers, and delivery operations.

## 5. System Modules

### 5.1 Project Overview
Displays overall order statistics, confirmed exceptions, monitoring cases, and summary visualizations.

### 5.2 Management Dashboard
Provides operational insights through KPIs, exception distributions, priority analysis, ML flags, and workflow status.

### 5.3 Exception Records
Allows users to search, filter, review, and export order exception records.

### 5.4 ML Risk Analysis
Uses a Logistic Regression model to generate historical late-delivery risk scores and flag orders for review.

### 5.5 Unified Prioritization
Combines rule-based exceptions and machine learning review flags into a consolidated review queue.

### 5.6 Order Workflow
Supports order investigation, recommended actions, assignment, status tracking, and resolution notes using SQLite.

### 5.7 System Health and Testing
Provides application-level checks and technical validation information.

### 5.8 Dataset Preview and Project Information
Provides access to dataset information and project documentation.

## 6. Machine Learning Methodology

The project compares two classification algorithms:

- Random Forest Classifier
- Logistic Regression

The prediction target is late delivery.

The selected Logistic Regression model uses features available at or before carrier handover. A chronological train-validation-test split is used to evaluate the model.

### Selected Model Performance

| Metric | Test Result |
|---|---:|
| Accuracy | 86.01% |
| Precision | 22.17% |
| Recall | 44.41% |
| F1 Score | 29.58% |
| ROC-AUC | 81.26% |
| Average Precision | 28.82% |

The model achieved a recall of approximately 44.41%, identifying 425 of 957 late-delivery cases in the held-out test set.

The selected classification threshold was 0.711766, determined using validation data.

**Note:** The model score is an uncalibrated risk score, not a calibrated probability of late delivery. The model was evaluated retrospectively using historical data and is intended for academic demonstration.

## 7. Rule-Based Exception Detection

The rule-based engine identifies historical order exceptions, including:

- Late delivery
- Order cancellation
- Product unavailability
- Monitoring cases
- Data quality review cases

Historical analysis identified:

| Category | Orders |
|---|---:|
| Confirmed Exceptions | 9,060 |
| Monitoring | 1,729 |
| Data Quality Review | 8 |
| No Confirmed Exception | 88,644 |
| **Total** | **99,441** |

Priority categories include Critical, High, Medium, and Low.

## 8. Project Structure

```text
Order_Exception_Detection/
│
├── App/
│   ├── compare_models.py
│   ├── exception_engine.py
│   ├── finalize_selected_model.py
│   ├── inspect_data.py
│   ├── prepare_features.py
│   ├── run_project_checks.py
│   ├── streamlit_app.py
│   └── train_model.py
│
├── Data/
│   ├── consolidated_orders.csv
│   ├── model_ready_orders.csv
│   ├── exception_analysis.csv
│   └── prediction outputs
│
├── Models/
│   └── late_delivery_logistic_model.joblib
│
├── Reports/
│   ├── feature_importance.csv
│   ├── model_comparison.csv
│   ├── model_comparison_details.txt
│   ├── model_evaluation.txt
│   ├── logistic_regression_evaluation.txt
│   └── validation_threshold_analysis.csv
│
├── requirements.txt
└── README.md
```

## 9. Installation and Local Execution

### Prerequisites

- Python 3.10 or later
- Git
- Visual Studio Code (recommended)

### Step 1: Clone the repository

```bash
git clone https://github.com/CharanPattada/AI-Based-Order-Exception-Detection.git
```

### Step 2: Navigate to the project directory

```bash
cd AI-Based-Order-Exception-Detection
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

### Step 4: Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Streamlit application

```bash
streamlit run App/streamlit_app.py
```

The application will open in your web browser.

## 10. Deployment

The application is deployed using Streamlit Community Cloud and connected to the GitHub repository.

**Live Demo:** https://order-exception-detection-charan.streamlit.app/

## 11. Limitations

- The model uses historical data from 2016–2018.
- Model performance may differ on modern e-commerce data.
- Risk scores are not calibrated probabilities.
- Historical rule-based priority thresholds do not represent validated business service-level agreements.
- SQLite workflow storage on cloud hosting may not persist across application restarts.
- The application is an academic prototype and is not validated for live production operations.

## 12. Future Enhancements

- Integration with real-time order management systems.
- Model recalibration and evaluation using newer datasets.
- Improved exception prediction and prioritization.
- Persistent cloud database integration.
- Automated alerts and notifications.
- Advanced operational reporting.

## 13. Academic Project

**Project Title:** AI-Based Order Exception Detection and Prioritization

**Program:** Master of Computer Applications (MCA)

**University:** Amity University Online

**Project Type:** Major Academic Project

---

*Developed as an academic demonstration of machine learning-based order exception analysis and prioritization.*
