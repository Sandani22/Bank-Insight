
# Bank Insight
## Intelligent Bank Term Deposit Subscription Prediction Using Machine Learning

### Project Overview
Bank Insight is a machine learning project developed to predict whether a bank customer is likely to subscribe to a bank term deposit.

The project uses the UCI Bank Marketing dataset to train and evaluate three classification algorithms and provides an interactive Streamlit application for making predictions.

### Objectives
- Explore customer and marketing campaign characteristics.
- Develop machine learning models for subscription prediction.
- Compare Logistic Regression, Decision Tree and Random Forest.
- Identify influential predictive features.
- Evaluate model performance using classification metrics.
- Develop an interactive prediction application.

### Machine Learning Models
1. Logistic Regression
2. Decision Tree
3. Random Forest

Logistic Regression was selected for the application based on its overall balance of recall, F1-score and ROC-AUC.

### Dataset
The secondary dataset is the UCI Bank Marketing dataset.

Source: https://archive.ics.uci.edu/dataset/222/bank+marketing

The project also includes a separate survey analysis component exploring customer awareness, preferences and future term deposit investment intentions.

### Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Jupyter Notebook

### How to Run the Project

1. Clone or download this repository.
2. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit application:

   ```bash
   python -m streamlit run app.py
   ```

### Project Limitations
- The prediction model uses historical Portuguese bank marketing data.
- Predictions may not generalise to current Sri Lankan banking customers.
- Predictive relationships do not establish causation.
- The application is an academic prototype and is not a production banking system.

### Author
Developed as an academic machine learning project.
