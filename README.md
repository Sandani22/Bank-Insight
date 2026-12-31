# Bank Insight

## Intelligent Bank Term Deposit Subscription Prediction Using Machine Learning

\<p align="center">   \*\*An academic machine learning project for predicting bank term deposit subscriptions and exploring customer investment intentions.\*\* \</p>

---

## 1. Project Overview

Bank Insight is a machine learning-based project that investigates the prediction of bank term deposit subscriptions using customer and marketing campaign characteristics.

The project develops and evaluates three supervised machine learning classification algorithms: Logistic Regression, Decision Tree and Random Forest. It also includes a supplementary survey analysis exploring customer awareness, investment preferences and future intentions regarding bank term deposits.

An interactive Streamlit application was developed to demonstrate the selected prediction model.

## 2. Research Aim

To develop and evaluate machine learning models for predicting bank term deposit subscriptions and identify customer and marketing campaign characteristics that provide useful predictive information.

## 3. Research Objectives

- Explore customer demographic, banking and marketing campaign characteristics.
- Analyse customer awareness, preferences and future investment intentions using survey data.
- Develop and compare machine learning classification models.
- Identify influential predictive features.
- Evaluate model performance using appropriate classification metrics.
- Develop an interactive application demonstrating the selected model.

## 4. Datasets

### 4.1 UCI Bank Marketing Dataset

The primary machine learning component uses the UCI Bank Marketing Additional Full dataset.

- **Source:** UCI Machine Learning Repository
- **Observations:** 41,188
- **Features:** 20 predictors
- **Target variable:** `y`
- **Classification task:** Binary classification (`yes` / `no`)

Dataset: [https://archive.ics.uci.edu/dataset/222/bank+marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)

The dataset contains customer demographic, financial and campaign-related information from historical Portuguese bank marketing campaigns.

### 4.2 Customer Investment Survey

A separate questionnaire-based dataset was analysed to explore customer awareness, preferences and future investment intentions regarding bank term deposits.

The survey analysis includes demographic summaries, awareness, previous investment experience, decision factors and investment intention.

**Note:** The survey and UCI datasets are analysed separately. The survey responses are not used to train or validate the UCI prediction models.

## 5. Data Analysis and Methodology

The project follows these main stages:

1. Data understanding and exploratory data analysis.
2. Data cleaning and preprocessing.
3. Feature preparation and encoding.
4. Training and testing machine learning models.
5. Model performance evaluation.
6. Predictive feature importance analysis.
7. Development of a Streamlit application.

The `duration` variable was excluded from the prediction models because call duration is only known after a marketing call has taken place.

A stratified training and testing split was used for the main model evaluation.

## 6. Machine Learning Algorithms

Three classification algorithms were implemented:

- **Logistic Regression:** A linear classification algorithm used as the selected prediction model.
- **Decision Tree:** A tree-based algorithm that learns decision rules from the data.
- **Random Forest:** An ensemble algorithm that combines multiple decision trees.

Class weighting was used to address the imbalance between subscription and non-subscription outcomes.

## 7. Model Performance

The following results were obtained from the held-out test dataset.

| Model               | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| ------------------- | -------: | --------: | -----: | -------: | ------: |
| Logistic Regression |   83.50% |    36.79% | 64.66% |   46.89% |  80.09% |
| Decision Tree       |   84.68% |    32.16% | 32.44% |   32.30% |  61.92% |
| Random Forest       |   89.48% |    56.59% | 28.23% |   37.67% |  78.23% |

### Selected Model: Logistic Regression

Logistic Regression was selected for the Streamlit application because it achieved the highest recall, F1-score and ROC-AUC among the evaluated models.

Its recall of approximately 64.66% indicates that it identified a larger proportion of actual subscribers than the other evaluated models.

## 8. Feature Importance

Permutation importance was used to investigate the contribution of individual features to model performance.

The employment variation rate (`emp.var.rate`) was the most influential feature in the analysis, followed by the consumer price index, month and contact method.

These results represent predictive associations within the fitted model and should not be interpreted as causal relationships.

## 9. Streamlit Application

The project includes an interactive application developed using Streamlit.

The application allows users to:

- Enter customer and campaign-related information.
- Include relevant economic indicators.
- Generate a model subscription score.
- View the prediction result.

## Application Preview

The following screenshots demonstrate the Bank Insight prediction interface and its subscription prediction functionality.

![Bank Insight Prediction Interface - View 1](screenshots/bank-insight-app1.png)

![Bank Insight Prediction Interface - View 2](screenshots/bank-insight-app2.png)

### Run the application locally

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
python -m streamlit run app.py
```

## 10. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Jupyter Notebook

## 11. Project Structure

Bank-Insight/
│
├── data/
│   └── bank-additional-full.csv
│
├── models/
│   └── bank_subscription_model.joblib
│
├── notebooks/
│   ├── model_training.ipynb
│   └── survey_analysis.ipynb
│
├── results/
│   └── survey_eda_charts/
│       ├── 01_age_distribution.png
│       ├── 02_employment_distribution.png
│       └── ... (other EDA charts and summary files)
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore

## 12. Limitations

- The machine learning dataset represents historical Portuguese bank marketing campaigns.
- The model may not generalise directly to current Sri Lankan banking customers.
- The dataset contains an imbalanced target variable.
- Predictive associations do not establish causal relationships.
- The Streamlit application is an academic prototype, not a production banking system.
- The survey measures self-reported attitudes and intentions rather than observed investment behaviour.

## 13. Future Improvements

- Evaluate the model using more recent and geographically relevant banking datasets.
- Improve temporal validation and model generalisation.
- Explore additional classification algorithms and hyperparameter optimisation.
- Investigate probability calibration and more detailed model explanations.
- Improve the application with more realistic customer input profiles.

## 14. Project Deliverables

- Machine learning training notebook.
- Survey analysis notebook.
- Trained Logistic Regression model.
- Interactive Streamlit application.
- Exploratory data analysis charts.
- Final academic research report.
- Project presentation.

**Final report:** To be added.

**Project presentation:** To be added.

## 15. Author

Developed as an academic machine learning research project.

## 16. Acknowledgements and References

Moro, S., Rita, P., & Cortez, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems, 62*, 22–31. [https://doi.org/10.1016/j.dss.2014.03.001](https://doi.org/10.1016/j.dss.2014.03.001)

UCI Machine Learning Repository. Bank Marketing Dataset. [https://archive.ics.uci.edu/dataset/222/bank+marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)

---

\<p align="center">
&#x20; \*\*Bank Insight — Machine Learning for Banking Analytics\*\*
\</p>
