# Student Academic Performance Prediction Using Machine Learning

## 1. Abstract
This project demonstrates a machine-learning approach for estimating a numerical student score from selected input features. The workflow includes data inspection, preprocessing, exploratory data analysis, model training, evaluation, and an interactive dashboard. The included dataset is synthetic demonstration data; replace it with an approved real dataset if required by the course.

## 2. Introduction
Student performance can be associated with multiple academic and routine-related factors. Data Science provides methods to explore such relationships and build predictive models. This project demonstrates a regression workflow for estimating a final score from study hours, attendance, previous score, assignment score, and sleep hours.

## 3. Problem Statement
To develop a simple application that accepts selected student-related inputs and estimates a final score using a trained regression model.

## 4. Objectives
- Load and inspect a structured dataset.
- Perform basic exploratory data analysis.
- Prepare input features and target values.
- Train and compare regression models.
- Evaluate model performance using standard metrics.
- Develop an interactive prediction interface.

## 5. Dataset Description
Dataset file: `data/student_performance_demo.csv`

Rows: 1,000 generated sample records.

Features: study_hours, attendance_percentage, previous_score, assignment_score, sleep_hours.

Target: final_score.

**Data provenance:** The included data is synthetically generated for demonstration. State the source and collection method here if you replace it with an approved real dataset.

## 6. Tools and Technologies
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Streamlit, and VS Code / Google Colab.

## 7. Methodology
1. Load the CSV dataset.
2. Inspect data types and missing values.
3. Visualise score distributions and feature relationships.
4. Separate features and target.
5. Split records into training and testing sets.
6. Train Linear Regression and Random Forest Regression models.
7. Compare models using MAE, RMSE, and R².
8. Save the selected model and connect it to the Streamlit application.

## 8. Results
After running `python train_model.py`, copy the actual values from `outputs/model_comparison.csv` into this section.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | Fill after running | Fill after running | Fill after running |
| Random Forest | Fill after running | Fill after running | Fill after running |

Do not invent or estimate evaluation results.

## 9. Conclusion
The project demonstrates an end-to-end regression workflow and an interactive interface for estimating a numerical score. The reliability of any real-world interpretation depends on using a suitable, representative, ethically sourced dataset and validating the model appropriately.

## 10. Future Scope
- Use a larger, approved real-world dataset.
- Include more relevant and ethically collected features.
- Compare additional algorithms.
- Add model monitoring and explainability.
- Validate performance across different student groups to identify potential bias.
