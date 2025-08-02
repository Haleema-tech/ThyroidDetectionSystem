# 🧠 An Improved Framework for Detecting Thyroid Disease using Filter-Based Feature Selection and Stacking Ensemble

## 👩‍💻 Author
*Haleema Sadiya*  
Final Year CSE Student (Batch 2025)  
Aspiring Software Developer | Core Java • OOP • DSA | Passionate about ML in Healthcare

---

## 📌 Project Overview

This project proposes a robust machine learning framework for the *early detection of thyroid disease, leveraging the strengths of **filter-based feature selection* and a *stacking ensemble approach*.

The goal is to enhance diagnostic accuracy while ensuring computational efficiency—especially critical for real-time clinical use.

---

## 🧬 Problem Statement

- Traditional thyroid disease detection methods are time-consuming and sometimes unreliable.
- ML models often suffer from overfitting, irrelevant features, and poor generalization.
- Real-world medical datasets are noisy, imbalanced, and complex.

---

## ✅ Objectives

- 🧹 *Clean and preprocess real-world thyroid data*
- 🔍 *Use filter-based feature selection* (like Mutual Info & Chi-Square) to remove irrelevant features
- 🧠 *Train a stacking ensemble model* (Random Forest + XGBoost + Meta Learner using Logistic Regression)
- 📊 *Evaluate using Accuracy, ROC-AUC, and Confusion Matrix*
- 🌐 *Deploy a Flask web app* for user-friendly diagnosis and treatment suggestions

---

## ⚙ Tech Stack

- *Language*: Python 3.6  
- *Libraries*: Pandas, NumPy, Scikit-learn, XGBoost, Joblib  
- *ML Techniques*:  
  - Feature Selection (Mutual Info, Chi-Square)  
  - Random Oversampling for class balancing  
  - Stacking Ensemble with Voting Classifier  
- *Deployment*: Flask Web Framework

---

## 🚀 Features

- Handles missing values using *KNN Imputer*
- Solves class imbalance using *Random Oversampling*
- Real-time prediction with *confidence score*
- Treatment suggestions based on prediction (e.g., Levothyroxine for Hypothyroid)
- Web interface built with Flask — simple and accessible!

---

## 🧪 Results

- Achieved high *accuracy* and *ROC-AUC (up to 99.9%)* on real-world datasets
- Reduced overfitting with *feature selection*
- Improved generalization using ensemble approach

---

