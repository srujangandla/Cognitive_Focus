# Cognitive Focus Prediction System

## Overview
The Cognitive Focus Prediction System is a Machine Learning project designed to predict a student's cognitive focus level based on factors such as sleep quality, fatigue, energy levels, distractions, and study habits.

The system analyzes student behavior patterns and provides insights into cognitive performance using multiple machine learning algorithms and explainable AI techniques.

---

## Problem Statement
Students often experience variations in focus and productivity due to lifestyle and study-related factors.

This project aims to:
- Predict cognitive focus levels.
- Identify factors affecting concentration.
- Provide interpretable predictions using explainable AI.

---

## Dataset
The dataset consists of:
- Real student survey responses.
- Synthetic data augmentation to improve model generalization.

### Input Features
- Sleep Hours
- Fatigue Level
- Energy Level
- Distraction Score
- Study Duration
- Break Frequency
- Stress Level

### Engineered Features
- Cognitive Overload
- Productive Efficiency
- Restoration Potential
- Memory Focus Alignment

---

## Machine Learning Models
The following models were trained and evaluated:

- Random Forest
- Gradient Boosting
- XGBoost
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Stacking Ensemble Model

---

## Explainable AI
Model predictions are interpreted using:

- SHAP (SHapley Additive Explanations)
- Feature Importance Analysis

This helps understand which factors contribute most to cognitive focus predictions.

---

## Results

| Model | Accuracy |
|---------|----------|
| Random Forest | 94.4% |
| Gradient Boosting | 100% |
| XGBoost | 94.4% |
| Logistic Regression | 88.9% |
| KNN | 64.8% |
| Stacking Ensemble | 100% |

Best Model: **GradientBoostingClassifier & Stacked Ensemble**

---

## Project Structure
CognitiveFocus/
│
├── Dataset/
├── models/
├── app.py
├── predictor.py
├── README.md
├── requirements.txt
└── notebooks/
└── Cognitive_Focus.ipynb


---

## Installation

Clone the repository:

```bash 
git clone https://github.com/your-username/CognitiveFocus.git
cd CognitiveFocus