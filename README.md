# Sciqus AI / ML Tasks — Simple & Explainable Solutions

Clean, transparent machine learning implementations focused on data integrity, leakage detection, imbalance-aware evaluation, and clear reasoning (no deep learning, no AutoML).

---

## Combined Submission PDF

- **All-in-One Submission PDF (Backend Task + AI Task 1 + AI Task 2 + Executed Notebook PDFs):** [`Sciqus_Complete_Tasks_Submission.pdf`](Sciqus_Complete_Tasks_Submission.pdf)
- **Backend Task Repository:** [`Pras2005/student-course-management-backend`](https://github.com/Pras2005/student-course-management-backend)

---

## Repository Structure

```text
.
├── Sciqus_Complete_Tasks_Submission.pdf         # Combined plain-English PDF (Backend + AI 1 & 2 + Notebooks)
├── task1/
│   ├── dataset.csv                              # 10,000 industrial machine operations
│   ├── AI_Task_1_Predictive_Maintenance.ipynb   # Executed Jupyter Notebook with explanations
│   ├── AI_Task_1_Notebook.pdf                   # Rendered PDF of the executed notebook
│   ├── AI_Task_1_Report.tex                     # LaTeX source for the explanation report
│   ├── AI_Task_1_Report.pdf                     # 2-page Times New Roman PDF report
│   ├── task1_evaluation.png                     # Confusion Matrix & Feature Importance figure
│   └── README.md
├── task2/
│   ├── original_notebook.ipynb                  # Original provided Colab notebook
│   ├── AI_Task_2_Evaluation_Improved.ipynb      # Improved, executed Colab/Jupyter Notebook
│   ├── AI_Task_2_Notebook.pdf                   # Rendered PDF of the executed notebook
│   ├── AI_Task_2_Evaluation_Report.tex          # LaTeX source for the 2-page review report
│   ├── AI_Task_2_Evaluation_Report.pdf          # 2-page Times New Roman PDF report
│   └── README.md
└── requirements.txt
```

---

## AI Task 1: Industrial Machine Failure Prediction ([`task1/`](task1/))

- **Data Findings:** 10,000 rows, zero missing values, severe class imbalance (**3.39% failures**), **direct target leakage in `Failure Type`** (dropped), identifier columns (`UDI`, `Product ID` dropped), and 27 label-mismatch rows documented.
- **Simple Explainable Model:** Scikit-learn `Pipeline` (`StandardScaler` + `OneHotEncoder`) with two physics-based features (`Temp_diff` and `Power`), comparing `DummyClassifier`, `LogisticRegression`, `DecisionTreeClassifier`, and `RandomForestClassifier` via 5-fold stratified cross-validation.
- **Holdout Test Performance (2,000 rows, 68 failures):**
  - Random Forest (default threshold 0.50): **Precision 0.945, Recall 0.765, F1 0.846, ROC-AUC 0.981, PR-AUC 0.893** (3 false alarms).
  - Random Forest (threshold 0.30): **Precision 0.864, Recall 0.838, F1 0.851** (57/68 failures caught, 9 false alarms).
- **Deliverables:** [`task1/AI_Task_1_Predictive_Maintenance.ipynb`](task1/AI_Task_1_Predictive_Maintenance.ipynb) and [`task1/AI_Task_1_Report.pdf`](task1/AI_Task_1_Report.pdf).

---

## AI Task 2: ML Evaluation Audit & Improvement ([`task2/`](task2/))

- **What Was Wrong in the Provided Notebook (`accuracy = 1.0`):**
  1. **Direct target leakage:** `feature_4 = y` (`corr = 1.0000`, carrying **98.05%** of Random Forest importance).
  2. **Severe class imbalance (98% vs. 2%):** Accuracy alone hides zero recall (`DummyClassifier` also scores 98.0% accuracy).
  3. **No real signal in `feature_1..3`:** Drawn from independent normal distributions unrelated to `y`.
  4. **Unstratified split & no baseline / confusion matrix / imbalance-aware metrics.**
- **Realistic Results After Removing Leakage (5-Fold Stratified CV):**
  - Default Random Forest still reports **98.0% accuracy** while achieving **0.000 Recall and 0.000 F1**.
  - Balanced models yield **ROC-AUC ≈ 0.51** and **PR-AUC ≈ 0.02–0.03** (random chance), proving deployment should be blocked until truly predictive features are collected.
- **Deliverables:** [`task2/AI_Task_2_Evaluation_Improved.ipynb`](task2/AI_Task_2_Evaluation_Improved.ipynb) and [`task2/AI_Task_2_Evaluation_Report.pdf`](task2/AI_Task_2_Evaluation_Report.pdf).

---

## Quick Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```
