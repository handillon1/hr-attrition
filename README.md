# HR Employee Attrition: Who Is Likely to Leave, and What Would Keep Them

An end-to-end machine-learning project on IBM's HR Analytics dataset: predict which employees are likely to leave, explain what drives that risk, and estimate which retention programme is worth piloting first.

## TL;DR

- **Model:** Logistic Regression was the best of 5 classifiers (**0.83 cross-validated ROC-AUC**). With a decision threshold chosen on the training data, it caught **66% of leavers** on the held-out test set (57% at the default 0.50 cutoff), and the employees it flagged left at **2.4x the base rate**.
- **Overtime is the strongest driver.** It ranks #1 by model coefficient and by permutation importance. In the raw data, 30.5% of overtime workers left vs 10.4% of everyone else.
- **Risk tiers:** each employee was scored by a model that never saw them. The **High tier (267 employees) had 52% attrition**, versus **5% in the Low tier** (879 employees).
- **What to pilot first:** removing overtime for the 169 high-risk employees who work it lowers their predicted attrition from **57% to 21%**. A pilot of **27 employees per group** would be enough to confirm the effect.

![What pushes employees to leave: top 10 drivers, led by working overtime](figures/attrition_drivers.png)

## Business Question

> Which employees are most likely to leave, why, and which retention programme should HR test first?

## Dataset

[IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset): 1,470 employees and 35 columns covering demographics, role, pay, satisfaction scores, tenure and overtime. 237 employees (16.1%) left, so the classes are imbalanced. The dataset is fictional, created by IBM data scientists for education.

## Approach

### 1. Data preparation (`01_data.ipynb`)
- Drop columns with no variation (`EmployeeCount`, `StandardHours`, `Over18`) and encode categorical fields.
- Engineer features the raw columns miss: promotion-to-tenure ratio, income per year at the company, tenure buckets (0–2, 3–5, 6–10, 10+ years), and commute distance × work-life balance.

### 2. Exploratory analysis (`02_eda.ipynb`)
Attrition by department, job role, overtime, commute, satisfaction, tenure and pay level.

![Attrition by tenure, with and without overtime](figures/attrition_by_tenure_overtime.png)

### 3. Modeling, drivers and risk tiers (`03_modeling.ipynb`)
- **Five classifiers** on a stratified 80/20 split: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost.
- **Model choice uses the training data only** (5-fold cross-validated ROC-AUC). The test set is scored once, at the end.

| Model | CV ROC-AUC (train) | Test ROC-AUC |
|---|:--:|:--:|
| **Logistic Regression** | **0.829** | **0.814** |
| XGBoost | 0.799 | 0.751 |
| Gradient Boosting | 0.799 | 0.779 |
| Random Forest | 0.765 | 0.770 |
| Decision Tree | 0.604 | 0.638 |

- **Decision threshold:** chosen on cross-validated training predictions to catch about 75% of leavers, then checked once on the test set (294 employees, 47 leavers, so each leaver is about 2 points of recall).

| Threshold | Leavers caught | Precision | Employees flagged |
|---|:--:|:--:|:--:|
| Default (0.50) | 57.4% | 37.5% | 24.5% |
| Chosen on training data (0.46) | **66.0%** | 37.8% | 27.9% |

- **Drivers:** signed model coefficients, permutation importance and SHAP values.
- **Risk tiers:** scores come from an unweighted logistic regression, so predicted probabilities match real attrition rates, and every employee is scored **out-of-fold**, by a model that didn't train on them. Cutoffs: Low < 10%, Medium 10–30%, High ≥ 30% (the base rate is 16%).

| Tier | Employees | Predicted risk | Actually left |
|---|:--:|:--:|:--:|
| High | 267 (18%) | 57.6% | **51.7%** |
| Medium | 324 (22%) | 17.8% | 17.0% |
| Low | 879 (60%) | 3.0% | **5.0%** |

![Attrition by risk tier, predicted vs actual](figures/risk_tiers.png)

### 4. What-if analysis and pilot sizing (`04_testing.ipynb`)
For the high-risk employees each programme applies to, change one feature, re-score them through the model, and compare predicted attrition before and after. Then size the A/B pilot (5% significance, 80% power) that would be needed to confirm each effect for real.

| Programme | Eligible high-risk employees | Predicted attrition: now → after | Pilot size per group |
|---|:--:|:--:|:--:|
| **Reduced overtime** | 169 | 57.4% → **21.1%** (−63%) | **27** |
| Reduced business travel (one level down) | 254 | 55.8% → 36.9% (−34%) | 109 |
| Retention bonus (*assumed* 28% effect) | 267 | 55.4% → 39.9% (−28%) | 162 |

The retention bonus has no matching feature in the data, so its effect is an assumption, included only as a benchmark.

![Model-based what-if: which retention programme to pilot first](figures/whatif_programmes.png)

## Key Findings

- **Overtime is the strongest driver of attrition**, both in the raw data (30.5% vs 10.4%) and in the model, where it ranks first by coefficient and by permutation importance.
- **Frequent business travel and long gaps since the last promotion** are the next strongest drivers, followed by lab technician and sales roles.
- **High job involvement, better work-life balance and longer tenure** are the strongest signs an employee will stay.
- **Attrition is highest in the first two years**, especially for employees working overtime.
- **The model ranks risk well enough to act on:** the High tier is 18% of the workforce but contains 58% of everyone who left, and its attrition rate is about 10x the Low tier's.

## Recommendations

- **Pilot an overtime reduction first.** It has the largest model-estimated effect and needs the smallest pilot: 27 employees per group, out of 169 eligible high-risk overtime workers.
- **Use the High tier as the retention watch list.** 267 employees, about half of whom are predicted to leave, is a manageable list for HR business partners to review.
- **Review promotion timing** for high-risk employees who have gone longest without a promotion, the third-strongest driver.
- **Treat travel reduction as a second pilot.** Its estimated effect is about half the overtime effect and it needs a much larger pilot (109 per group).
- **Don't fund a retention bonus on this analysis.** The data can't estimate its effect; it would need its own pilot.

## Limitations

- **Fictional data.** IBM created this dataset for teaching, so the findings show the method, not facts about a real company.
- **Model-based, not causal.** The what-if results show what the model predicts if one feature changes. Overtime may stand in for workload, role or manager effects, which is why each programme ends with a pilot size rather than a rollout recommendation.
- **Small test set.** 47 leavers in the test set means each one moves recall by about 2 points; cross-validated results are the more stable guide.
- **One snapshot.** There's no timeline, so the model can't say when someone is likely to leave.
- **Fairness.** The features include age, gender and marital status. A real deployment would need a fairness review, and likely the removal of protected attributes, before scoring employees.

## Project Structure

```
hr-attrition/
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv   # raw IBM dataset
├── notebook/
│   ├── 01_data.ipynb        # cleaning + feature engineering
│   ├── 02_eda.ipynb         # exploratory analysis
│   ├── 03_modeling.ipynb    # model comparison, threshold, drivers, risk tiers
│   └── 04_testing.ipynb     # what-if analysis + pilot sizing
├── figures/                 # charts used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

## Tech Stack

- **Core:** Python 3.10+, pandas, NumPy
- **Modeling:** scikit-learn, XGBoost
- **Explainability:** SHAP, permutation importance
- **Statistics:** statsmodels (power analysis for pilot sizing)
- **Visualization:** matplotlib, seaborn

## How to Run

```bash
# 1. Clone
git clone https://github.com/handillon1/hr-attrition.git
cd hr-attrition

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter and run the notebooks in order
jupyter notebook
```

Run the notebooks in order: `01 → 02 → 03 → 04`. Notebooks 03 and 04 load the pickled outputs of the notebook before them (`df_cleaned.pkl`, `model_artifacts.pkl`); these are gitignored and recreated when you run the notebooks.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).

The IBM HR Analytics dataset is a fictional, IBM-published dataset distributed for educational use.