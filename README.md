# Machine Learning Assignment 2 - Adult Census Income Classification

## A. Problem statement
Build and compare five supervised classification models to predict whether an individual's annual income is above USD 50,000 using demographic and employment-related census attributes. This is a binary classification problem.

## B. Dataset description
**Dataset:** Adult / Census Income  
**Source:** UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/2/adult  
**Citation:** Becker, B. & Kohavi, R. (1996). Adult [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20

The UCI record describes 48,842 instances and 14 predictor features. It contains numerical and categorical attributes and has missing values in `workclass`, `occupation`, and `native-country`. The target is `income`, with classes `<=50K` and `>50K`. The target distribution is imbalanced, so accuracy is not considered alone.

Predictors include age, workclass, fnlwgt, education, education-num, marital-status, occupation, relationship, race, sex, capital-gain, capital-loss, hours-per-week and native-country.

## C. GitHub Repository Link
**Paste your own public GitHub repository URL here after creating and pushing this project.**  
Do not submit this placeholder as a working repository link.

## D. Models used and evaluation
The program implements:
1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (KNN)
4. Gaussian Naive Bayes
5. Random Forest (Ensemble)

Each model is evaluated using Accuracy, ROC-AUC, Precision, Recall, F1-score and Matthews Correlation Coefficient (MCC). The actual comparison table and observations are generated in `RESULTS.md` after running the experiment. This avoids reporting invented or unexecuted metric values.

### Preprocessing
- Convert `?` and blank categorical entries to missing values.
- Remove exact duplicate records.
- Split data into 80% training and 20% testing using `stratify=y` and `random_state=42`.
- Numeric columns: median imputation followed by standard scaling.
- Categorical columns: most-frequent imputation followed by one-hot encoding.
- Fit the preprocessing pipeline on training data only, then transform the test data.
- The positive class is `>50K` (label 1).

### Model configurations
- Logistic Regression: `max_iter=1500`, balanced class weights.
- Decision Tree: `max_depth=18`, `min_samples_split=10`, balanced class weights.
- KNN: 7 neighbors, distance weighting.
- Gaussian Naive Bayes: default GaussianNB configuration.
- Random Forest: 250 trees, `max_depth=22`, `min_samples_split=5`, balanced-subsample class weights.

### Run instructions
Use Python 3.10 or later.

```bash
# 1. Create and activate a virtual environment (optional but recommended)
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the complete experiment (requires internet to fetch UCI data)
python main.py
```

The script creates:
- `test_data.csv` - raw holdout/test records and labels
- `model/` - fitted preprocessing object and all five fitted model files
- `outputs/model_comparison.csv` - all six evaluation metrics
- `outputs/all_metrics_comparison.png` - grouped comparison graph for all six metrics
- `outputs/class_distribution.png` - class-distribution graph
- `outputs/missing_values_before.csv` - missing-value audit
- `outputs/class_distribution.csv` - class counts
- `outputs/*_classification_report.txt` - class-wise precision/recall/F1
- `RESULTS.md` - generated metric table, model observations and AUC winner

## E. Results and observations
Run `python main.py` and copy the generated `RESULTS.md` content here. The overall winner is determined by the highest holdout ROC-AUC; consider F1 and MCC as additional measures because the classes are imbalanced. Do not pre-fill results before executing the code.

## F. Submission checklist
- [ ] Push the complete project to your own GitHub repository.
- [ ] Confirm `requirements.txt`, `README.md`, `main.py`, `model/`, `outputs/`, `test_data.csv`, and `RESULTS.md` are present.
- [ ] Run the program on BITS Virtual Lab.
- [ ] Capture a genuine screenshot of successful execution on BITS Virtual Lab.
- [ ] Add your GitHub repository URL, the genuine BITS Virtual Lab screenshot, and the complete README content to the final single PDF in the order specified by the assignment.

**Academic integrity note:** This project is a learning aid. Run it yourself, review the implementation and generated outputs, and make your own GitHub commits. The assignment explicitly warns against direct copy-paste submissions.
