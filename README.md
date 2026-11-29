# PhishGuard — Machine Learning-Based Phishing URL Detection

An undergraduate ML project that classifies URLs as **legitimate (0)** or **phishing (1)** using lightweight lexical and structural URL features. The pipeline does not visit websites and does not use webpage HTML, DNS, or WHOIS data.

## Kaggle dataset

This project is configured for the public Kaggle dataset **Phishing Site URLs**:

- Dataset: https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls
- Download with `python download_dataset.py` (uses `kagglehub`; Kaggle authentication/acceptance may be required).
- CSV files are copied into `data/raw/`.
- The training script detects common URL and label column names and normalizes common labels such as `phishing/legitimate`, `bad/good`, and `1/0`. If your downloaded CSV uses different labels, update `normalize_label()` in `train.py` after checking the source labels.

**Dataset note:** the ZIP includes the dataset downloader and source attribution, not a fabricated CSV. Download the original Kaggle data using the command above. The training script prints the cleaned row and class counts so you can record the exact dataset composition in your report.

## Models

1. Logistic Regression — StandardScaler + class-balanced LogisticRegression (`max_iter=2000`).
2. Decision Tree — class-balanced tree (`max_depth=16`, `min_samples_leaf=4`).
3. Random Forest — 250 trees, class-balanced bootstrap samples (`max_depth=22`, `min_samples_leaf=2`).

A stratified 80:20 train/test split is used (random state 42). The selected model is the one with the highest **test F1-score**. Accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, and classification report are saved in `reports/`.

## Setup (Windows)

```bash
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python download_dataset.py
python train.py
streamlit run app.py
```

If you already downloaded the Kaggle CSV manually, place it in `data/raw/` and run `python train.py`.

## Output files

- `models/phishing_detector.joblib` — selected trained model and feature schema.
- `reports/model_comparison.csv` — evaluation metrics for all three models.
- `reports/model_comparison.png` — model comparison chart.
- `reports/confusion_matrix.png` — confusion matrix for the selected model.
- `reports/classification_report.txt` — per-class precision/recall/F1.
- `reports/training_summary.json` — dataset counts, split details, and scores.

## Important evaluation note

No accuracy score is promised in advance. Actual scores depend on the downloaded dataset, label quality, duplicate URLs, and how representative the test split is. A random split can overestimate performance when related URLs or domains appear in both train and test sets. For a stronger research evaluation, test on a separate, independently collected dataset or use a domain-grouped/time-based split. Do not report training results as test accuracy.

## Project scope

Matches the proposal's lightweight URL-based approach: URL length, hostname/path/query structure, character counts, subdomains, IP-address presence, suspicious keywords, URL entropy, and related lexical indicators. It does not guarantee that any URL is safe or malicious; use it as an academic decision-support demonstration only.

## Team

- Lipsarani Sahoo
- Twinkle Mahato
