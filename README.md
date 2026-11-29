# 🔐 Machine Learning-Based Phishing URL Detection

An intelligent phishing URL detection system built using Machine Learning and Streamlit. This project analyzes the lexical and structural characteristics of URLs to identify potentially malicious websites and distinguish them from legitimate ones.

The application allows users to enter a URL and receive a prediction along with an estimated phishing score.

---

## 📌 Table of Contents

- [About the Project](#-about-the-project)
- [Project Objectives](#-project-objectives)
- [Features](#-features)
- [Technologies Used](#-technologies-used)
- [Dataset](#-dataset)
- [Machine Learning Algorithms](#-machine-learning-algorithms)
- [Model Evaluation](#-model-evaluation)
- [Project Structure](#-project-structure)
- [Installation and Setup](#-installation-and-setup)
- [How to Run](#-how-to-run)
- [How It Works](#-how-it-works)
- [Limitations](#-limitations)
- [Future Improvements](#-future-improvements)
- [Contributors](#-contributors)

---

## 📖 About the Project

Phishing is a type of cyberattack in which attackers create fraudulent websites or URLs to trick users into revealing sensitive information such as passwords, banking credentials, and personal details.

Traditional users may find it difficult to distinguish legitimate URLs from phishing URLs.

To address this problem, we developed a Machine Learning-based phishing URL detection system that analyzes URL characteristics and predicts whether a given URL is potentially legitimate or phishing.

The project uses multiple classification algorithms and selects the best-performing model based on validation F1-score.

The final application is developed using **Streamlit**, providing a simple and interactive interface for URL analysis.

## 🎯 Project Objectives

- Detect potentially phishing URLs using Machine Learning.
- Extract meaningful lexical and structural URL features.
- Compare different classification algorithms.
- Select an effective model using validation performance.
- Reduce false-positive predictions through threshold tuning.
- Develop an interactive web application for real-time URL prediction.

## ✨ Features

- **URL Classification:** Predicts whether a URL is potentially legitimate or phishing.
- **Phishing Score:** Displays the model's estimated phishing score.
- **Multiple ML Algorithms:** Compares Logistic Regression, Decision Tree, and Random Forest.
- **Automatic Model Selection:** Selects the best model based on validation F1-score.
- **Threshold Optimization:** Tunes the classification threshold to control false positives.
- **Interactive Interface:** User-friendly Streamlit application.
- **Performance Reports:** Includes classification reports, confusion matrix, and model comparison visualizations.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib |
| Web Framework | Streamlit |
| Model Storage | Joblib |
| Dataset | Kaggle |

## 📊 Dataset

**Dataset Name:** Phishing Site URLs

**Source:** [Kaggle – Phishing Site URLs](https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls)

The dataset contains URLs labelled as:

- `good` – Legitimate URLs
- `bad` – Phishing URLs

**Original dataset information:**

| Class | Number of URLs |
|---|---:|
| Good | 392,924 |
| Bad | 156,422 |
| Total | 549,346 |

During preprocessing, duplicate URLs and URLs with conflicting labels were handled before model training.

The final cleaned dataset contained **507,186 unique URLs**.

**Important:** The dataset is not stored directly in this GitHub repository because of its size. Users must download it separately from Kaggle before training the model.

## 🤖 Machine Learning Algorithms

We implemented and compared three classification algorithms:

### 1. Logistic Regression
A supervised classification algorithm used as a baseline model to predict whether a URL belongs to the legitimate or phishing class.

### 2. Decision Tree Classifier
A tree-based algorithm that learns decision rules from URL features to classify potentially malicious URLs.

### 3. Random Forest Classifier
An ensemble learning algorithm that combines multiple decision trees to improve prediction performance and generalization.

**Final Selected Model: Random Forest**

Random Forest achieved the highest validation F1-score among the three evaluated algorithms.

## 📈 Model Evaluation

The dataset was divided into three subsets:

| Dataset Split | Percentage |
|---|---:|
| Training | 60% |
| Validation | 20% |
| Testing | 20% |

The validation dataset was used for model selection and classification threshold tuning. The final test dataset was kept separate for evaluating the selected model.

### Final Test Performance

The selected Random Forest model achieved the following results:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 92.53% |
| Precision | 87.93% |
| Recall | 77.50% |
| F1-Score | 82.39% |
| ROC-AUC | 96.59% |
| False Positive Rate | 3.09% |

### Threshold Optimization

Instead of using the default classification threshold of 0.50, we tuned the threshold using validation data.

- Target validation False Positive Rate: 3%
- Selected threshold: 0.6160 (approximately 61.6%)
- Validation False Positive Rate: 2.997%
- Validation Phishing Recall: 77.33%

This approach aims to reduce false-positive predictions while retaining phishing detection capability.

**Note:** These results represent performance on the held-out test dataset and do not guarantee the same performance on every real-world URL.

### Model Comparison

The project evaluates:

- Logistic Regression
- Decision Tree
- Random Forest

The comparison results and visualizations are available in the `reports/` directory.

## 📁 Project Structure

```text
Phishing_URL/
│
├── app.py
├── train.py
├── download_dataset.py
├── requirements.txt
├── README.md
├── PROJECT_DETAILS.txt
│
├── data/
│   └── raw/
│       └── phishing_site_urls.csv
│
├── models/
│   └── phishing_detector.joblib
│
├── reports/
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   └── training_summary.json
│
└── src/
    └── features.py
```

**Note:** The dataset and trained model shown above are generated or downloaded locally. They are excluded from this GitHub repository.

## ⚙️ Installation and Setup

Follow these steps to run the project on your local machine.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Lrs-5/Phishing_URL.git
```

Navigate into the project directory:

```bash
cd Phishing_URL
```

### Step 2: Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Download the Dataset

The dataset is hosted on Kaggle and is not included in this repository.

First, install the Kaggle CLI:

```bash
python -m pip install kaggle
```

Configure your Kaggle API credentials:

1. Log in to your Kaggle account.
2. Open your Kaggle account settings.
3. Generate a new API token.
4. Place the downloaded `kaggle.json` file inside:

   ```text
   C:\Users\YOUR_USERNAME\.kaggle\kaggle.json
   ```

5. Keep your Kaggle API credentials private. Never upload them to GitHub.

Create the dataset directory:

```bash
mkdir data\raw
```

Download and extract the dataset:

```bash
kaggle datasets download -d taruntiwarihp/phishing-site-urls -p data/raw --unzip
```

After extraction, ensure the dataset file is available at:

```text
data/raw/phishing_site_urls.csv
```

### Step 5: Train the Machine Learning Models

Run:

```bash
python train.py
```

This script performs data preprocessing, feature extraction, model training, validation-based model selection, threshold tuning, and final test evaluation.

It generates the trained model and evaluation reports locally.

The trained model is saved as:

```text
models/phishing_detector.joblib
```

### Step 6: Run the Streamlit Application

Once training is complete, launch the application:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

You can now enter a URL and check its prediction.

## 🔍 How It Works

The project follows these main steps:

1. **Data Collection:** Downloads the phishing URL dataset from Kaggle.
2. **Data Preprocessing:** Handles duplicate records and conflicting labels.
3. **Feature Extraction:** Extracts lexical and structural characteristics from URLs.
4. **Model Training:** Trains Logistic Regression, Decision Tree, and Random Forest classifiers.
5. **Model Selection:** Selects the best model based on validation F1-score.
6. **Threshold Tuning:** Selects a classification threshold using validation data to control false positives.
7. **Model Evaluation:** Evaluates the selected model on an independent test dataset.
8. **Deployment:** Uses Streamlit to provide an interactive URL detection interface.

## ⚠️ Limitations

- The model analyzes URL-based lexical and structural features only.
- It does not inspect the actual website content.
- It does not perform live DNS, WHOIS, or domain reputation checks.
- The phishing score is a model-generated estimate, not a verified real-world probability.
- A legitimate prediction does not guarantee that a website is safe.
- New phishing techniques and previously unseen URLs may affect prediction performance.

**Security Reminder:** Always verify a website's domain before entering passwords, payment details, or other sensitive information.

## 🚀 Future Improvements

- Integrate real-time threat intelligence APIs.
- Add domain reputation and WHOIS-based features.
- Analyze website content and HTML characteristics.
- Improve detection of previously unseen phishing techniques.
- Deploy the application on a cloud platform.
- Add more advanced Machine Learning and Deep Learning models.

## 👩‍💻 Contributors

**Lipsarani Sahoo**  
**Twinkle Mahato**

B.Tech – Computer Science and Engineering

---

## 📜 License

This project is developed for educational and academic purposes.

The dataset is provided by its original Kaggle publisher. Please refer to the dataset source for its licensing and usage terms.

---

⭐ If you find this project useful, consider giving the repository a star!
