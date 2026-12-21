# 🛍️ H&M Personalized Fashion Recommendations

### A Big Data and Deep Learning-Based Personalized Fashion Recommendation System

## 📌 Project Overview

The **H&M Personalized Fashion Recommendations** project aims to develop an intelligent recommendation system that suggests relevant fashion products to customers based on their historical purchasing behaviour, customer characteristics, product attributes, and contextual information.

The project uses Big Data processing techniques and a Two-Tower Deep Learning architecture to learn customer preferences and product representations, enabling personalized product recommendations.

## 🎯 Project Objectives

- Process large-scale customer, product, and transaction datasets.
- Perform data cleaning, preprocessing, and feature engineering.
- Analyze customer purchasing behaviour and product popularity.
- Develop a Two-Tower Deep Learning recommendation architecture.
- Generate customer and product embeddings.
- Retrieve personalized Top-K fashion recommendations.
- Evaluate recommendation quality using ranking metrics.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.9 |
| Big Data Processing | PySpark 4.0.1 |
| Deep Learning | TensorFlow, Keras |
| Data Manipulation | Pandas, NumPy |
| Development Environment | VS Code, Jupyter Notebook |
| Data Storage | CSV, Parquet |
| Runtime | Java 17, Hadoop |
| Version Control | Git, GitHub |

## 📂 Dataset Description

The project uses the H&M Personalized Fashion Recommendations dataset.

Three primary datasets are used:

| Dataset | Description |
|---|---|
| `articles.csv` | Product information, categories, colours, and garment details |
| `customers.csv` | Customer information, age, and membership details |
| `transactions_train.csv` | Historical customer purchase transactions |

*Dataset source: [Kaggle – H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations)*

## 🗂️ Project Structure

```text
HM_Recommendation/
│
├── data/
│   ├── processed/
│   │   ├── transactions/
│   │   ├── customer_features/
│   │   ├── article_features/
│   │   ├── contextual_features/
│   │   └── train_test/
│   │
│   └── vocabularies/
│
├── models/
│   ├── week2_query_tower.keras
│   └── week2_candidate_tower.keras
│
├── outputs/
│
├── logs/
│
├── src/
│   ├── config.py
│   ├── spark_session.py
│   ├── run_week1.py
│   └── run_week2.py
│
├── notebooks/
│
├── requirements.txt
└── README.md
```

*Note: The structure shows the main project components. Additional source modules and output files may be added as development progresses.*

---

# 📅 Development Progress

## ✅ Week 1 – Big Data Processing and Feature Engineering

### Objective

To process the raw H&M datasets and create structured features for the recommendation model.

### Tasks Completed

- Configured the Python development environment.
- Installed and configured PySpark.
- Configured Java 17 and Hadoop for Windows.
- Loaded customer, article, and transaction datasets.
- Performed data preprocessing and cleaning.
- Integrated customer, product, and transaction information.
- Developed customer behavioural features.
- Created product and contextual features.
- Generated temporal and purchase-history features.
- Stored processed datasets in Parquet format.

### Feature Engineering

| Feature Category | Features |
|---|---|
| Customer Features | Customer ID, age, age bucket, membership status |
| Product Features | Product type, product group, colour group, garment group |
| Transaction Features | Purchase date, price, sales channel |
| Temporal Features | Purchase day, month, year, quarter, weekend |
| Behavioural Features | Historical purchase count, days since previous purchase |
| Popularity Features | Daily sales, 7-day popularity, 30-day popularity |

### Week 1 Result

- Successfully processed **31,788,324 contextual records**.
- Generated customer, product, temporal, and behavioural features.
- Saved the processed contextual dataset in Parquet format.

**Status: Completed successfully.**

---

## ✅ Week 2 – Two-Tower Deep Learning Model

### Objective

To develop a Two-Tower Deep Learning architecture that learns customer preferences and product representations.

### Architecture

The recommendation system consists of two neural network towers.

**1. Customer Query Tower**

Customer inputs include:

- Customer ID
- Age bucket
- Club membership status
- Fashion news frequency
- Numerical customer features

The tower generates a normalized **64-dimensional customer embedding**.

**2. Item Candidate Tower**

Product inputs include:

- Article ID
- Product type
- Product group
- Colour group
- Garment group
- Index name
- Numerical product features

The tower generates a normalized **64-dimensional item embedding**.

### Model Training

- Framework: TensorFlow and Keras
- Training records: 200,000
- Validation records: 20,000
- Training epochs: 5
- Validation split: Time-based
- Embedding dimension: 64

### Training Loss

| Epoch | Training Loss |
|---|---:|
| 1 | 6.07514 |
| 2 | 5.48993 |
| 3 | 4.33328 |
| 4 | 3.24488 |
| 5 | 2.48032 |

The decreasing training loss indicates that the model learned patterns from the training data.

### Evaluation Results

| Metric | Result |
|---|---:|
| Recall@5 | 0.01797 |
| Recall@10 | 0.03525 |
| NDCG@5 | 0.00987 |
| NDCG@10 | 0.01544 |

### Saved Models

```text
models/
├── week2_query_tower.keras
├── week2_candidate_tower.keras
└── training_history
```

**Status: Two-Tower model successfully trained and saved.**

---

## 🚀 Upcoming Development

## Week 3 – Personalized Recommendation Generation and Ranking

Planned activities:

- Load the trained customer and item towers.
- Generate customer embeddings.
- Generate item embeddings for the product catalogue.
- Calculate customer-product similarity scores.
- Retrieve Top-10 and Top-20 product recommendations.
- Implement efficient candidate retrieval.
- Evaluate Precision@K, Recall@K, NDCG@K, and catalogue coverage.
- Save personalized recommendations.

## 📊 Future Enhancements

- Improve recommendation accuracy.
- Optimize candidate retrieval for large product catalogues.
- Introduce popularity-based recommendation baselines.
- Develop personalized ranking strategies.
- Explore cold-start recommendation techniques.
- Build an interactive recommendation dashboard using Streamlit.

## 📈 Expected System Workflow

```text
H&M Raw Datasets
       |
       v
Data Processing using PySpark
       |
       v
Feature Engineering
       |
       v
Contextual Feature Dataset
       |
       v
Two-Tower Deep Learning Model
       |
       +----------------------+
       |                      |
       v                      v
Customer Query Tower    Item Candidate Tower
       |                      |
       v                      v
Customer Embeddings     Item Embeddings
       |                      |
       +----------+-----------+
                  |
                  v
         Similarity Matching
                  |
                  v
       Personalized Top-K Items
                  |
                  v
       Recommendation Evaluation
```

## 📦 Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd HM_Recommendation
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment (Windows PowerShell)

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Java and Hadoop

The project requires a compatible Java installation and Hadoop Windows configuration for local Spark execution.

Configure the relevant environment variables according to your system.

### 6. Run the project

Run the Week 1 pipeline:

```bash
python -m src.run_week1
```

Run the Week 2 pipeline:

```bash
python -m src.run_week2
```

*Ensure that the H&M CSV datasets are placed in the expected project directory before execution.*

## 📚 Learning Outcomes

Through this project, the following concepts are explored:

- Big Data processing using PySpark.
- Data cleaning and feature engineering.
- Customer purchase behaviour analysis.
- Temporal and contextual feature extraction.
- Deep Learning using TensorFlow and Keras.
- Embedding-based recommendation systems.
- Two-Tower neural network architecture.
- Recommendation model evaluation.

## 👩‍💻 Author

**Ansha T V**

Data Science | Machine Learning | Big Data Analytics | Deep Learning

## 📄 Acknowledgements

- H&M Personalized Fashion Recommendations dataset – Kaggle.
- Python, Apache Spark, TensorFlow, and Keras communities.

---

⭐ If you find this project interesting, feel free to explore the repository and follow its development.
