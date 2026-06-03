# Task 3: AI candidate Screening & Resume Classification System

## 📌 Project Overview
This project establishes an enterprise-grade candidate screening pipeline that automates the initial stages of a recruitment funnel. By leveraging Natural Language Processing (NLP) and multi-class linear modeling, the system ingests raw, unstructured resume text documents and automatically classifies the applicant into one of 25 distinct professional job domains (e.g., Data Science, DevOps, Health and Fitness, Java Developer). 

This pipeline dramatically cuts down human screening overhead by matching resume keyword profiles directly to departmental roles with mathematical precision.

---

## 📊 Dataset & Configuration

### 1. Data Source
The machine learning architecture is trained on the classic Kaggle Resume Dataset, which aggregates real-world candidate text records distributed across diverse corporate verticals.
* **Download Link:** [Kaggle Resume Dataset (Resume.csv)](https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset)

### 2. Local Repository Setup & `.gitignore`
To follow industry best practices for source control, the bulky raw data files are excluded from version tracking, while the generated analytics assets are retained for internship performance review.

Structure your local directory exactly like this:
```text
├── task3-model.py
├── Resume.csv
├── resume_screening_matrix.png   <-- Generated automatically after run
├── .gitignore
└── README.md
