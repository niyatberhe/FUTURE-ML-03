import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("Ingesting Kaggle resume dataset...")
df = pd.read_csv("./Resume.csv") 

print("\n🔍 Found columns in your CSV:", list(df.columns))
available_cols = list(df.columns)

text_col = next((c for c in available_cols if 'resume' in c.lower() or 'text' in c.lower()), None)
label_col = next((c for c in available_cols if 'category' in c.lower() or 'role' in c.lower() or 'label' in c.lower()), None)

print(f"🧬 Text Input Column: {text_col}")
print(f"🎯 Target Category Column: {label_col}")

df = df[[text_col, label_col]].dropna()

print("Running custom resume text preprocessing...")

def clean_resume_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+\s*', ' ', text)
    text = re.sub(r'RT|cc', ' ', text)
    text = re.sub(r'#\S+', ' ', text)
    text = re.sub(r'@\S+', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['Cleaned_Resume'] = df[text_col].apply(clean_resume_text)

print("Vectorizing resumes into mathematical feature matrices...")

vectorizer = TfidfVectorizer(stop_words='english', max_features=10000)
X = vectorizer.fit_transform(df['Cleaned_Resume'])
y = df[label_col]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Training candidate screening classifier...")

model = LogisticRegression(max_iter=1000, C=1.0)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\n================ 📄 CANDIDATE SCREENING PERFORMANCE REPORT ================")
print(f"Overall Classification Accuracy: {accuracy_score(y_test, predictions):.2%}")
print(classification_report(y_test, predictions))

plt.figure(figsize=(12, 10))
cm = confusion_matrix(y_test, predictions)
labels = sorted(list(y.unique()))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.title('Confusion Matrix: Resume Classification Matrix')
plt.xlabel('Predicted Job Categories')
plt.ylabel('Actual Job Categories')
plt.tight_layout()
plt.savefig('resume_screening_matrix.png')

print("\n[SUCCESS] Screening visuals saved to folder as: resume_screening_matrix.png")
plt.close()