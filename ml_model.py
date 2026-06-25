import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pdfplumber
from ollama_utils import extract_skills_llm
from ollama_utils import suggest_improvements

role_skills = {}

# load dataset
df = pd.read_csv("resume_dataset.csv")
df = df[['Resume_str', 'Category']]

# remove rows with missing values in training columns
df = df.dropna(subset=['Resume_str', 'Category'])

# normalize to strings and remove blank rows
df['Resume_str'] = df['Resume_str'].astype(str).str.strip()
df['Category'] = df['Category'].astype(str).str.strip()
df = df[(df['Resume_str'] != '') & (df['Category'] != '')]

# view first 5 rows
print(df['Resume_str'][0])

# checks categories
print(df['Category'].value_counts())
print("NaN in Category:", df['Category'].isna().sum())
print("Blank Category:", (df['Category'] == '').sum())

def clean_text(text):

    if text is None:
        return ""
    
    if not isinstance(text, str):
        text = str(text)

    text = re.sub(r'\s+', ' ', text)
    return text.lower()


def evaluate_and_print_metrics(y_true, y_predicted, y_predicted_proba, class_labels):
    accuracy = accuracy_score(y_true, y_predicted)
    precision = precision_score(y_true, y_predicted, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_predicted, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_predicted, average='weighted', zero_division=0)

    # Keep AUC safe for class-imbalance or missing-class edge cases in test splits.
    try:
        auc_roc = roc_auc_score(
            y_true,
            y_predicted_proba,
            labels=class_labels,
            multi_class='ovr',
            average='weighted'
        )
        auc_line = f"{auc_roc:.4f}"
    except ValueError as exc:
        auc_line = f"N/A ({exc})"

    print("\n=== Model Evaluation Metrics (Terminal Only) ===")
    print(f"Accuracy                 : {accuracy:.4f}")
    print(f"Precision (weighted)     : {precision:.4f}")
    print(f"Recall (weighted)        : {recall:.4f}")
    print(f"F1 Score (weighted)      : {f1:.4f}")
    print(f"AUC-ROC (OvR, weighted)  : {auc_line}")
    print("================================================\n")

df['cleaned_resume'] = df['Resume_str'].apply(clean_text)

vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['cleaned_resume'])
y = df['Category']
print(X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)

evaluate_and_print_metrics(y_test, y_pred, y_pred_proba, model.classes_)

def predict_role(resume_text):
    cleaned = clean_text(resume_text)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)
    return prediction[0]

# ATS Scoring
def calculate_ats_score(resume_skills, expected_role):
    required = role_skills.get(expected_role, [])
    
    matched = [skill for skill in required if skill in resume_skills]
    
    score = (len(matched) / len(required)) * 100 if required else 0
    
    return score, matched

# Missing Skills
def get_missing_skills(resume_skills, expected_role):
    required = role_skills.get(expected_role, [])
    
    missing = [skill for skill in required if skill not in resume_skills]
    
    return missing