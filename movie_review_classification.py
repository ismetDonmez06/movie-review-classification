
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn import metrics

# -------------------------------------------------------------
# 1. Load Dataset
# -------------------------------------------------------------
# Dataset: moviereviews.tsv (2 columns: review, label)
df = pd.read_csv('../TextFiles/moviereviews.tsv', sep='\t')
df.dropna(inplace=True)  # remove NaN values

# Remove blank reviews (only whitespace)
blanks = []
for i, label, review in df.itertuples():
    if isinstance(review, str):
        if review.isspace():
            blanks.append(i)
df.drop(blanks, inplace=True)

# Features (reviews) and labels (sentiment)
X = df['review']
y = df['label']

# Train/Test Split (67% train, 33% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42
)

# -------------------------------------------------------------
# 2. Build Pipeline
# -------------------------------------------------------------
# Pipeline: 
# Step 1 - TF-IDF vectorization
# Step 2 - Linear Support Vector Classifier
text_clf = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', LinearSVC())
])

# Train model
print("🔹 Training Linear SVM...")
text_clf.fit(X_train, y_train)

# -------------------------------------------------------------
# 3. Predictions and Evaluation
# -------------------------------------------------------------
# Predict on test set
predictions = text_clf.predict(X_test)

# Confusion matrix
print("\nConfusion Matrix:")
print(metrics.confusion_matrix(y_test, predictions))

# Classification report (Precision, Recall, F1-score)
print("\nClassification Report:")
print(metrics.classification_report(y_test, predictions))

# Accuracy score
print("\nAccuracy Score:")
print(metrics.accuracy_score(y_test, predictions))
