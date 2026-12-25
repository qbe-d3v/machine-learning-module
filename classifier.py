import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
# Load the extracted documents
df = pd.read_csv("extracted_documents.csv")

# Separate categories with only one document
category_counts = df["category"].value_counts()

single_document_categories = category_counts[
    category_counts < 2
].index

single_documents = df[
    df["category"].isin(single_document_categories)
]

remaining_documents = df[
    ~df["category"].isin(single_document_categories)
]

# Split the remaining documents into training and testing sets
train_data, test_data = train_test_split(
    remaining_documents,
    test_size=0.2,
    random_state=42,
    stratify=remaining_documents["category"]
)

# Keep single-example categories in the training set
train_data = pd.concat(
    [train_data, single_documents],
    ignore_index=True
)

# Display the results
print("Training documents:", len(train_data))
print("Testing documents:", len(test_data))

print("\nTraining category distribution:")
print(train_data["category"].value_counts())

print("\nTesting category distribution:")
print(test_data["category"].value_counts())
# Create the machine learning model
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("classifier", LinearSVC(class_weight="balanced"))
])

# Prepare training data
X_train = train_data["text"].fillna("").astype(str)
y_train = train_data["category"]

# Train the model
model.fit(X_train, y_train)

print("\nModel training completed!")
print("Categories learned:", model.classes_)
# Prepare testing data
X_test = test_data["text"].fillna("").astype(str)
y_test = test_data["category"]

# Make predictions
predictions = model.predict(X_test)

# Evaluate the model
print("\nModel Evaluation")
print("Accuracy:", accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=model.classes_,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=model.classes_
))
# Save the trained model
joblib.dump(model, "document_classifier.pkl")

print("\nModel saved successfully!")