import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("dataset.csv")

X = data["text"]
y = data["label"]

# Convert text to vectors
vectorizer = TfidfVectorizer()

X_vector = vectorizer.fit_transform(X)

# Train model
model = LogisticRegression()
model.fit(X_vector, y)

# Save model and vectorizer
pickle.dump((model, vectorizer), open("model.pkl", "wb"))

print("Model trained and saved!")