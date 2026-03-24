import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import datasets 
import joblib

from datasets import load_dataset

# Load the dataset
ds = load_dataset("zeroshot/twitter-financial-news-sentiment")

# Get the data from the dataset (we'll convert it to a pandas DataFrame first)
data = ds['train']  # We’ll use the training split for now
df = data.to_pandas()

# Extract the text and labels
X = df['text']
y = df['label']

# Split the data into training and validation sets (80% train, 20% validation)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Create the TF-IDF vectorizer and fit it on the training text
vectorizer = TfidfVectorizer(max_features=5000)  # Limit to top 5000 features
X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)

print("TF-IDF transformation complete. Shape of training set:", X_train_tfidf.shape)

# Save the TF-IDF and labels for later use
joblib.dump((X_train_tfidf, y_train), 'tfidf_data.pkl')