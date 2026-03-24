import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.model_selection import train_test_split

# Load the TF-IDF data we saved earlier
X_train_tfidf, y_train = joblib.load('tfidf_data.pkl')

# Now split the data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X_train_tfidf, y_train, test_size=0.2, random_state=42)

# Create and train the logistic regression model on the training set
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train, y_train)

# Make predictions on the validation set
y_pred = model.predict(X_val)

# Save the validation labels and predictions
joblib.dump((y_val, y_pred), 'validation_results.pkl')

# Evaluate
print("Accuracy on validation set:", accuracy_score(y_val, y_pred))
print("Classification Report on validation set:\n", classification_report(y_val, y_pred))
print("Confusion Matrix on validation set:\n", confusion_matrix(y_val, y_pred))