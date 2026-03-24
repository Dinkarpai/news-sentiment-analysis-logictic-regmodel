import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


y_val, y_pred = joblib.load('validation_results.pkl')

# Load the validation predictions from your previous model
X_train_tfidf, y_train = joblib.load('tfidf_data.pkl')

# We assume you have made predictions earlier and saved them, or you can run the model again on X_train_tfidf
# For example:
# y_pred = model.predict(X_train_tfidf)

# For visualization, let's assume y_pred is available
# (Replace this with your actual predictions from the model on the validation set)

# Plot Confusion Matrix
cm = confusion_matrix(y_val, y_pred)  # Use validation data here
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=['0', '1', '2'], yticklabels=['0', '1', '2'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.savefig('/Users/dinkarpai/financial-news-sentiment-analysis/screenshots/confusion_matrix.png')
plt.show()

# Plot Class Distribution
plt.figure(figsize=(8, 6))
sns.countplot(x=y_train)
plt.xlabel('Class')
plt.ylabel('Count')
plt.title('Class Distribution')
plt.savefig('/Users/dinkarpai/financial-news-sentiment-analysis/screenshots/class_distribution.png')
plt.show()