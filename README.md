# Financial News Sentiment Analysis

This project trains a logistic regression model to classify financial news headlines into positive, neutral, or negative sentiment.

## Steps
1. Load the Hugging Face [Twitter Financial News Sentiment dataset ](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment).
2. Transform the headlines using TF-IDF.
3. Split the data into training and validation sets.
4. Train a logistic regression model with class weighting.
5. Evaluate the model on the validation set.
6. Visualize results with confusion matrices and class distribution plots.

## Files
- `sentiment_model.py`: Loads data, performs TF-IDF transformation.
- `train_model.py`: Trains and evaluates the model, saves validation results.
- `visualize.py`: Loads validation results and plots confusion matrix and class distribution.

## Requirements
- Python 3.14
- `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `pandas`, `datasets`

## Results
The model achieved 78% accuracy on the validation set, with a strong recall on the neutral class.
