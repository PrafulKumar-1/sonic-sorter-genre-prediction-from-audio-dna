import pandas as pd
import numpy as np
import librosa
import librosa.display
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# Generate synthetic audio features data
def generate_synthetic_data(num_samples=100):
    genres = ['Pop', 'Rock', 'Classical', 'Electronic']
    data = []
    for i in range(num_samples):
        genre = np.random.choice(genres)
        # Simulate audio features (replace with actual feature extraction later)
        feature1 = np.random.normal(loc=genres.index(genre) * 5, scale=2)
        feature2 = np.random.normal(loc=genres.index(genre) * 3, scale=1.5)
        feature3 = np.random.normal(loc=genres.index(genre) * 7, scale=2.5)
        data.append([feature1, feature2, feature3, genre])
    df = pd.DataFrame(data, columns=['feature1', 'feature2', 'feature3', 'genre'])
    return df

# Preprocess the data
def preprocess_data(df):
    X = df[['feature1', 'feature2', 'feature3']]
    y = df['genre']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale the features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test

# Train the model
def train_model(X_train, y_train):
    model = GaussianNB()
    model.fit(X_train, y_train)
    return model

# Evaluate the model
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    return accuracy, report

# Main function
def main():
    # Generate synthetic data
    df = generate_synthetic_data()

    # Preprocess the data
    X_train, X_test, y_train, y_test = preprocess_data(df)

    # Train the model
    model = train_model(X_train, y_train)

    # Evaluate the model
    accuracy, report = evaluate_model(model, X_test, y_test)

    print("Accuracy:", accuracy)
    print("Classification Report:\n", report)

if __name__ == "__main__":
    main()