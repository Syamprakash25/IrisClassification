from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
import pandas as pd

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target

print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nSpecies Names:")
print(iris.target_names)

print("\nStatistical Summary:")
print(df.describe())

# Features and Labels
X = df.drop("species", axis=1)

y = df["species"]

print("\nFeatures (X):")
print(X.head())

print("\nLabels (y):")
print(y.head())
# Split dataset into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)
# Train Logistic Regression model

model = LogisticRegression(max_iter=200)

model.fit(X_train, y_train)

print("\nModel Training Completed!")
# Make predictions

predictions = model.predict(X_test)

print("\nPredictions:")
print(predictions[:10])
accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:")
print(accuracy)
cm = confusion_matrix(y_test, predictions)

print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, predictions))
print("\nFirst 10 Predictions with Names:")

for pred in predictions[:10]:
    print(iris.target_names[pred])