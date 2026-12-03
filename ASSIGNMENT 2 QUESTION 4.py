#pip install -U scikit-learn pandas
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load the dataset
df = pd.read_csv("weather_data.csv")

# 2. Separate features (X) and target label (y)
X = df[["temperature", "humidity", "wind_speed", "pressure"]]
y = df["weather"]

# 3. Split data into training (75%) and testing (25%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# 4. Initialize and train the Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 5. Predict class labels and class probabilities on unseen test data
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 6. Evaluate model performance and inspect learned parameters
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Feature Coefficients:", dict(zip(X.columns, model.coef_[0])))
print("Intercept:", model.intercept_[0])
print("Predicted Rain Probabilities:", y_prob)