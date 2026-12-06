import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib


url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
print("Downloading dataset...")
df = pd.read_csv(url)

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)


features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'Contract', 'InternetService']
X = pd.get_dummies(df[features], drop_first=True)
y = df['Churn'].map({'Yes': 1, 'No': 0})

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

acc = accuracy_score(y_test, model.predict(X_test))
print(f"Model Accuracy: {acc:.2f}")

joblib.dump({'model': model, 'columns': X.columns.tolist()}, 'model/churn_model.pkl')
print("Model saved successfully in model/churn_model.pkl!")
