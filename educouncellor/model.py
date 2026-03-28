import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle

# Load and clean dataset
file_path = "C:\Users\Laharika\OneDrive\Desktop\educouncellor\IIT seat allocation.csv"
df = pd.read_csv(file_path)

# Clean column names
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

# Drop rows with missing values in critical columns
required_columns = ['gender', 'quota', 'seat_type', 'opening_rank', 'closing_rank', 'academic_program_name', 'institute']
df = df.dropna(subset=required_columns)

# Separate features (X) and target (y)
X = df.drop(columns=['institute'])
y = df['institute']

# Identify categorical features
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

# Column transformer for encoding
ct = ColumnTransformer(
    transformers=[
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ],
    remainder='passthrough'
)

# Encode features
X_encoded = ct.fit_transform(X)

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)

# Train RandomForestClassifier
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Model Accuracy: {accuracy * 100:.2f}%")

# Save the trained model
with open('college_predictor_model.pkl', 'wb') as f:
    pickle.dump(model, f)

# Save the column transformer
with open('column_transformer.pkl', 'wb') as f:
    pickle.dump(ct, f)