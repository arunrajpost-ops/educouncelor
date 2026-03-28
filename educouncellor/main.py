from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from fastapi.middleware.cors import CORSMiddleware
import pickle
import numpy as np

# Load ML model and column transformer
with open('college_predictor_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('column_transformer.pkl', 'rb') as f:
    ct = pickle.load(f)

# Create FastAPI app
app = FastAPI()

# Allow frontend to call backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# User input schema
class UserInput(BaseModel):
    rank: int
    category: str
    gender: str
    preferences: List[str]

# Prediction output schema
class Prediction(BaseModel):
    institute: str
    branch: str
    closing_rank: int
    chance: str  # High, Moderate, Low

# --- Dummy database just for matching academic_program_name ---
import pandas as pd
cutoff_df = pd.read_csv('/content/short data.csv')
cutoff_df.columns = cutoff_df.columns.str.strip().str.lower().str.replace(' ', '_')

@app.post("/predict", response_model=List[Prediction])
async def predict(user_input: UserInput):
    # Prepare input for model
    predictions = []

    for branch_pref in user_input.preferences:
        matching_rows = cutoff_df[cutoff_df['academic_program_name'].str.contains(branch_pref, case=False, na=False)]
        
        for _, row in matching_rows.iterrows():
            input_data = pd.DataFrame([{
                'gender': user_input.gender,
                'quota': 'AI',  # Assume AI Quota
                'seat_type': user_input.category,
                'opening_rank': user_input.rank,
                'closing_rank': user_input.rank,
                'academic_program_name': row['academic_program_name']
            }])

            # Transform input
            input_encoded = ct.transform(input_data)
            pred_institute = model.predict(input_encoded)[0]

            # Assign chance based on how close user's rank is to closing rank
            if user_input.rank <= row['closing_rank']:
                chance = "High"
            elif user_input.rank <= row['closing_rank'] + 1000:
                chance = "Moderate"
            else:
                chance = "Low"

            predictions.append(Prediction(
                institute=pred_institute,
                branch=row['academic_program_name'],
                closing_rank=row['closing_rank'],
                chance=chance
            ))
    
    return predictions

# Endpoint for FAQs
@app.get("/faq")
async def get_faq():
    faq_data = {
        "What is JoSAA?": "JoSAA stands for Joint Seat Allocation Authority, managing counseling for IITs, NITs, IIITs.",
        "How many choices can I fill?": "You can fill as many choices as you want, but be strategic based on your rank.",
        "What is CSAB Special Round?": "CSAB conducts special rounds for seats left vacant after JoSAA rounds."
    }
    return {"faqs": faq_data}

    # ---- Prediction Code ----
import pickle

with open("college_predictor_model.pkl", "rb") as f:
    model = pickle.load(f)

sample_input = [[95, 90, 85]]

prediction = model.predict(sample_input)

print("Prediction:", prediction)
