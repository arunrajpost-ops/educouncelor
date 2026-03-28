# EduCounselor - College Admission Predictor

EduCounselor is a machine learning-powered application designed to help students predict their chances of admission into engineering colleges (IITs, NITs, IIITs) based on their rank, category, gender, and academic preferences.

## Features
- **College Prediction**: Uses a trained Machine Learning model to evaluate admission chances (High, Moderate, Low) based on user rank and historical cutoff data.
- **Data-Driven**: Driven by historical JoSAA seat allocation data.
- **FAQ Section**: Built-in answers to frequently asked questions regarding JoSAA and CSAB counseling.

## Tech Stack
- **Backend API**: FastAPI, Python
- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-Learn (models saved via Pickle)

## Project Structure
- `main.py`: The main FastAPI application containing the backend API endpoints (`/predict`, `/faq`).
- `model.py`: Script used for defining and training the machine learning model.
- `college_predictor_model.pkl`: The serialized trained predictive model.
- `column_transformer.pkl`: The transformer used to encode numerical and categorical user inputs.
- `IIT seat allocation.csv`: Historical dataset containing cutoff ranks for various institutes.
- `index.html.txt`: A basic frontend file for user interaction.

## Installation and Setup

1. **Clone the repository** (or download the project files):
   ```bash
   git clone <your-repo-url>
   cd educouncellor
   ```

2. **Install the required dependencies**:
   Make sure you have Python installed, then run:
   ```bash
   pip install fastapi uvicorn pandas scikit-learn numpy pydantic
   ```

3. **Check Data File Paths**: 
   > **Note:** In `main.py`, the path to the cutoff dataset is currently hardcoded to `/content/short data.csv` (likely from Google Colab). You may need to update this path to point to your local dataset, such as `'IIT seat allocation.csv'`, so the backend can properly match academic programs.

4. **Run the FastAPI server**:
   Start the backend server using Uvicorn:
   ```bash
   uvicorn main:app --reload
   ```

5. **Access the API**:
   - The local API will be running at `http://127.0.0.1:8000`.
   - You can access the interactive Swagger UI documentation at `http://127.0.0.1:8000/docs` to test the prediction endpoints.
