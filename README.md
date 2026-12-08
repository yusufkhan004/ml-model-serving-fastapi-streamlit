# Insurance Premium Prediction API (FastAPI + ML + Streamlit)

An end-to-end machine learning inference project demonstrating how to train and export a model, serve predictions through a **FastAPI** `POST` endpoint with **Pydantic** validation and computed features, and consume the API via a **Streamlit** frontend.

---

## Architecture & Flow

1. **Model Training & Export:** Preprocesses raw user attributes, engineers derived features (BMI, age group, lifestyle risk, and city tier), trains a scikit-learn pipeline with a Random Forest classifier, and exports the serialized model artifact (`model.pkl`).
2. **Inference API (FastAPI):** Accepts raw client inputs on `POST /predict`, validates types/ranges and constrained options using Pydantic, computes derived features via `@computed_field`, builds a single-row DataFrame for inference, and returns a JSON response.
3. **Client UI (Streamlit):** Provides an interactive form to collect user inputs, sends a `POST` request to the FastAPI `/predict` endpoint, and displays the predicted premium category (`Low`, `Medium`, or `High`).

---

## Project Structure

```text
.
├── model_training.ipynb      # Data prep, feature engineering, training & exporting model.pkl
├── model.pkl                 # Exported trained model artifact
├── app.py                    # FastAPI application and /predict endpoint
├── frontend.py               # Streamlit UI consuming the FastAPI endpoint
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Clone the Repository

```bash
git clone [https://github.com/yusufkhan004/insurance-premium-fastapi-ml.git](https://github.com/yusufkhan004/insurance-premium-fastapi-ml.git)
cd insurance-premium-fastapi-ml
```

### 2. Create and Activate a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install fastapi uvicorn pydantic pandas scikit-learn streamlit requests
```

---

## Running the Application

### 1. Start the FastAPI Server

```bash
uvicorn app:app --reload
```

Interactive Swagger docs will be available at `http://127.0.0.1:8000/docs`.

### 2. Start the Streamlit Frontend (in a second terminal)

```bash
source .venv/bin/activate
streamlit run frontend.py
```

---

## Example API Request

`POST /predict` with JSON body:

```json
{
  "age": 35,
  "weight": 79.0,
  "height": 1.72,
  "income_lpa": 10.0,
  "smoker": false,
  "city": "Gurugram",
  "occupation": "government_job"
}
```