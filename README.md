# ML interview prep

## Setup
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Project 1: fraud detection (synthetic data)
Run from this folder:

    python -m src.fraud.make_data    # creates data/fraud_synthetic.csv
    python -m src.fraud.train        # trains, evaluates, saves model + plots

Outputs: reports/ (plots + fraud_results.json), models/fraud_model.joblib
