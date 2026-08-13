from pathlib import Path
import joblib

MODEL_PATH = Path("artifacts/escalation_model.joblib")

def predict(text: str) -> int:
    model = joblib.load(MODEL_PATH)
    prediction = model.predict([text])[0]
    return int(prediction)

def main():
    ticket = "Our production system is completely down"
    result = predict(ticket)
    print("Ticket:", ticket)
    print("Escalation:", result)

if __name__ == "__main__":
    main()