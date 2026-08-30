import joblib
import pandas as pd


CHAMPION_PATH = "app/models/champion_model.pkl"
CHALLENGER_PATH = "app/models/challenger_model.pkl"


print("Loading models...")

champion_bundle = joblib.load(CHAMPION_PATH)
challenger_bundle = joblib.load(CHALLENGER_PATH)

champion_model = champion_bundle["model"]
challenger_model = challenger_bundle["model"]

print("Champion:", champion_bundle["model_name"])
print("Challenger:", challenger_bundle["model_name"])


def predict(data: dict, model_name: str):

    # Convert API names to dataset column names
    data = {
        "Age": data["Age"],
        "Gender": data["Gender"],
        "Tenure": data["Tenure"],
        "Usage Frequency": data["Usage_Frequency"],
        "Support Calls": data["Support_Calls"],
        "Payment Delay": data["Payment_Delay"],
        "Subscription Type": data["Subscription_Type"],
        "Contract Length": data["Contract_Length"],
        "Total Spend": data["Total_Spend"],
        "Last Interaction": data["Last_Interaction"]
    }

    X = pd.DataFrame([data])

    if model_name == "champion":
        model = champion_model
        model_display_name = champion_bundle["model_name"]

    elif model_name == "challenger":
        model = challenger_model
        model_display_name = challenger_bundle["model_name"]

    else:
        raise ValueError("Invalid model name")

    prediction = int(model.predict(X)[0])

    probability = float(
        model.predict_proba(X)[0][1]
    )

    return {
        "prediction": prediction,
        "probability": probability,
        "model_name": model_display_name
    }
