import requests

URL = "http://127.0.0.1:8001/predict"

data = {
    "Age": 30,
    "Gender": "Male",
    "Tenure": 10,
    "Usage_Frequency": 20,
    "Support_Calls": 2,
    "Payment_Delay": 5,
    "Subscription_Type": "Basic",
    "Contract_Length": "Monthly",
    "Total_Spend": 1000,
    "Last_Interaction": 10
}

champion = 0
challenger = 0

for i in range(100):

    response = requests.post(
        URL,
        json=data
    )

    result = response.json()

    model = result["model_used"]

    if model == "champion":
        champion += 1
    else:
        challenger += 1

    print(
        f"Request {i + 1:03} | "
        f"Model: {model} | "
        f"Prediction: {result['prediction']}"
    )


print("\n==============================")
print("TRAFFIC TEST RESULTS")
print("==============================")

print("Total:", champion + challenger)
print("Champion:", champion)
print("Challenger:", challenger)

print(
    "Champion traffic:",
    round(champion / 100 * 100, 2),
    "%"
)

print(
    "Challenger traffic:",
    round(challenger / 100 * 100, 2),
    "%"
)