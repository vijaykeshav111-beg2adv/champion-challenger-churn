import requests
import pandas as pd
import math


URL = "http://127.0.0.1:8001"

DATASET = (
    "data/"
    "customer_churn_dataset-training-master.csv"
)

TARGET = "Churn"

SAMPLE_SIZE = 1000


def clean_value(value):

    if pd.isna(value):

        return None

    if hasattr(value, "item"):

        value = value.item()

    if isinstance(value, float):

        if math.isnan(value) or math.isinf(value):

            return None

    return value


print("\nLoading dataset...")

df = pd.read_csv(DATASET)

df = df.drop_duplicates()

df = df.drop(
    columns=["CustomerID"],
    errors="ignore"
)

sample_size = min(
    SAMPLE_SIZE,
    len(df)
)

experiment_df = df.sample(
    n=sample_size,
    random_state=42
)


print(
    "Dataset rows:",
    len(df)
)

print(
    "Experiment rows:",
    len(experiment_df)
)


results = []

successful = 0
failed = 0

champion = 0
challenger = 0


print("\n================================")
print(
    "STARTING CHAMPION-CHALLENGER "
    "EXPERIMENT"
)
print("================================")


for index, row in experiment_df.iterrows():

    try:

        actual = int(
            row[TARGET]
        )

        data = {

            "Age":
                clean_value(
                    row["Age"]
                ),

            "Gender":
                clean_value(
                    row["Gender"]
                ),

            "Tenure":
                clean_value(
                    row["Tenure"]
                ),

            "Usage_Frequency":
                clean_value(
                    row["Usage Frequency"]
                ),

            "Support_Calls":
                clean_value(
                    row["Support Calls"]
                ),

            "Payment_Delay":
                clean_value(
                    row["Payment Delay"]
                ),

            "Subscription_Type":
                clean_value(
                    row["Subscription Type"]
                ),

            "Contract_Length":
                clean_value(
                    row["Contract Length"]
                ),

            "Total_Spend":
                clean_value(
                    row["Total Spend"]
                ),

            "Last_Interaction":
                clean_value(
                    row["Last Interaction"]
                )
        }


        for key in data:

            if data[key] is None:

                if key in [
                    "Gender",
                    "Subscription_Type",
                    "Contract_Length"
                ]:

                    data[key] = "Unknown"

                else:

                    data[key] = 0


        response = requests.post(
            f"{URL}/predict",
            json=data,
            timeout=30
        )

        response.raise_for_status()

        result = response.json()

        request_id = result[
            "request_id"
        ]

        prediction = int(
            result["prediction"]
        )

        model_used = result[
            "model_used"
        ]

        model_name = result[
            "model_name"
        ]


        feedback = requests.post(
            f"{URL}/feedback",
            json={
                "request_id":
                    request_id,

                "actual":
                    actual
            },
            timeout=30
        )

        feedback.raise_for_status()


        correct = (
            prediction == actual
        )


        if model_used == "champion":

            champion += 1

        else:

            challenger += 1


        successful += 1


        results.append({

            "row":
                index,

            "request_id":
                request_id,

            "model_used":
                model_used,

            "model_name":
                model_name,

            "prediction":
                prediction,

            "actual":
                actual,

            "correct":
                correct
        })


        print(
            f"Row {index} | "
            f"Model: {model_used:<10} | "
            f"Prediction: {prediction} | "
            f"Actual: {actual} | "
            f"Correct: {correct}"
        )


    except Exception as e:

        failed += 1

        print(
            f"Row {index} failed: {e}"
        )


results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    "experiment_results.csv",
    index=False
)


print("\n================================")
print("EXPERIMENT COMPLETE")
print("================================")

print(
    "Total test rows:",
    sample_size
)

print(
    "Successful:",
    successful
)

print(
    "Failed:",
    failed
)

print(
    "Champion:",
    champion
)

print(
    "Challenger:",
    challenger
)


if successful > 0:

    print(
        "\nChampion traffic:",
        round(
            champion /
            successful *
            100,
            2
        ),
        "%"
    )

    print(
        "Challenger traffic:",
        round(
            challenger /
            successful *
            100,
            2
        ),
        "%"
    )


print(
    "\nResults saved:"
)

print(
    "experiment_results.csv"
)