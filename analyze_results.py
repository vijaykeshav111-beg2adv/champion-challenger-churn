import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


FILE = "experiment_results.csv"


print("\nLoading experiment results...")

df = pd.read_csv(FILE)

print(
    "Total evaluated predictions:",
    len(df)
)


def evaluate_model(data, title):

    y_true = data["actual"]
    y_pred = data["prediction"]

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        y_pred
    )

    print("\n================================")
    print(title.upper())
    print("================================")

    print(
        "Model:",
        data["model_name"].iloc[0]
    )

    print(
        "Requests:",
        len(data)
    )

    print(
        "Correct:",
        int(data["correct"].sum())
    )

    print(
        "Incorrect:",
        len(data) -
        int(data["correct"].sum())
    )

    print(
        "Accuracy:",
        round(accuracy, 4)
    )

    print(
        "Precision:",
        round(precision, 4)
    )

    print(
        "Recall:",
        round(recall, 4)
    )

    print(
        "F1 Score:",
        round(f1, 4)
    )

    print(
        "\nConfusion Matrix:"
    )

    print(matrix)


    return {

        "model":
            title,

        "model_name":
            data["model_name"].iloc[0],

        "requests":
            len(data),

        "correct":
            int(data["correct"].sum()),

        "incorrect":
            len(data) -
            int(data["correct"].sum()),

        "accuracy":
            accuracy,

        "precision":
            precision,

        "recall":
            recall,

        "f1":
            f1
    }


champion_df = df[
    df["model_used"] ==
    "champion"
].copy()


challenger_df = df[
    df["model_used"] ==
    "challenger"
].copy()


champion_results = evaluate_model(
    champion_df,
    "Champion"
)


challenger_results = evaluate_model(
    challenger_df,
    "Challenger"
)


comparison = pd.DataFrame([
    champion_results,
    challenger_results
])


print("\n================================")
print("CHAMPION VS CHALLENGER")
print("================================")

print(
    comparison.to_string(
        index=False
    )
)


champion_accuracy = (
    champion_results["accuracy"]
)

challenger_accuracy = (
    challenger_results["accuracy"]
)

difference = (
    challenger_accuracy -
    champion_accuracy
)


print("\n================================")
print("MODEL COMPARISON")
print("================================")

print(
    "Champion accuracy:",
    round(
        champion_accuracy,
        4
    )
)

print(
    "Challenger accuracy:",
    round(
        challenger_accuracy,
        4
    )
)

print(
    "Difference:",
    round(
        difference,
        4
    )
)


if challenger_accuracy > champion_accuracy:

    print(
        "\nRESULT: CHALLENGER WINS"
    )

elif challenger_accuracy < champion_accuracy:

    print(
        "\nRESULT: CHAMPION WINS"
    )

else:

    print(
        "\nRESULT: TIE"
    )


comparison.to_csv(
    "model_comparison.csv",
    index=False
)

print(
    "\nResults saved:"
)

print(
    "model_comparison.csv"
)