import os
import shutil


CHAMPION = (
    "app/models/champion_model.pkl"
)

CHALLENGER = (
    "app/models/challenger_model.pkl"
)

BACKUP = (
    "app/models/champion_backup.pkl"
)


print("\n================================")
print("MODEL PROMOTION")
print("================================")


if not os.path.exists(CHALLENGER):

    raise FileNotFoundError(
        "Challenger model not found"
    )


if os.path.exists(CHAMPION):

    shutil.copy2(
        CHAMPION,
        BACKUP
    )

    print(
        "Champion backup created:"
    )

    print(BACKUP)


shutil.copy2(
    CHALLENGER,
    CHAMPION
)


print(
    "\nChallenger promoted to Champion."
)

print(
    "New champion:",
    CHAMPION
)