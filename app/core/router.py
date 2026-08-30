import random

CHAMPION_TRAFFIC = 0.90


def choose_model():

    if random.random() < CHAMPION_TRAFFIC:
        return "champion"

    return "challenger"