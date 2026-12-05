from datasets import load_dataset

def load_aime():
    dataset = load_dataset("AI-MO/aimo-validation-aime")

    return list(dataset["train"]["problem"])

def load_aime_answers():
    dataset = load_dataset("AI-MO/aimo-validation-aime")

    return list(dataset["train"]["answer"])