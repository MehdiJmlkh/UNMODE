from datasets import load_dataset


def load_math():
    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")

    return math500["problem"]

def load_math100():
    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")

    return math500["problem"][:100]

def load_math400():
    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")

    return math500["problem"][100:]

def load_math400_answers():
    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")

    return math500["answer"][100:]

def load_math50():
    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")

    return math500["problem"][:50]

def load_math50_100():
    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")

    return math500["problem"][50:100]

def load_math50_100_answers():
    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")

    return math500["answer"][50:100]

def load_math_answers():
    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")

    return math500["answer"]
