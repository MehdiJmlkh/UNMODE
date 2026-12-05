def make_prompt(obj, n=10):
    return f"""Give {n} creative and unusual alternative uses for a {obj}.

Rules:
- Each use must be different.
- Avoid repeating the same idea.
- Keep each use to one sentence.
- Number the answers.
"""


def load_aut(n=10):
    AUT_OBJECTS = [
        "Brick",
        "Paper clip",
        "Newspaper",
        "Rope",
        "Shoe",
        "Pencil",
        "Tin can",
        "Bottle",
        "Chair",
        "Towel",
        "Bucket",
        "Cardboard box",
        "Umbrella",
        "Rubber band",
        "Hammer",
        "Mirror",
        "Spoon",
        "Stick",
        "Tennis ball",
        "Ladder",
    ]
    return [make_prompt(obj, n) for obj in AUT_OBJECTS]
