from datasets import load_dataset
import ast
import textwrap


def load_mbpp(n: int = 100) -> list[str]:
    dataset = load_dataset(
        "google-research-datasets/mbpp",
        split="train",
    )

    prompts = []

    for example in dataset:
        description = example["text"]
        code = example["code"]

        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue

        # MBPP examples normally contain one function.
        functions = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]

        if len(functions) != 1:
            continue

        node = functions[0]

        # Get the function signature.
        source_lines = code.splitlines()
        function_lines = source_lines[node.lineno - 1 : node.body[0].lineno - 1]

        if not function_lines:
            continue

        signature = function_lines[0]

        # Make a HumanEval-style prompt.
        prompt = f"{signature}\n" f'    """{description}"""\n'

        prompts.append(prompt)

        if len(prompts) >= n:
            break

    return prompts
