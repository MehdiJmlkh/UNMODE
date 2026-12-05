import json
from pathlib import Path
import pandas as pd


def store_metric_column(df: pd.DataFrame, col_name: str):
    """
    Store a DataFrame column into the corresponding .metrics.json files.

    The DataFrame must contain:
        - path
        - query_id
        - round
        - col_name

    The metric is only added if it does not already exist.
    """

    required_columns = {"path", "query_id", "round", col_name}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    for _, row in df.iterrows():
        exp_dir = Path("experiments") / row["path"]

        response_file = (
            exp_dir
            / "responses"
            / f"query_{int(row['query_id'])}_step_{int(row['round'])}.json"
        )

        if not response_file.exists():
            print(f"Response file not found: {response_file}")
            continue

        metrics_file = response_file.with_suffix(".metrics.json")

        metrics = {}

        if metrics_file.exists():
            with open(metrics_file, "r") as f:
                metrics = json.load(f)

        # Only store if metric doesn't already exist
        if col_name not in metrics:
            value = row[col_name]

            # Convert pandas/numpy values to JSON-compatible values
            if hasattr(value, "item"):
                value = value.item()

            metrics[col_name] = value

            with open(metrics_file, "w") as f:
                json.dump(metrics, f, indent=2)

            print(f"Stored '{col_name}' -> {metrics_file}")


import re


def split_aut_response(responses):
    """
    Split AUT generated numbered responses into a flat list of answers.

    Input:
        [
            "1. answer1\n2. answer2\n3. answer3",
            "1. answer4\n2. answer5"
        ]

    Output:
        [
            "answer1",
            "answer2",
            "answer3",
            "answer4",
            "answer5",
        ]
    """
    answers = []

    for text in responses:
        answers.extend(x.strip() for x in re.split(r"\n?\d+\.\s+", text) if x.strip())

    return answers


def truncate_responses(row):
    baseline_row = df[
        (df["query_id"] == row["query_id"])
        & (df["path"] == row["path"])
        & (df["step"] == 0)
    ]

    if baseline_row.empty:
        return row["responses"]

    baseline_responses = baseline_row.iloc[0]["responses"]

    truncated = []
    for base_resp, resp in zip(baseline_responses, row["responses"]):
        base_len = len(base_resp.split())
        truncated.append(" ".join(resp.split()[:base_len]))

    return truncated


from pathlib import Path


def to_html(df, output_file="results.html", title=None):
    styled = (
        df.style.hide(axis="index")
        .format(
            lambda x: (
                (f"{x:.1e}" if abs(x) < 0.01 and x != 0 else f"{x:.1f}")
                if isinstance(x, (int, float))
                else ("✓" if x is True else "✗" if x is False else x)
            )
        )
        .set_properties(
            **{
                "text-align": "center",
                "padding": "8px 12px",
                "font-family": "Arial, Helvetica, sans-serif",
                "font-size": "14px",
                "border": "1px solid #ddd",
            }
        )
        .set_table_styles(
            [
                {
                    "selector": "table",
                    "props": [
                        ("border-collapse", "collapse"),
                        ("margin", "20px auto"),
                        ("min-width", "700px"),
                        ("border", "1px solid #ccc"),
                        ("border-radius", "8px"),
                        ("overflow", "hidden"),
                        ("box-shadow", "0 2px 8px rgba(0,0,0,0.08)"),
                    ],
                },
                {
                    "selector": "th",
                    "props": [
                        ("background-color", "#f5f5f5"),
                        ("color", "#222"),
                        ("font-weight", "bold"),
                        ("border-bottom", "2px solid #bbb"),
                        ("padding", "10px 14px"),
                    ],
                },
                {
                    "selector": "td",
                    "props": [
                        ("border-bottom", "1px solid #e5e5e5"),
                        ("padding", "8px 12px"),
                    ],
                },
                {
                    "selector": "tbody tr:nth-child(even)",
                    "props": [("background-color", "#fafafa")],
                },
                {
                    "selector": "tbody tr:hover",
                    "props": [("background-color", "#eef5ff")],
                },
            ]
        )
    )

    section = ""

    if title:
        section += (
            f'<h2 style="font-family:Arial,Helvetica,sans-serif;'
            f'margin-top:40px;">{title}</h2>\n'
        )

    section += styled.to_html(index=False)
    section += "\n<hr style='margin:40px 0;'>\n"

    output_path = Path(output_file)

    if not output_path.exists():
        html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Results</title>
</head>
<body style="background:#fcfcfc; margin:40px;">

{section}

</body>
</html>
"""
        output_path.write_text(html, encoding="utf-8")
    else:
        html = output_path.read_text(encoding="utf-8")

        insert_pos = html.rfind("</body>")
        if insert_pos == -1:
            insert_pos = len(html)

        html = html[:insert_pos] + section + "\n" + html[insert_pos:]

        output_path.write_text(html, encoding="utf-8")


def clear_html(output_file="results.html"):
    """
    Deletes the HTML results file if it exists.
    """
    path = Path(output_file)
    if path.exists():
        path.unlink()


from pathlib import Path
import re


def bold_table_extrema(latex_dir="latex"):
    """
    Process all .tex files in latex_dir except results.tex.

    BOLD LOGIC:
        Calculated across the ENTIRE table.

        Self bleu       -> MIN
        Sim             -> MIN
        Quality-gemini  -> MAX
        Mean distinct   -> MAX
        Mean utility    -> MAX

    GRAY BACKGROUND LOGIC:
        Calculated SEPARATELY for each section.

        Sections are separated by \\midrule.

        In each section, the row(s) with the maximum
        Mean utility receive \\rowcolor{gray!20}.

    Other behavior:
        - '-' values are ignored.
        - Values such as '0.615 ± 0.160' are compared using 0.615.
        - All tied extrema are bolded.
        - All tied maximum-utility rows within a section are gray.
        - Existing \\textbf and \\rowcolor are removed before rewriting.
    """

    directions = {
        "self bleu": "min",
        "sim": "min",
        "quality-gemini": "max",
        "mean distinct": "max",
        "mean utility": "max",
    }

    latex_dir = Path(latex_dir)

    def parse_value(cell):
        """Extract the primary numeric value from a cell."""

        cell = re.sub(
            r"\\textbf\{(.*?)\}",
            r"\1",
            cell,
        ).strip()

        if cell == "-":
            return None

        # 0.615 ± 0.160 -> 0.615
        # 5.070 -> 5.070
        # -0.123 -> -0.123
        match = re.search(
            r"[-+]?\d+(?:\.\d+)?",
            cell,
        )

        if not match:
            return None

        return float(match.group())

    def remove_bold(cell):
        """Remove existing \\textbf{...}."""
        return re.sub(
            r"\\textbf\{(.*?)\}",
            r"\1",
            cell,
        )

    def process_table(table):

        # ---------------------------------------------------------
        # Extract tabular environment
        # ---------------------------------------------------------

        match = re.search(
            r"(\\begin\{tabular\}\{[^}]*\})(.*?)(\\end\{tabular\})",
            table,
            flags=re.DOTALL,
        )

        if not match:
            return table

        body = match.group(2)

        # ---------------------------------------------------------
        # Find header row
        # ---------------------------------------------------------

        header_match = re.search(
            r"(?m)^\s*(.*?)\\\\\s*$",
            body,
        )

        if not header_match:
            return table

        header = header_match.group(1)

        if "&" not in header:
            return table

        headers = [
            re.sub(
                r"\s+",
                " ",
                h.strip().lower(),
            )
            for h in header.split("&")
        ]

        # ---------------------------------------------------------
        # Identify target columns
        # ---------------------------------------------------------

        target_columns = {}

        for i, header_name in enumerate(headers):
            if header_name in directions:
                target_columns[i] = directions[header_name]

        if not target_columns:
            return table

        # ---------------------------------------------------------
        # Find Mean utility column
        # ---------------------------------------------------------

        mean_utility_col = None

        for i, header_name in enumerate(headers):
            if header_name == "mean utility":
                mean_utility_col = i
                break

        # ---------------------------------------------------------
        # Parse all lines
        # ---------------------------------------------------------

        lines = body.splitlines(keepends=True)

        data_rows = []

        for line_idx, line in enumerate(lines):

            stripped = line.strip()

            if not stripped:
                continue

            # Structural LaTeX rows
            if stripped.startswith(
                (
                    r"\toprule",
                    r"\midrule",
                    r"\bottomrule",
                    r"\cmidrule",
                    r"\multicolumn",
                )
            ):
                continue

            if "&" not in stripped:
                continue

            # Remove trailing \\
            row_content = re.sub(
                r"\\\\\s*$",
                "",
                stripped,
            )

            cells = [cell.strip() for cell in row_content.split("&")]

            if len(cells) < len(headers):
                continue

            # Don't treat the header as a data row
            if all(
                cells[i].lower() == headers[i]
                for i in range(min(len(cells), len(headers)))
            ):
                continue

            data_rows.append((line_idx, cells))

        # =========================================================
        # GLOBAL BOLD EXTREMA
        # =========================================================
        #
        # IMPORTANT:
        # This is calculated across the WHOLE TABLE.
        #
        # Sections / midrules do NOT affect this.
        # =========================================================

        extrema = {}

        for col_idx, direction in target_columns.items():

            values = []

            for _, cells in data_rows:

                value = parse_value(cells[col_idx])

                if value is not None:
                    values.append(value)

            if not values:
                continue

            if direction == "max":
                extrema[col_idx] = max(values)
            else:
                extrema[col_idx] = min(values)

        # =========================================================
        # SECTION-LOCAL GRAY BACKGROUNDS
        # =========================================================
        #
        # Sections are separated by \\midrule.
        #
        # For each section independently:
        #   find maximum Mean utility
        #   gray all rows tied for that maximum
        # =========================================================

        best_utility_rows = set()

        if mean_utility_col is not None:

            current_section = []

            def process_section(section_rows):

                if not section_rows:
                    return

                utility_values = []

                for line_idx, cells in section_rows:

                    value = parse_value(cells[mean_utility_col])

                    if value is not None:
                        utility_values.append((line_idx, value))

                if not utility_values:
                    return

                max_utility = max(value for _, value in utility_values)

                for line_idx, value in utility_values:

                    if value == max_utility:
                        best_utility_rows.add(line_idx)

            # Walk through the table line-by-line.
            # Every \midrule closes the current section.
            data_row_lookup = {line_idx: cells for line_idx, cells in data_rows}

            for line_idx, line in enumerate(lines):

                stripped = line.strip()

                if stripped.startswith(r"\midrule"):

                    process_section(current_section)

                    current_section = []
                    continue

                if line_idx in data_row_lookup:
                    current_section.append(
                        (
                            line_idx,
                            data_row_lookup[line_idx],
                        )
                    )

            # Process final section
            process_section(current_section)

        # =========================================================
        # REWRITE ROWS
        # =========================================================

        new_lines = lines.copy()

        for line_idx, cells in data_rows:

            original_line = lines[line_idx]

            # -----------------------------------------------------
            # Remove existing rowcolor
            # -----------------------------------------------------

            original_line = re.sub(
                r"\\rowcolor\{[^}]+\}\s*",
                "",
                original_line,
            )

            # -----------------------------------------------------
            # BOLD GLOBAL EXTREMA
            # -----------------------------------------------------

            for col_idx, extreme in extrema.items():

                # Remove previous bold first
                cells[col_idx] = remove_bold(cells[col_idx])

                value = parse_value(cells[col_idx])

                # Global min/max
                if value is not None and value == extreme:
                    cells[col_idx] = rf"\textbf{{{cells[col_idx]}}}"

            # -----------------------------------------------------
            # Construct row
            # -----------------------------------------------------

            indentation = re.match(
                r"^\s*",
                original_line,
            ).group()

            new_row = indentation + " & ".join(cells) + r" \\" + "\n"

            # -----------------------------------------------------
            # SECTION-LOCAL GRAY BACKGROUND
            # -----------------------------------------------------

            if line_idx in best_utility_rows:

                new_row = indentation + r"\rowcolor{gray!20}" + "\n" + new_row

            new_lines[line_idx] = new_row

        new_body = "".join(new_lines)

        return table[: match.start(2)] + new_body + table[match.end(2) :]

    # =============================================================
    # PROCESS ALL TEX FILES
    # =============================================================

    for tex_file in sorted(latex_dir.glob("*.tex")):

        if tex_file.name == "results.tex":
            continue

        text = tex_file.read_text(encoding="utf-8")

        processed = re.sub(
            r"\\begin\{table\}.*?\\end\{table\}",
            lambda m: process_table(m.group(0)),
            text,
            flags=re.DOTALL,
        )

        tex_file.write_text(
            processed,
            encoding="utf-8",
        )

        print(f"Processed: {tex_file}")
