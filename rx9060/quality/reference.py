"""Published Qwen4 results. Values are percentages, missing comparisons stay blank.

https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF
https://github.com/IST-DASLab/GSQ-RCO-eval
https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B
"""

from rich.table import Table


# Published values for context. Local samples and generation settings differ.
BASE = {"GPQA": 88.72, "AIME": 94.00, "LCB": 70.86}
SWIFT = {"GPQA": 87.17, "AIME": 95.33}
QUANTS = {
    "ISTA-XXS": {"GPQA": 87.54, "LCB": 71.24},
    "ISTA-S": {"GPQA": 86.20, "LCB": 72.19},
}


def comparison(model, suite, accuracy):
    bf16 = (SWIFT if model.startswith("Swift") else BASE).get(suite)
    quant = QUANTS.get(model, {}).get(suite)

    def gap(value):
        return round(accuracy - value, 2) if value is not None and accuracy is not None else None

    return bf16, gap(bf16), quant, gap(quant)


def dashboard(view, suite):
    table = Table(box=None, padding=(0, 1), collapse_padding=True, header_style="bold cyan")
    table.add_column(suite)
    for name in ("Scored", "Local %", "BF16 %", "Δ pp", "Quant %", "Δ pp"):
        table.add_column(name, justify="right")
    for model in view.models:
        n, ok, *_ = view.stats(model, suite)
        acc = 100 * ok / n if n else None
        values = comparison(model, suite, acc)
        table.add_row(
            model,
            str(n),
            f"{acc:.2f}" if n else "·",
            *["·" if v is None else format(v, "+.2f" if j % 2 else ".2f") for j, v in enumerate(values)],
        )
    return table
