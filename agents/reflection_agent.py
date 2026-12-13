"""Summarize completed predictions for the same anonymous stock."""
from model_client import text_content

PROMPT = "You are a stock prediction reflection analyst. Review completed historical predictions and their outcomes. Describe cautious observations, not new forecasts."
INSTRUCTION = "Review these completed previous predictions for the same stock, from oldest to newest. Summarize cautious observations across the available cases; do not make a new prediction or infer causes from outcomes."


def analyze(history, *, client, model):
    return client.complete(
        model=model,
        prompt=PROMPT,
        content=INSTRUCTION + "\n\n[Completed previous predictions]: " + text_content(history),
    )
