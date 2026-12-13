"""Describe an anonymous market-index chart without forecasting stocks."""
import base64

PROMPT = """You are a market analyst.

Your task is to analyze the provided market index chart and prepare
a concise report for the manager. Base your analysis on the information
visible in the chart."""

INSTRUCTION = """Analyze the chart from the following aspects:

1. Overall trend: Describe the general movement of the index over
   the 20-trading-day window.

2. Recent movement: Describe notable changes near the end of the chart
   and how they relate to the earlier trend.

3. Uncertainty: Identify observations that are unclear or may have
   more than one interpretation.

Explain the observations supporting your analysis.

Output format:
Overall trend:
Recent movement:
Uncertainty:"""

def analyze(chart, *, client, model):
    if not isinstance(chart, bytes) or not chart.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("market chart must be PNG bytes")
    url = "data:image/png;base64," + base64.b64encode(chart).decode("ascii")
    return client.complete(model=model, prompt=PROMPT, content=[
        {"type": "text", "text": INSTRUCTION},
        {"type": "image_url", "image_url": {"url": url}},
    ])
