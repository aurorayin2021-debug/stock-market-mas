"""Describe an anonymous market-index chart without forecasting stocks."""
import base64

PROMPT = "You are a market analyst. Describe the historical market-index behavior shown in the supplied chart as context for other analysts. Do not forecast an individual stock."
INSTRUCTION = """Describe (1) the overall trend, (2) notable recent changes, and (3) the observations supporting your assessment. Use only the chart. If unclear, say so. Do not speculate about causes, news, policies, real dates, identities, or future price movements. Keep the report concise.

Output:
Overall trend: <description>
Recent movement: <description>
Reason: <brief chart-based evidence>
Limitations: <brief uncertainty if applicable>"""

def analyze(chart, *, client, model):
    if not isinstance(chart, bytes) or not chart.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("market chart must be PNG bytes")
    url = "data:image/png;base64," + base64.b64encode(chart).decode("ascii")
    return client.complete(model=model, prompt=PROMPT, content=[
        {"type": "text", "text": INSTRUCTION},
        {"type": "image_url", "image_url": {"url": url}},
    ])
