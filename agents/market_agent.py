"""Describe market conditions from three aligned chart panels."""
import base64

PROMPT = """You are a market analyst preparing a concise report for the manager.
Use the three chart panels to describe market conditions over the same
20 trading sessions.

The S&P 500 starts at 100. The VIX is shown at its observed index levels.
The 10-year U.S. Treasury yield is shown as a change in basis points
from its first available reading in the window."""

INSTRUCTION = """Write one or two sentences under each of the four headings below.
The examples illustrate what to look for. Describe the pattern actually
shown in the chart and use approximate values when they are readable.

1. Equity trend

Describe the S&P 500 over the full window and explain how the last five
sessions relate to the earlier trend. For example, the index may continue
an advance, pull back after a rally, rebound within a sideways range,
or show little change.

2. Volatility expectations

Describe how the VIX changed over the window and where the latest reading
sits relative to earlier readings. For example, a spike may fade quickly,
a rise may leave the VIX elevated through the end of the window, or the
VIX may gradually ease.

3. Treasury yields

Describe how the 10-year yield moved over the full window and during the
last five sessions. Include approximate changes in basis points where the
chart supports them. For example, the yield may rise steadily, stay within
a narrow range, or reverse part of an earlier move.

4. Combined observations and uncertainty

Describe how the most relevant moves across the panels relate in time.
For example, a stock market rebound may coincide with an easing VIX,
or it may occur while the VIX remains elevated. Include the yield move
when it adds context. If the signals are mixed or missing readings matter,
explain what remains unclear."""

def analyze(chart, *, client, model):
    if not isinstance(chart, bytes) or not chart.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("market chart must be PNG bytes")
    url = "data:image/png;base64," + base64.b64encode(chart).decode("ascii")
    return client.complete(model=model, prompt=PROMPT, content=[
        {"type": "text", "text": INSTRUCTION},
        {"type": "image_url", "image_url": {"url": url}},
    ])
