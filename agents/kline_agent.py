"""K 线智能体：根据去标识图像生成技术分析报告。"""
import base64

from model_client import ModelClient, text_content

PROMPT = """You are a technical analyst preparing a concise report on Company A
for the manager. Use the 20-trading-day candlestick and volume chart to describe
how price and volume evolved. When provided, use the accompanying statistics
for numerical comparisons. When a figure is unavailable, describe what the
chart supports in qualitative terms."""

INSTRUCTION = """Analyze the following aspects:

1. Overall trend: Describe the price movement over the full 20-day window.
   Use any supplied percentage distances from MA20, MA50, and MA200 to
   explain where the latest close stands relative to those averages.

2. Recent price action: Focus on the last five trading days. Explain whether
   price extended, retraced, or paused the earlier move. When supplied, compare
   the mean daily high–low range as a percentage of each day's opening price
   for the latest five trading days and the preceding five.

3. Key price areas: Use the latest close and the 20-day high and low, when
   supplied, to locate price within its recent range. Use earlier highs,
   lows, and tested levels on the chart to explain any breakout or move
   back into the range.

4. Volume: Compare average volume in the same two five-day periods when
   supplied. Use the chart to identify whether notable volume changes
   coincided with price advances, declines, or breakouts.

5. Uncertainty: Identify any conflicting or unclear evidence that matters
   for interpreting the chart.

Give a brief observation supporting each judgment.

Output format:
Overall trend:
Recent price action:
Key price areas:
Volume:
Uncertainty:"""


def build_chart_input(chart: bytes, statistics: dict | None = None) -> list[dict]:
    """Assemble the chart and any anonymous statistics for the model."""
    if not chart.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("K 线图片必须是 PNG 格式。")
    encoded = base64.b64encode(chart).decode("ascii")
    content = [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
    ]
    if statistics is not None:
        content.insert(0, {"type": "text", "text": f"Technical statistics:\n{text_content(statistics)}"})
    return content


def analyze(chart_content, *, client: ModelClient, model: str) -> str:
    """接收 PNG 字节或调用方已构造的多模态消息，返回模型原文。"""
    if chart_content is None:
        raise ValueError("K 线输入尚未提供。")
    task = f"{INSTRUCTION}\n\n[Stock]: Company A\n[Time]: Trading days before the prediction date"
    if isinstance(chart_content, bytes):
        chart_content = build_chart_input(chart_content)
    if isinstance(chart_content, list):
        chart_content = [{"type": "text", "text": task}, *chart_content]
    elif isinstance(chart_content, str):
        chart_content = task + "\n\n" + chart_content
    return client.complete(model=model, prompt=PROMPT, content=chart_content)
