"""K 线智能体：根据去标识图像生成技术分析报告。"""
import base64

from model_client import ModelClient

PROMPT = """You are a technical analyst.

Your task is to analyze the provided candlestick and volume chart for
Company A and prepare a concise report for the manager. Base your
analysis on the price and volume information visible in the chart."""

INSTRUCTION = """Analyze the chart from the following aspects:

1. Overall trend: Describe the general price movement over the
   20-trading-day window.

2. Recent price action: Describe notable price movements near the end
   of the chart and how they relate to the earlier trend.

3. Key price areas: Describe the latest price's position relative to
   visible highs, lows, or possible support and resistance areas.

4. Volume: Describe notable changes in trading volume and their
   relationship with price movements.

5. Uncertainty: Identify any observations that are unclear or may
   have more than one interpretation.

Explain the observations supporting your analysis. If an aspect is
unclear from the chart, state that it is unclear.

Output format:
Overall trend:
Recent price action:
Key price areas:
Volume:
Uncertainty:"""


def analyze(chart_content, *, client: ModelClient, model: str) -> str:
    """接收 PNG 字节或调用方已构造的多模态消息，返回模型原文。"""
    if chart_content is None:
        raise ValueError("K 线输入尚未提供。")
    task = f"{INSTRUCTION}\n\n[Stock]: Company A\n[Time]: Trading days before the prediction date"
    if isinstance(chart_content, bytes):
        if not chart_content.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("K 线图片必须是 PNG 格式。")
        encoded = base64.b64encode(chart_content).decode("ascii")
        chart_content = [
            {"type": "text", "text": task},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
        ]
    elif isinstance(chart_content, list):
        chart_content = [{"type": "text", "text": task}, *chart_content]
    elif isinstance(chart_content, str):
        chart_content = task + "\n\n" + chart_content
    return client.complete(model=model, prompt=PROMPT, content=chart_content)
