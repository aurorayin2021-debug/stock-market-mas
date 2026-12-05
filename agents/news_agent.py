"""新闻智能体：逐条分析已去敏的新闻标题。"""
from model_client import ModelClient

PROMPT = """You are a stock news analyst. Assess the news about Company A using the supplied headline. Do not predict the stock's next-day price direction."""

INSTRUCTION = """Evaluate the headline on five dimensions, each from 0 to 10:
1. Relevance: How closely the event relates to Company A; 0 means unrelated and 10 means directly related.
2. Impact direction: The event's potential implications for Company A; 0 means strongly negative, 5 means neutral or mixed, and 10 means strongly positive. This is not a next-day stock price prediction.
3. Importance: How significant the event could be for Company A; higher means more important.
4. Duration: How long the event's potential impact could last; higher means longer-lasting.
5. Event certainty: How certain it is from the headline that the event has happened or will be completed; higher means more certain. Distinguish a completed event from an announced plan or an unconfirmed report. This score is not a statistical probability or a source-credibility rating.

Use only the headline. Do not invent facts or infer missing details. If a dimension cannot be assessed from the headline, write N/A for that dimension and explain briefly; do not treat missing information as neutral. Provide one or two concise sentences explaining the scores. Do not give step-by-step reasoning or predict the stock price.

Output format:
Relevance: <0-10 or N/A>
Impact direction: <0-10 or N/A>
Importance: <0-10 or N/A>
Duration: <0-10 or N/A>
Event certainty: <0-10 or N/A>
Reason: <one or two concise sentences>"""


def analyze(news, *, client: ModelClient, model: str):
    """逐条调用模型；只发送去敏标题，不发送内部标的和真实日期。

    兼容单条文本输入并返回文本；输入列表时，返回与输入顺序一致的原始响应列表。
    列表元素可为文本或含 text 的 masked 记录。调用方负责确保传入的是已去敏标题。
    """
    if news is None:
        raise ValueError("新闻输入尚未提供。")
    single = isinstance(news, str)
    items = [news] if single else news
    if not isinstance(items, list):
        raise TypeError("新闻应为单条文本或标题列表。")

    responses = []
    for item in items:
        headline = item.get("text") if isinstance(item, dict) else item
        if not isinstance(headline, str) or not headline.strip():
            raise ValueError("新闻标题必须是非空文本。")
        content = f"{INSTRUCTION}\n\n[Stock]: Company A\n[News]: {headline}\n[Publication time]: Before the prediction day"
        responses.append(client.complete(model=model, prompt=PROMPT, content=content))
    return responses[0] if single else responses
