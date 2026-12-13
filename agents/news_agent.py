"""新闻智能体：逐条分析已去敏的新闻标题。"""
from model_client import ModelClient

PROMPT = """You are a stock news analyst.

Your task is to analyze a news headline related to Company A and
prepare a concise report for the manager. Base your analysis on the
information available in the headline."""

INSTRUCTION = """Analyze the headline from the following aspects:

1. Event: Describe the event and its status, such as whether it has
   occurred, is planned, or remains uncertain.

2. Relevance: Explain how the event relates to Company A.

3. Potential implications: Describe the possible implications for
   Company A and explain the basis for your assessment.

4. Timing and uncertainty: Describe any information about when the
   event may occur or how long its effects may last, as well as
   important uncertainties.

If the headline does not provide enough information for an aspect,
state that it is unclear.

Output format:
Event:
Relevance:
Potential implications:
Timing and uncertainty:"""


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
