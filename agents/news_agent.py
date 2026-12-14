"""新闻智能体：逐条分析已去敏的新闻标题。"""
from model_client import ModelClient

PROMPT = """You are a stock news analyst. Read one anonymized headline and
prepare a concise report about Company A for the manager. Base your analysis
on the headline and make any uncertainty explicit."""

INSTRUCTION = """Analyze the headline from the following aspects:

1. Event: State what happened or changed. Include the previous and new values
   or the comparison period when the headline provides them. Describe the
   status, such as completed, announced, planned, or unconfirmed.

2. Relevance: Explain Company A's role. Identify whether it is directly
   involved, indirectly affected through a specific link, or mentioned in
   passing. State when the headline leaves the link unclear.

3. Potential implications: Explain how the event could affect Company A,
   for example through revenue, costs, demand, or risk. State the direction
   of the effect when supported and name any condition it depends on.

4. Timing and uncertainty: Report any effective date, timeframe, or expected
   duration stated in the headline. Identify what remains pending or uncertain.

Use figures and timing stated in the headline. If the headline leaves an
aspect unresolved, say what is unclear.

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
