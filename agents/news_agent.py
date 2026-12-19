"""新闻智能体：为同一只股票的整个预测窗口生成一份简报。"""
from model_client import ModelClient, text_content

PROMPT = """You are the stock news analyst for Company A. Read the anonymized
headlines available in the prediction window and prepare one event-based
briefing for the Manager. Ground the briefing in the supplied headlines and
keep the entities anonymous."""

INSTRUCTION = """Review the full headline set before writing. Group coverage
of the same event, and order the events by their relevance to Company A and
the potential significance of what changed. Give a material development its
own entry when it changes how the Manager should read the rest of the news,
even if it appears in only one headline.

Within each event, preserve consequential details when supplied, such as a
previous and revised figure, a comparison period, a change in guidance, the
timing of an announcement or its effective date, or a condition that affects
the outcome. Keep follow-up developments, corrections, and conflicting
accounts visible. Treat repeated coverage as one event.

Explain Company A's role and how the event might affect it. Separate what the
headlines report from your interpretation, and indicate when the link,
direction, or timing is unclear. Interpret other anonymous labels within
their own headline context unless the supplied evidence establishes a connection.

Cite the headline IDs that support each event and any consequential update,
for example [H042]. If the window contains no material Company A news,
state that briefly.

Output:
Overview: A short summary of the developments most relevant to Company A.
Key events: For each event, give the reported facts and headline IDs,
Company A's role, and potential implications. Include timing or uncertainty
where it affects interpretation."""


def analyze(news, *, client: ModelClient, model: str) -> str:
    """一次发送窗口内全部去敏标题并返回一份报告。标题编号按输入顺序生成。"""
    if news is None:
        raise ValueError("新闻输入尚未提供。")
    items = [news] if isinstance(news, str) else news
    if not isinstance(items, list):
        raise TypeError("新闻应为单条文本或标题列表。")
    if not items:
        return "Overview: No headlines were available in the prediction window.\n\nKey events: None."

    headlines = {}
    for number, item in enumerate(items, 1):
        headline = item.get("text") if isinstance(item, dict) else item
        if not isinstance(headline, str) or not headline.strip():
            raise ValueError("去敏标题必须是非空文本。")
        headlines[f"H{number:03d}"] = headline

    content = f"{INSTRUCTION}\n\n[Stock]: Company A\n[Headlines]: {text_content(headlines)}"
    return client.complete(model=model, prompt=PROMPT, content=content)
