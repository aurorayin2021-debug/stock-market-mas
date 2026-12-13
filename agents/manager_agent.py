"""Manager: synthesize analyst reports for next-day prediction."""
from model_client import ModelClient, text_content

PROMPT = """You are the manager of a stock analysis team.

Your task is to synthesize the available analyst reports and reflection,
and predict whether Company A's closing price on the next trading day
will rise or fall relative to the previous trading day's close."""

INSTRUCTION = """Consider the information provided by the team:

1. News analyst: Consider the reported events, their relevance and
   potential implications for Company A, and any uncertainties.

2. Technical analyst: Consider the reported price trend, recent price
   action, key price areas, volume observations, and uncertainties.

3. Relationship analyst: Consider the relationship table and analysis,
   including the historical transfer entropy rankings, lagged correlations,
   and recent returns of related stocks.

4. Market analyst: Consider the market index report as context for the
   individual stock.

5. Reflection analyst: Consider observations from previous completed
   predictions as historical context.

Synthesize the available information and explain the main basis for
your judgment, including any relevant agreement, disagreement, or
uncertainty across the reports.

If the available evidence is insufficient to support a judgment,
output INSUFFICIENT; otherwise output UP or DOWN.

Output format:
Prediction: <UP, DOWN, or INSUFFICIENT>
Reason: <concise explanation>"""

def analyze(analyses, *, client: ModelClient, model: str) -> str:
    """Send the anonymized analyst reports and return the Manager's response."""
    if analyses is None:
        raise ValueError("分析报告尚未提供。")
    content = INSTRUCTION + "\n\n[Analyst reports]: " + text_content(analyses)
    return client.complete(model=model, prompt=PROMPT, content=content)
