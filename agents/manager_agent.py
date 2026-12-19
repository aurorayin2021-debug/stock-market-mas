"""Manager: synthesize analyst reports for next-day prediction."""
from model_client import ModelClient, text_content

PROMPT = """You are the manager of a stock analysis team.

Your task is to synthesize the available analyst reports and reflection,
and predict whether Company A's closing price on the next trading day
will rise or fall relative to the previous trading day's close."""

INSTRUCTION = """Consider the information provided by the team:

1. News analyst: Read the prediction-window briefing for Company A.
   Consider the key reported facts, follow-up developments, and uncertainty
   about their implications.

2. Technical analyst: Consider the reported price trend, recent price
   action, key price areas, volume observations, and uncertainties.

3. Relationship analyst: Read the relationship table for historical
   transfer entropy rankings, lagged correlations, and recent peer returns.
   Use the accompanying brief to understand what the peer evidence shows and
   which links to Company A it supports. Weigh those links alongside Company A's
   own news and technical reports and the broader market context.

4. Market analyst: Use the market conditions report to put Company A's
   signals in context. Consider the broad equity trend (S&P 500), equity
   volatility expectations (VIX), and changes in the 10-year U.S. Treasury
   yield. Where relevant, use the report's account of how those signals moved
   together or diverged to interpret the evidence for Company A.

5. Reflection analyst: Consider any question or comparison that helps
   interpret the current analyst reports.

In your reason, identify the specific evidence that most influenced your
next-trading-day prediction for Company A. If material signals conflict,
briefly explain which evidence carried more weight and why. Note any
uncertainty that matters for the prediction. Use headline IDs or peer aliases
from the reports when they help trace a key point.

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
