"""Review a completed prediction for one anonymous stock."""
from model_client import text_content

PROMPT = """You are a stock prediction reflection analyst. Review one completed historical prediction using only the supplied prior analyst reports, manager prediction and actual outcome. Your task is to describe the decision and its limitations, not to forecast."""
INSTRUCTION = """Briefly explain what evidence the manager used, whether the prediction matched the observed direction, and one or two cautious observations about the previous judgment. If the actual outcome is FLAT, state that it has no evaluable UP/DOWN direction and do not label the prediction correct or incorrect. Do not infer the cause of a price movement from the outcome, invent missing evidence, guess company identities or dates, or make a new prediction. A correct or incorrect outcome does not prove an analyst was right or wrong. Output a concise reflection."""

def analyze(previous, *, client, model):
    return client.complete(model=model, prompt=PROMPT,
                           content=INSTRUCTION + "\n\n[Completed prior prediction]: " + text_content(previous))
