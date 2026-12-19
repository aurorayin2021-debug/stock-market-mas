"""Review the evidence used in completed predictions for one anonymous stock."""
from model_client import text_content

PROMPT = """You are a reflection analyst reviewing completed predictions for
one stock. Look for observations about how the manager weighed the reports
that could help with a future decision."""

INSTRUCTION = """Use the recorded outcomes and the evidence available at the
time to review the manager's stated reasons. A comparison between cases
with similar evidence and different outcomes may help. Consider where
the reports support the reasoning and where their implications are less
clear. The outcome and the quality of the reasoning are both worth noting.

When a news item matters to the reasoning, consider who the event concerns
and what link to the focal company the report actually describes.
Refer to entities using the anonymized labels or descriptions provided.
Leave their real-world identities unresolved. If the evidence leaves
an entity's relationship to Company A unclear, say what is uncertain.
The same placeholder can refer to different entities across headlines.

These headings can guide a concise review:

Evidence review: Discuss the observations that seem most informative.
Case IDs can help the manager trace them back to the recorded evidence.

Check for the next decision: If a useful question or check emerges, offer
it for situations where it applies. When the signals point in different
directions, for example, it may help to explain how each piece of evidence
relates to the focal stock.

Limits: Note any uncertainty that matters for using the review. The
manager will use the new reports to make the next prediction."""


def analyze(history, *, client, model):
    cases = []
    counts = {"correct": 0, "incorrect": 0, "flat": 0, "not_evaluable": 0}
    for record in history:
        actual = (record.get("actual_direction") or "").upper()
        if actual not in ("UP", "DOWN", "FLAT"):
            continue
        prediction = (record.get("prediction") or "").upper()
        if actual == "FLAT":
            outcome = "flat"
        elif prediction not in ("UP", "DOWN"):
            outcome = "not_evaluable"
        else:
            outcome = "correct" if prediction == actual else "incorrect"
        counts[outcome] += 1
        cases.append({
            "case_id": f"Case {len(cases) + 1}",
            "analyst_reports": record["analyst_reports"],
            "manager_response": record["manager_response"],
            "prediction": prediction,
            "actual_direction": actual,
            "outcome": outcome,
        })

    review_input = {
        "completed_cases": len(cases),
        "evaluated_directions": counts["correct"] + counts["incorrect"],
        "outcome_counts": counts,
        "cases": cases,
    }
    return client.complete(
        model=model,
        prompt=PROMPT,
        content=INSTRUCTION + "\n\n[Completed previous predictions]: " + text_content(review_input),
    )
