"""关联智能体：读取 Skill，通过模型工具调用获取并解读关系证据。"""
from pathlib import Path
import json

from model_client import ModelClient, text_content
from tools.relation_tool import TOOL, get_relation_evidence

PROMPT = """You are the stock relationship analyst for Company A. Prepare a
concise briefing for the Manager on the historical relationships and recent
evidence from the selected peers. Base the briefing on the evidence supplied
and refer to stocks by their anonymous labels."""

INSTRUCTION = """Use the relationship table to distinguish three things:
transfer entropy ranks the peers by historical information about Company A's
returns beyond its own past returns; the lagged correlation describes the
direction and strength of the historical linear association; the latest
pre-prediction return is a separate observation of the peer's recent move.
Use the table values when citing numbers. Express transfer entropy in bits.
Describe close scores as close. Assess how reliably ranks differ only when
uncertainty estimates are supplied.

Use the available peer news and technical reports to highlight shared
developments, meaningful differences, or a significant event specific to
one peer. Connect news to a price move when the reported timing and evidence
support that reading. Refer to the peer aliases and include headline IDs when
they help trace a key fact. Within each peer report, Company A refers to the
peer identified by that report's heading. Treat unavailable reports as
gaps in the evidence.

Describe any specific link to the target Company A that the evidence
supports. Note when that link is weak, mixed, or unclear. The Manager will
weigh these observations alongside the target's own reports and the market
context. The relationship table accompanies your brief. Keep the brief
focused on developments and links to Company A, citing individual values
when they help explain a specific observation.

Output:
Peer evidence: Summarize the most relevant developments or recent moves,
including the historical relationships that help interpret them.
Links to Company A: Explain any supported connection to the target and
the uncertainties that matter for interpreting it."""


SKILL_PATH = Path(__file__).resolve().parent.parent / "skills" / "stock-relationship" / "SKILL.md"


def _skill_instructions() -> str:
    content = SKILL_PATH.read_text(encoding="utf-8")
    return content.split("\n---\n", 1)[1].lstrip("\n")


def analyze(relation_evidence, *, client: ModelClient, model: str) -> dict:
    """兼容已有匿名证据的直接解读入口；调用方负责先匿名化。"""
    if relation_evidence is None:
        raise ValueError("关联关系证据尚未提供。")
    skill = _skill_instructions()
    summary = client.complete(model=model, prompt=PROMPT + "\n\n" + skill, content=INSTRUCTION + "\n\n[Stock]: Company A\n[Relationship evidence]: " + text_content(relation_evidence))
    return {"relations": relation_evidence, "analysis": summary}


def analyze_with_tool(task=None, *, client: ModelClient, model: str, evidence=None, peer_reports=None) -> dict:
    """工具调用返回匿名关系表和关联股简报，支持预先计算关系表。"""
    if evidence is None:
        if not isinstance(task, dict):
            raise TypeError("关联分析需要本地任务配置或已计算的匿名关系表。")
        required = ("price_root", "stock", "prediction_date", "estimator")
        if any(not task.get(key) for key in required):
            raise ValueError("关联分析缺少行情目录、股票、预测日或已确认的计算方式。")
        if task["estimator"] != "standard_te":
            raise ValueError("关联计算仅支持标准转移熵 standard_te。")
    skill = _skill_instructions()
    messages = [
        {"role": "system", "content": PROMPT + "\n\n" + skill},
        {"role": "user", "content": INSTRUCTION + "\n\n[Stock]: Company A\nUse the tool to retrieve relationship evidence."},
    ]
    turn = client.chat(model=model, messages=messages, tools=[TOOL], tool_choice="auto")
    calls = turn.get("tool_calls") or []
    if len(calls) != 1 or calls[0].get("function", {}).get("name") != "get_relation_evidence":
        raise ValueError("模型未正确调用关联关系工具，请检查模型的工具调用能力。")
    call = calls[0]
    try:
        arguments = json.loads(call["function"].get("arguments", "{}"))
    except (ValueError, TypeError) as error:
        raise ValueError("工具调用参数格式错误。") from error
    if arguments != {} or not isinstance(call.get("id"), str) or not call["id"]:
        raise ValueError("关联工具不接收模型提供的参数，且需要有效调用 ID。")
    if evidence is None:
        evidence = get_relation_evidence(
            task["price_root"], task["stock"], task["prediction_date"],
            estimator=task["estimator"],
        )
    tool_result = dict(evidence, peer_reports=peer_reports) if peer_reports is not None else evidence
    messages.append(turn)
    messages.append({"role": "tool", "tool_call_id": call["id"], "content": text_content(tool_result)})
    final = client.chat(model=model, messages=messages, tools=[TOOL], tool_choice="none")
    summary = final.get("content")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("模型没有返回关联关系分析。")
    return {"relations": evidence, "analysis": summary}
