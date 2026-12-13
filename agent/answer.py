"""The final answer: its format, the submit_answer tool, and the checks against the retrieved pages.

Strict tool rules follow the Bedrock structured output guide (docs.aws.amazon.com/bedrock, checked
2026-12-12): every object forbids extra fields, and the schema holds no length or number limits.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict

SUBMIT_NAME = "submit_answer"


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    datasheet: str
    page: int  # the PDF page


class FinalAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["answered", "not_in_documents", "general_knowledge"]
    answer: str
    citations: list[Citation]


SUBMIT_TOOL = {
    "toolSpec": {
        "name": SUBMIT_NAME,
        "description": "Give your final answer. Call this once, when you are finished.",
        "strict": True,
        "inputSchema": {"json": FinalAnswer.model_json_schema()},
    }
}


def record_passages(data: dict | None, passages: dict) -> None:
    """Add the text of each retrieved passage to passages, under (datasheet, page)."""
    for passage in (data or {}).get("passages", []):
        texts = passages.setdefault((passage["datasheet"], passage["page"]), [])
        if passage["text"] not in texts:
            texts.append(passage["text"])


def check_answer(raw, passages: dict) -> tuple[FinalAnswer, list[str]]:
    """Read a submitted answer and list what is wrong with its citations. A wrong shape raises ValidationError."""
    answer = FinalAnswer.model_validate(raw)
    problems = []
    if answer.status == "answered" and not answer.citations:
        problems.append("no_citation")
    if answer.status != "answered" and answer.citations:
        problems.append("contradiction")
    if any((citation.datasheet, citation.page) not in passages for citation in answer.citations):
        problems.append("invented_citation")
    return answer, problems
