"""The tasks, and the checks on a run that code can do. No model is called here."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, model_validator

from agent.answer import SUBMIT_NAME
from agent.loop import RunState

# category -> (expected_status, should_search)
CATEGORIES = {
    "lookup": ("answered", True),
    "multi_step": ("answered", True),
    "selection": ("answered", True),
    "not_in_documents": ("not_in_documents", True),
    "no_search": ("general_knowledge", False),
}


def normal(text: str) -> str:
    """The text with the differences that do not matter removed: spacing, Markdown, kinds of minus and micro sign."""
    text = unicodedata.normalize("NFKC", text)  # also turns a non-breaking space into a space
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)  # hyphens, dashes and the minus sign
    return " ".join(re.sub(r"[*`]", "", text).split())


def _not_blank(text: str) -> str:
    if not normal(text):
        raise ValueError("must not be blank")
    return text


Text = Annotated[str, AfterValidator(_not_blank)]
Page = tuple[Text, Annotated[int, Field(ge=1)]]  # datasheet, PDF page


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: Text
    category: Literal[*CATEGORIES]
    prompt: Text
    expected_status: str
    should_search: bool
    expected_pages: list[Annotated[set[Page], Field(min_length=1)]] = []  # cite at least one page from each group
    expected_facts: list[Annotated[list[Text], Field(min_length=1)]] = []  # each fact: its accepted spellings
    rubric: list[Text] = []  # yes or no criteria for the judge

    @model_validator(mode="after")
    def _fits_together(self):
        """Refuse a task that contradicts itself: every run of it would fail."""
        status, search = CATEGORIES[self.category]
        if (self.expected_status, self.should_search) != (status, search):
            raise ValueError(f"category {self.category} needs expected_status {status} and should_search {search}")
        if status == "answered" and not self.expected_pages:
            raise ValueError("an answered task needs expected_pages")
        if status != "not_in_documents" and not (self.expected_facts or self.rubric):
            raise ValueError(f"a task with status {status} needs expected_facts or a rubric")
        if status != "answered" and self.expected_pages:
            raise ValueError(f"a {status} task cannot have expected_pages")
        return self


def task_sha256(task: Task) -> str:
    """Changes when anything in the task changes, so a run scored with an older version of it can be found."""
    data = task.model_dump()
    data["expected_pages"] = [sorted(map(list, group)) for group in task.expected_pages]  # a set has no fixed order
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def load_tasks(path: Path) -> list[Task]:
    """Read the task file, one JSON object per line. An error names the line."""
    tasks, seen = [], set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").split("\n"), 1):
        if not line.strip():
            continue
        try:
            task = Task.model_validate_json(line)
        except ValidationError as error:
            faults = [f"{'.'.join(map(str, fault['loc'])) or 'task'}: {fault['msg']}" for fault in error.errors()]
            raise ValueError(f"{path}, line {number}: {'; '.join(faults)}") from None
        if task.id in seen:
            raise ValueError(f"{path}, line {number}: the id {task.id} is already used")
        seen.add(task.id)
        tasks.append(task)
    return tasks


# A number and its unit, such as "3.6 V" or "10 mV/°C".
QUANTITY = re.compile(r"(?<!\w)(\d[\d.,]*) ?((?:[^\W\d_]|[%°])[^\s\d.,;-]*)")


def has_fact(fact: str, text: str) -> bool:
    """Whether the text holds the fact as a whole value: "3.6 V" is not in "13.6 V", "-3.6 V" or "3.6 VA"."""
    before = r"(?<!\w)(?<!\d[.,])(?<!(?<![\w%°)])-)"  # the last part: a minus sign, but not the dash in "2.3-3.6 V"
    after = r"(?!\w)(?![.,]\d)"
    return re.search(before + _pattern(normal(fact)) + after, normal(text)) is not None


def _pattern(fact: str) -> str:
    """Case does not matter, except in a unit (mW is not MW). The space between number and unit is optional."""
    pattern, end = "", 0
    for match in QUANTITY.finditer(fact):
        number, unit = match.groups()
        is_word = re.search(r"[^\W\d_]{5}", unit)  # five letters or more: a word such as "channels"
        pattern += _any_case(fact[end : match.start()]) + re.escape(number) + " ?"
        pattern += _any_case(unit) if is_word else re.escape(unit)
        end = match.end()
    return pattern + _any_case(fact[end:])


def _any_case(text: str) -> str:
    return f"(?i:{re.escape(text)})"


def _has_searched(run: RunState) -> bool:
    """Whether at least one search worked. run.searches also counts the ones that came back as an error."""
    return any(call["tool"] != SUBMIT_NAME and call["error"] is None for call in run.calls)


def _cited(run: RunState) -> set:
    return {(citation.datasheet, citation.page) for citation in run.answer.citations}


def score(task: Task, run: RunState) -> dict[str, bool]:
    """One true or false per check."""
    if run.answer is None:
        return {"submitted": False}
    return {
        "submitted": True,
        "status": run.answer.status == task.expected_status,
        "search": _has_searched(run) if task.should_search else run.searches == 0,
        "pages": all(_cited(run) & group for group in task.expected_pages),
        "facts": all(any(has_fact(spelling, run.answer.answer) for spelling in fact) for fact in task.expected_facts),
        "grounded": not run.problems,
    }


def passed(checks: dict[str, bool]) -> bool:
    return all(checks.values())


def suggest_category(task: Task, run: RunState) -> str:
    """A first guess at why a failed run failed: the earliest fault found. "needs_review" means read the trace."""
    if run.stop == "infrastructure":
        return "infrastructure"
    if run.stop == "step_limit":
        return "loop"
    if run.stop == "format_error":
        return "format_error"
    if run.answer is None:
        return "needs_review"
    if task.should_search and run.searches == 0:
        return "from_memory"
    if task.should_search and not _has_searched(run):
        return "bad_arguments"
    if not task.should_search and run.searches > 0:
        return "over_search"
    if any(not (run.passages.keys() & group) for group in task.expected_pages):
        return "needs_review"  # never retrieved: the query, too little searching, or the data
    if run.answer.status != task.expected_status:
        return "wrong_status"
    if run.problems or any(not (_cited(run) & group) for group in task.expected_pages):
        return "wrong_citation"
    return "needs_review"  # a missed fact: a wrong answer, or a spelling the task does not list
