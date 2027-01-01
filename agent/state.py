"""Shared state passed between LangGraph nodes, plus the JSON reply schemas of every agent."""
from __future__ import annotations

import keyword
import re
import sys
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

import config


class AgentState(BaseModel):
    task: str
    run_id: str = ""
    setup: str = "full"
    files: list[str] = Field(default_factory=list)            # file names visible to tools
    file_paths: dict[str, str] = Field(default_factory=dict)  # name -> host path
    use_critic: bool = True

    retrieved_tools: list[dict] = Field(default_factory=list)
    plan: list[dict] = Field(default_factory=list)
    reasoning: str = ""
    pending_specs: list[dict] = Field(default_factory=list)

    current_spec: dict | None = None
    code: str = ""
    tests: str = ""
    dependencies: list[str] = Field(default_factory=list)
    attempts: int = 0
    tests_passed: bool = False
    debug_error: bool = False
    test_log: str = ""
    test_summary: str = ""
    build_started: float = 0.0

    built_tools: list[str] = Field(default_factory=list)
    failed_tools: list[dict] = Field(default_factory=list)
    step_results: list[dict] = Field(default_factory=list)
    answer: str = ""
    outputs: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)  # planner / answer-writer failures

    debug_attempts: int = 0
    safety_blocks: int = 0
    first_try_passes: int = 0
    tools_attempted: int = 0


_RESERVED_NAMES = (
    set(keyword.kwlist)
    | set(getattr(sys, "stdlib_module_names", ()))
    | {p.split(".")[0] for p in config.ALLOWED_PACKAGES}
    | {"tool", "pytest", "driver", "dateutil", "scipy", "sklearn", "pil", "builtins"}
)


# --------------------------------------------------------------------------- agent replies
def snake(name: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(name)).strip("_").lower()
    s = re.sub(r"_+", "_", s)
    if not s or s[0].isdigit():
        s = "tool_" + s
    if s in _RESERVED_NAMES:
        s = ("tool_" + s)[:60]
    return s[:60]


def _as_dict(v: Any) -> dict:
    if isinstance(v, dict):
        return v
    if isinstance(v, list):
        out = {}
        for item in v:
            if isinstance(item, dict) and "name" in item:
                out[str(item["name"])] = str(item.get("type", item.get("description", "")))
            else:
                out[str(item)] = ""
        return out
    return {} if v in (None, "") else {"value": str(v)}


class ToolSpec(BaseModel):
    name: str
    purpose: str = ""
    inputs: dict[str, str] = Field(default_factory=dict)
    output: str = ""
    example: str = ""
    uses_tools: list[str] = Field(default_factory=list)

    @field_validator("name", mode="before")
    @classmethod
    def _name(cls, v):
        return snake(v)

    @field_validator("inputs", mode="before")
    @classmethod
    def _inputs(cls, v):
        return {str(k): str(t) for k, t in _as_dict(v).items()}

    @field_validator("purpose", "output", "example", mode="before")
    @classmethod
    def _text(cls, v):
        return v if isinstance(v, str) else ("" if v is None else str(v))

    @field_validator("uses_tools", mode="before")
    @classmethod
    def _uses(cls, v):
        if not v:
            return []
        return [snake(x) for x in (v if isinstance(v, list) else [v])]


class PlanStep(BaseModel):
    id: int = 0
    action: Literal["use_tool", "build_tool"]
    tool: str | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    spec: ToolSpec | None = None

    @field_validator("action", mode="before")
    @classmethod
    def _action(cls, v):
        v = str(v).lower()
        return "build_tool" if "build" in v or "new" in v or "create" in v else "use_tool"

    @field_validator("inputs", mode="before")
    @classmethod
    def _inputs(cls, v):
        return v if isinstance(v, dict) else {}

    @model_validator(mode="after")
    def _fill(self):
        if self.tool:
            self.tool = snake(self.tool)
        if self.action == "build_tool":
            if self.spec is None:
                if not self.tool:
                    raise ValueError("build_tool step needs a spec")
                self.spec = ToolSpec(name=self.tool, purpose=f"Tool {self.tool}",
                                     inputs={k: "value" for k in self.inputs})
            self.tool = self.spec.name
        if not self.tool:
            raise ValueError("use_tool step needs a tool name")
        return self


class Plan(BaseModel):
    steps: list[PlanStep] = Field(default_factory=list)
    reasoning: str = ""

    @field_validator("reasoning", mode="before")
    @classmethod
    def _r(cls, v):
        return v if isinstance(v, str) else str(v or "")


class BuilderReply(BaseModel):
    code: str
    dependencies: list[str] = Field(default_factory=list)

    @field_validator("dependencies", mode="before")
    @classmethod
    def _deps(cls, v):
        return v if isinstance(v, list) else ([] if not v else [str(v)])


class TestsReply(BaseModel):
    tests: str


class DebugReply(BaseModel):
    diagnosis: str = ""
    fix_target: Literal["code", "test"] = "code"
    code: str = ""
    tests: str = ""

    @field_validator("fix_target", mode="before")
    @classmethod
    def _t(cls, v):
        return "test" if "test" in str(v).lower() else "code"


class CriticReply(BaseModel):
    scores: dict[str, int]
    decision: Literal["save", "reject"] = "save"
    tags: list[str] = Field(default_factory=list)
    one_line_description: str = ""

    @field_validator("scores", mode="before")
    @classmethod
    def _scores(cls, v):
        out = {}
        for k, s in (v or {}).items():
            try:
                out[str(k).lower()] = int(round(float(s)))
            except (TypeError, ValueError):
                out[str(k).lower()] = 0
        return out

    @field_validator("decision", mode="before")
    @classmethod
    def _d(cls, v):
        return "reject" if "reject" in str(v).lower() else "save"


class ScriptReply(BaseModel):
    code: str
