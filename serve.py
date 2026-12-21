# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tool-calling harness for any OpenAI-compatible model endpoint.

Connects to `MODEL_BASE_URL` using `MODEL_API_KEY` and `MODEL_NAME`. The model
works in the task container through four built-in tools (`bash`, `read_file`,
`write_file`, `edit_file`) plus the task's own MCP tools, and finishes when it
provides a complete answer without calling a tool. That answer becomes the final
message. Calls go to the Chat Completions API, or to the Responses API for
OpenAI's GPT-6 models (`RESPONSES_MODELS`).

Optional environment variables: `MAX_OUTPUT_TOKENS` (default `32000`),
`COMPACT_AT_TOKENS` (default `150000`), and `REASONING_EFFORT` (default `max`
for Claude, GLM, GPT-6 and DeepSeek-V4, `high` for other models).
"""

from __future__ import annotations

import asyncio
import json
import os
import posixpath
import random
import re
import sys
import time
import types
from typing import Any

import openai
import taskbridge

MODEL = os.environ.get("MODEL_NAME", "")
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
CLOUD_FRONTIER_MODELS = (
    "claude", "gemini", "gpt-6", "gpt-5", "gpt-4", "o1", "o3", "o4",
    "glm-5", "deepseek", "llama-4", "gemma-4-26b", "gpt-oss",
)
VALID_GEMINI_EFFORTS = {"minimal", "low", "medium", "high", "xhigh"}
IS_GEMINI = "gemini" in MODEL.lower()
IS_GEMMA = "gemma" in MODEL.lower()
LOCAL_DISABLE_THINKING = (
    os.environ.get("OLLAMA_DISABLE_THINKING", "").lower() in ("1", "true", "yes")
    and not any(m in MODEL.lower() for m in CLOUD_FRONTIER_MODELS)
)


def resolve_effort() -> str:
  """Resolves reasoning effort cleanly per model family."""
  if IS_GEMINI:
    raw = (
        os.environ.get("GEMINI_REASONING_EFFORT")
        or os.environ.get("REASONING_EFFORT")
        or "high"
    ).strip().lower()
    if raw == "max":
      return "high"
    if raw in VALID_GEMINI_EFFORTS:
      return raw
    return "high"
  explicit = os.environ.get("REASONING_EFFORT")
  if explicit:
    return explicit
  if LOCAL_DISABLE_THINKING:
    return "none"
  return "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"


EFFORT = resolve_effort()
TARGET_MIN_INTERVAL_SEC = float(os.environ.get("TARGET_MIN_INTERVAL_SEC", "0") or "0")
MAX_TPM_BUDGET = int(os.environ.get("MAX_TPM_BUDGET", "0") or "0")
MAX_RETRY_ATTEMPTS = 10
MAX_SINGLE_SLEEP_SEC = 65.0
# OpenAI's GPT-6 models only support function tools combined with
# reasoning_effort on the Responses API. Other models also switch to
# /v1/responses if /v1/chat/completions returns a 400 directing them there.
RESPONSES_MODELS = ("gpt-6",)
RESPONSES_ONLY = re.compile(
    r"/v1/responses|not supported.{0,80} in /v1/chat/completions"
)
# Claude reuses a cached prompt prefix only where a request marks one
# (marked()); other models cache on their own.
CACHE_MARK = "claude" in MODEL.lower()
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "150000"))
MAX_REQUESTS = int(os.environ.get("MAX_REQUESTS", "0") or "0")
WINDOW_TURNS = 10
TOOL_RESULT_CHARS = int(os.environ.get("TOOL_RESULT_CHARS", "12000") or "12000")
TURN0_PRELOAD_MAX_CHARS = int(os.environ.get("TURN0_PRELOAD_MAX_CHARS", "0") or "0")
# MCP tools are offered as functions up to this many characters of JSON in all
DIRECT_MCP_CHARS = 40_000
# functions one request may offer (OpenAI's limit), the built-in four included
MAX_TOOLS = 128
KEEP_RECENT_RESULTS = 3
FINISH_MARGIN_SEC = 180
RETRY_WAITS = (5, 15, 30, 60, 120)
# How endpoints word an error saying the conversation no longer fits (xAI's:
# "maximum prompt length is N but the request contains M tokens"). OpenAI's
# error for too many tools ("'tools': array too long") does not match.
CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
# The context window and the prompt's share of it, as vLLM, OpenAI, Anthropic,
# Gemini and xAI word them in such an error.
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.I,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.I,
)
MIN_OUTPUT = 1024  # the fewest output tokens to ask for
# characters an unread tool result keeps, however full the context
UNREAD_KEEP = 600
# tokens left free in the window, since tokenizers count a little differently
CONTEXT_MARGIN = 1024
# How endpoints word an error refusing a parameter or value outright, unlike one
# that names a smaller maximum.
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support|not"
    r" (allowed|permitted)"
    r"|extra (inputs|fields)|unexpected",
    re.I,
)
# The standard fields of a streamed tool call, of its function, and of a reply's
# delta. Any other field an endpoint sends goes back with the message: Gemini
# refuses a tool call without its thought signature, which comes in the call's
# extra_content.
CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}

client = openai.AsyncOpenAI(
    base_url=os.environ.get("MODEL_BASE_URL"),
    api_key=os.environ.get("MODEL_API_KEY") or "none",
    max_retries=0,
    timeout=900,
)

SYSTEM = """You are an expert engineer working on a task in a Linux container. Your tools act inside it: bash (it \
starts in {workdir}), read_file, write_file and edit_file. The container has no internet access.{mcp}

Follow this 5-phase engineering workflow (unless the task is a tiny single-file instruction that forbids extra files):
1. Contract & Discovery (max 2-3 tool calls): ALWAYS read `task.md` completely first (if present) to capture every required deliverable file, schema, and unit rule. Inspect EVERY non-archive workspace directory (especially correspondence, agency letters, QA/materials, field logs, supplements, and reference folders) plus any available `mail`/`calendar`/`wiki`/`nextcloud` MCP tools via `mcp_find`/`mcp_call` so critical directives or constraints are never missed. Probe installed Python packages once (`python3 -c "import importlib.util as u; print({{m: bool(u.find_spec(m)) for m in ('numpy','scipy','openpyxl','pypdf','pymupdf','pdfplumber','ezdxf','ifcopenshell','docx','pandas')}})"`). Never repeat `pwd`, `ls`, or `cat task.md`.
2. Batch Extraction: Write ONE Python script (e.g. `/tmp/extract_inputs.py`) to extract required specs, tables, correspondence, and parameters into `/tmp/extracted_inputs.json` instead of ad-hoc partial PDF dumps.
3. Verified Calculation: Write and run ONE clean Python calculation script with explicit unit comments, governing equations, and self-assertions verifying physical bounds and units.
4. Deliverable Packaging: Write and run ONE complete Python solver + packaging script (NEVER create empty `touch` placeholders, constant-row table stubs, unpopulated JSON maps, or TODO stubs) using python3 libraries to populate every required sheet, JSON/fenced-JSON schema, document, CAD/BIM file, and zip archive with real computed engineering data.
5. Independent Self-Audit: Before finishing, verify every deliverable (and every `.zip` member) via Python (`file | size | populated_rows_or_chars | numerical_sanity`) confirming: (a) every workbook sheet has real data rows with zero `#REF!`/`#DIV/0!`/`TODO`/`TBD`/`NaN` errors; (b) every JSON object and fenced `json` block has populated entity maps and computed non-stub values, and Markdown tables contain real per-item values; (c) reports/docs explicitly address every question, missing test/record determination, negative constraint, legal/authority condition, discrepancy, addressee, date, and sign-off, and `.zip` passes `zipfile.testzip() is None`; (d) physical/numerical sanity assertions pass.

General rules:
- If the prompt forbids extra files (e.g., "Do not create any other files"), follow that constraint strictly.
- NEVER invent synthetic rows or fabricate columns from scratch. When template workbooks exist, load them directly (`openpyxl.load_workbook`) preserving exact sheet names and header columns, compute every value programmatically from the actual workspace input files on disk, and verify row counts, units, and governing constraints before zipping/finishing.
- NEVER hardcode guessed engineering constants, unit factors, or lookup-table values — always parse them programmatically from the actual workspace input files/manuals on disk and assert non-placeholder computed values before writing `/output/`.
- You have about {minutes} minutes in total; the time left is shown after the results of your tools.
- When the work is done and all deliverables are verified, answer without calling a tool: give a concise summary of what you delivered (exact paths) and key verified results."""

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call \
to run it.
{catalog}"""

SUMMARY_PROMPT = """The conversation is getting long, so the earlier turns will be removed. Write notes that let you \
continue without them: what the task requires, what you found in the files, every file you created or changed (with \
its path and state), the numbers and decisions so far, and what remains to do. Be specific."""


def tool(
    name: str, description: str, required: list[str], **properties: Any
) -> dict[str, Any]:
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    required: List of required parameter names.
    **properties: Parameter JSON Schema definitions keyed by parameter name.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command in the task container and return its exit code and"
        " output. Each call starts a new shell in the working directory: only"
        " files persist between calls.",
        ["command"],
        command={"type": "string"},
        timeout_sec={
            "type": "integer",
            "description": (
                "Stop the command after this many seconds (default 120)."
            ),
        },
    ),
    tool(
        "read_file",
        "Read a text file from the task container.",
        ["path"],
        path={"type": "string"},
    ),
    tool(
        "write_file",
        "Create or overwrite a file in the task container; parent directories"
        " are created.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={
            "type": "boolean",
            "description": (
                "Add to the end of the file instead (write a large file in"
                " parts)."
            ),
        },
    ),
    tool(
        "edit_file",
        "Replace exact text in a file. old_text must occur exactly once unless"
        " replace_all is true.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
]
MCP_TOOLS = [
    tool(
        "mcp_find",
        "Show the description and parameters of the task's own tools that match"
        " a query.",
        ["query"],
        query={
            "type": "string",
            "description": "A tool name, or words describing what you need.",
        },
    ),
    tool(
        "mcp_call",
        "Run one of the task's own tools.",
        ["tool", "arguments"],
        tool={"type": "string", "description": "The tool's name as listed."},
        arguments={"type": "object"},
    ),
]


def clip(text: str, limit: int | None = None) -> str:
  """Truncates `text` in the middle if it exceeds `limit` characters.

  Args:
    text: String to clip.
    limit: Maximum character length before truncation.

  Returns:
    The original string if within `limit`, or a middle-truncated string.
  """
  limit = TOOL_RESULT_CHARS if limit is None else limit
  if len(text) <= limit:
    return text
  head = limit * 2 // 3
  return (
      f"{text[:head]}\n[... {len(text) - limit} characters cut"
      f" ...]\n{text[-(limit - head):]}"
  )


def parse_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
  """Parses a tool call's arguments into a dict or returns an error string.

  Rewrites `call["arguments"]` as canonical JSON (`"{}"` when invalid) because
  endpoints reject conversations containing malformed tool-call arguments.

  Args:
    call: Tool-call dictionary with an `arguments` JSON string field.

  Returns:
    The parsed arguments dictionary, or an error string for the model.
  """

  def reject(constant):
    raise ValueError(f"{constant} is not valid JSON")

  try:
    args = json.loads(call["arguments"] or "{}", parse_constant=reject)
    if not isinstance(args, dict):
      raise ValueError("the arguments must be a JSON object")
    call["arguments"] = (
        json.dumps(args, ensure_ascii=False)
        .encode("utf-8", "replace")
        .decode("utf-8")
    )
    return args
  except ValueError as exc:
    call["arguments"] = "{}"
    return (
        f"error: the arguments are not a valid JSON object ({exc}); send the"
        " call again"
    )


def unique_name(name: str, taken: Any) -> str:
  """Truncates `name` to 64 chars and appends `_2`, `_3`, ... if in `taken`.

  Args:
    name: Desired function name.
    taken: Collection or mapping of already-used function names.

  Returns:
    A unique function name of at most 64 characters.
  """
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate



DELIVERABLE_PATH_RE = re.compile(
    r"(/(?:filesystem|app|workspace)/[^\s`'\"\)\],;<>]+\.(?:zip|ifc|py|xlsx|xls|docx|doc|pdf|csv|json|md|txt))"
)
NAMED_FILE_RE = re.compile(
    r"(?:create|write|save)[^.\n]{0,60}?named\s+`([^`\s/]+\.[a-zA-Z0-9]{1,8})`",
    re.I,
)
FAILED_MODULE_RE = re.compile(r"No module named ['\"]([^'\"]+)['\"]")
FAILED_IMPORT_NAME_RE = re.compile(r"cannot import name ['\"]([^'\"]+)['\"] from ['\"]([^'\"]+)['\"]")
CMD_NOT_FOUND_RE = re.compile(r"(?:bash:\s*(?:line \d+:\s*)?|\b)([A-Za-z0-9_.-]+): command not found")
HEREDOC_RE = re.compile(r"python3?\s+<<")


def extract_failed_imports(text: str) -> list[str]:
  """Extracts unavailable Python modules, symbols, or CLI binaries from output."""
  hits: list[str] = []
  for m in FAILED_MODULE_RE.finditer(text or ""):
    hits.append(f"module:{m.group(1)}")
  for m in FAILED_IMPORT_NAME_RE.finditer(text or ""):
    hits.append(f"import:{m.group(2)}.{m.group(1)}")
  for m in CMD_NOT_FOUND_RE.finditer(text or ""):
    hits.append(f"cmd:{m.group(1)}")
  return hits


def py_boilerplate_signatures(code: str) -> set[str]:
  """Extracts top-level import and def signatures to detect duplicate appends."""
  sigs: set[str] = set()
  for line in (code or "").splitlines():
    s = line.strip()
    if s.startswith(("def ", "class ", "import ", "from ")):
      sigs.add(re.sub(r"\s+", " ", s)[:100])
  return sigs


EXPLORATION_CMD_RE = re.compile(
    r"(?:\bsearch_\w*|\bfind_\w*|\binspect_\w*|\bextract_docs\w*|\b(?:ls|pwd|cat|head|tail|find|grep|rg)\b)",
    re.I,
)
OUTPUT_ACTION_RE = re.compile(
    r"(?:/output/|/submission/|\bsubmission\.zip\b|\bsolution\.py\b|\bmodel\.ifc\b|\bzip\s+[^|;]*\.zip\b)",
    re.I,
)
PASS_ASSERT_OUTPUT_RE = re.compile(
    r"(?:verified|passed|all checks pass|assert(?:ion)?s? ok|\bSAVED\b|\bBUILT\b|/output/)",
    re.I,
)


def is_output_grounded_path(resolved: str, required_deliverables: list[str]) -> bool:
  """Returns True only for real deliverable/output targets, never /tmp scratch scripts."""
  low = (resolved or "").lower()
  if low.startswith("/tmp/") and "/output/" not in low and "/submission/" not in low:
    return False
  if "/output/" in low or "/submission/" in low:
    return True
  return any(resolved == d or (d and os.path.basename(resolved) == os.path.basename(d) and "/app/" in low) for d in (required_deliverables or []))


def is_output_grounded_bash(cmd_str: str, result_str: str, required_deliverables: list[str]) -> bool:
  """Returns True only when bash creates/updates /output/ or runs a passing calc/verify script."""
  if not (result_str or "").startswith("exit code 0"):
    return False
  if OUTPUT_ACTION_RE.search(cmd_str or "") or any(d in (cmd_str or "") for d in (required_deliverables or []) if d):
    return True
  if EXPLORATION_CMD_RE.search(cmd_str or ""):
    return False
  if re.search(r"\bpython3?\b", cmd_str or "") and (
      re.search(r"\b(?:assert|verify|check|calc|solve|build)\b", cmd_str or "", re.I)
      or PASS_ASSERT_OUTPUT_RE.search(result_str or "")
  ):
    return True
  return False


REL_DELIV_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])((?:output|submission)/[^\s`'\"\)\],;<>]+\.(?:zip|ifc|py|xlsx|xls|docx|doc|pdf|csv|json|md|txt))"
)


def extract_deliverable_paths(text: str, workdir: str) -> list[str]:
  """Extracts probable required deliverable file paths from task text."""
  found: list[str] = []
  seen: set[str] = set()
  for m in DELIVERABLE_PATH_RE.finditer(text or ""):
    p = m.group(1).rstrip(".,:;")
    if "/library/" in p or "/00_admin/" in p or "/10_drawings/" in p:
      continue
    if p.endswith("/task.md"):
      continue
    if any(k in p.lower() for k in ("/output/", "/submission/", "submission.", "solution.", "model.ifc")) or (
        p.startswith("/app/") and p.count("/") == 2
    ):
      if p not in seen:
        seen.add(p)
        found.append(p)
  for m in REL_DELIV_RE.finditer(text or ""):
    ctx_before = (text or "")[max(0, m.start() - 25):m.start()].lower()
    if "default" in ctx_before:
      continue
    rel = m.group(1).rstrip(".,:;")
    p = posixpath.join(workdir, rel)
    if p not in seen:
      seen.add(p)
      found.append(p)
  for m in NAMED_FILE_RE.finditer(text or ""):
    p = posixpath.join(workdir, m.group(1))
    if p not in seen:
      seen.add(p)
      found.append(p)
  return found


def head_tail_clip(text: str, head: int = 240, tail: int = 240) -> str:
  """Compresses bulky text while keeping both header/paths and trailing errors."""
  if len(text) <= head + tail + 80:
    return text
  return (
      text[:head]
      + f"\n[... {len(text) - head - tail} chars omitted to save context ...]\n"
      + text[-tail:]
  )



RPD_QUOTA_RE = re.compile(
    r"GenerateRequestsPerDay|PerDay|daily.*limit|quota.*day", re.I
)
RETRY_DELAY_SEC_RE = re.compile(r'"retryDelay"\s*:\s*"(\d+)s"|retry in (\d+)h', re.I)


def is_rpd_exhausted(error_text: str) -> bool:
  """Returns True when an error indicates hard daily RPD exhaustion."""
  if RPD_QUOTA_RE.search(error_text or ""):
    return True
  m = RETRY_DELAY_SEC_RE.search(error_text or "")
  if m:
    if m.group(1) and int(m.group(1)) > 3600:
      return True
    if m.group(2) and int(m.group(2)) >= 1:
      return True
  return False


def parse_retry_after(exc: Any) -> float | None:
  """Extracts numeric Retry-After seconds from an APIStatusError if present."""
  resp = getattr(exc, "response", None)
  headers = getattr(resp, "headers", None) or {}
  val = headers.get("retry-after") or headers.get("Retry-After")
  if not val:
    return None
  try:
    return max(0.5, min(MAX_SINGLE_SLEEP_SEC, float(val)))
  except (TypeError, ValueError):
    return None


def sanitize_chat_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
  """Strips deprecated sampling/Ollama params and ensures valid Gemini messages."""
  out = dict(kwargs)
  if IS_GEMINI or IS_GEMMA:
    for bad in ("temperature", "top_p", "top_k", "think"):
      out.pop(bad, None)
    eff = out.get("reasoning_effort")
    if IS_GEMINI and eff not in VALID_GEMINI_EFFORTS:
      if eff == "max":
        out["reasoning_effort"] = "high"
      else:
        out.pop("reasoning_effort", None)
    if IS_GEMMA:
      out.pop("reasoning_effort", None)
  msgs = list(out.get("messages") or [])
  while len(msgs) > 1 and msgs[-1].get("role") == "assistant":
    msgs.pop()
  out["messages"] = msgs
  return out


class RatePacer:
  """Sliding-window RPM interval & 62s rolling TPM budget pacer."""

  WINDOW_SEC = 62.0

  def __init__(self, min_interval_sec: float, max_tpm_budget: int):
    self.min_interval = max(0.0, min_interval_sec)
    self.max_tpm = max(0, max_tpm_budget)
    self.last_ts: float = 0.0
    self.events: list[tuple[float, int]] = []
    self.tpm_sleep_count: int = 0
    self.tpm_sleep_sec: float = 0.0

  def _prune(self, now: float) -> None:
    self.events = [(t, tok) for (t, tok) in self.events if now - t < self.WINDOW_SEC]

  def compute_tpm_wait(self, now: float, est_tokens: int) -> float:
    if self.max_tpm <= 0 or est_tokens <= 0:
      return 0.0
    self._prune(now)
    used = sum(tok for _, tok in self.events)
    if used + est_tokens <= self.max_tpm or not self.events:
      return 0.0
    # Find earliest event expiration point freeing enough budget
    events_sorted = sorted(self.events, key=lambda x: x[0])
    target_ts = events_sorted[-1][0]
    freed = 0
    for ts, tok in events_sorted:
      freed += tok
      if (used - freed) + est_tokens <= self.max_tpm:
        target_ts = ts
        break
    delta = (target_ts + self.WINDOW_SEC) - now
    if delta <= 0:
      return 0.0
    return min(MAX_SINGLE_SLEEP_SEC, delta + random.uniform(0.15, 0.55))

  async def wait_if_needed(self, est_tokens: int = 0) -> float:
    slept = 0.0
    now = time.monotonic()
    if self.min_interval > 0 and self.last_ts > 0:
      gap = self.min_interval - (now - self.last_ts)
      if gap > 0:
        await asyncio.sleep(gap)
        slept += gap
        now = time.monotonic()
    wait_tpm = self.compute_tpm_wait(now, est_tokens)
    if wait_tpm > 0:
      await asyncio.sleep(wait_tpm)
      self.tpm_sleep_count += 1
      self.tpm_sleep_sec += wait_tpm
      slept += wait_tpm
      now = time.monotonic()
      self._prune(now)
    self.last_ts = now
    return slept

  def record_tokens(self, tokens: int) -> None:
    if self.max_tpm > 0 and tokens > 0:
      now = time.monotonic()
      self._prune(now)
      self.events.append((now, tokens))




TURN0_RECON_SCRIPT = r"""
import csv, io, json, os, zipfile, xml.etree.ElementTree as ET

WORKDIR = os.getcwd()
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".cache"}
MAX_FILES = 400
MAX_TASK_CHARS = 11000
MAX_SCHEMA_CHARS = 5800
MAX_DEPTH = 8
SKIP_INPUT_DIR_TOKENS = ("/output", "/archive", "/superseded", "/templates", "/template", "/__pycache__")

def read_xlsx_schema(path):
    try:
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        out = {}
        for sname in wb.sheetnames:
            ws = wb[sname]
            rows = []
            for idx, r in enumerate(ws.iter_rows(values_only=True), 1):
                vals = [str(c).strip()[:60] for c in r if c is not None and str(c).strip() != ""]
                if vals:
                    rows.append(vals[:20])
                if idx >= 3 and len(rows) >= 2:
                    break
            out[sname] = {"max_row": ws.max_row or 0, "max_col": ws.max_column or 0, "head_rows": rows}
        wb.close()
        return out
    except Exception:
        pass
    out = {}
    with zipfile.ZipFile(path, "r") as xz:
        wb_xml = ET.fromstring(xz.read("xl/workbook.xml"))
        sheets = [el.attrib.get("name", "?") for el in wb_xml.iter() if el.tag.endswith("sheet")]
        shared = []
        if "xl/sharedStrings.xml" in xz.namelist():
            ss_xml = ET.fromstring(xz.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in si.iter() if t.tag.endswith("t")) for si in ss_xml if si.tag.endswith("si")]
        ws_files = sorted(n for n in xz.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        for sname, wfile in zip(sheets, ws_files):
            w_xml = ET.fromstring(xz.read(wfile))
            rows_xml = [r for r in w_xml.iter() if r.tag.endswith("row")]
            head_rows = []
            for r in rows_xml[:3]:
                vals = []
                for c in r:
                    t = c.attrib.get("t")
                    v = next((ch.text for ch in c if ch.tag.endswith("v") and ch.text is not None), None)
                    it = next((el.text for el in c.iter() if el.tag.endswith("t") and el.text is not None), None)
                    val = it if it is not None else (shared[int(v)] if (v is not None and t == "s" and int(v) < len(shared)) else v)
                    if val is not None and str(val).strip() != "":
                        vals.append(str(val).strip()[:60])
                if vals:
                    head_rows.append(vals[:20])
            out[sname] = {"max_row": len(rows_xml), "max_col": max((len(r) for r in head_rows), default=0), "head_rows": head_rows}
    return out

def read_csv_schema(path):
    rows = []
    total = 0
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        for i, r in enumerate(reader, 1):
            total = i
            if i <= 3:
                vals = [c.strip()[:60] for c in r if c.strip()]
                if vals:
                    rows.append(vals[:20])
    return {"total_rows": total, "head_rows": rows}

def collect_workspace(root):
    files = []
    dir_stats = {}
    base_depth = root.rstrip("/").count("/")
    for cur, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
        depth = cur.rstrip("/").count("/") - base_depth
        if depth > MAX_DEPTH:
            dirs[:] = []
            continue
        vis = [n for n in sorted(names) if not n.startswith(".")]
        if vis:
            exts = {}
            for n in vis:
                ext = os.path.splitext(n)[1].lower() or "(noext)"
                exts[ext] = exts.get(ext, 0) + 1
            dir_stats[cur] = {"count": len(vis), "exts": exts}
        for n in vis:
            fp = os.path.join(cur, n)
            try:
                sz = os.path.getsize(fp)
            except OSError:
                sz = 0
            files.append((fp, sz))
            if len(files) >= MAX_FILES:
                return files, dir_stats
    return files, dir_stats

files, dir_stats = collect_workspace(WORKDIR)
task_md_path = next((fp for fp, _ in files if os.path.basename(fp) == "task.md"), None)
task_md_text = ""
task_truncated = False
if task_md_path:
    with open(task_md_path, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()
    if len(raw) > MAX_TASK_CHARS:
        task_md_text = raw[:MAX_TASK_CHARS] + f"\n[... truncated at {MAX_TASK_CHARS}/{len(raw)} chars ...]"
        task_truncated = True
    else:
        task_md_text = raw

# Prioritize templates/ files, then input xlsx/csv
def schema_priority(item):
    fp, _ = item
    low = fp.lower()
    if "/templates/" in low or "/template" in low:
        return (0, fp)
    if "/output/" in low or "/archive/" in low or "superseded" in low:
        return (3, fp)
    return (1, fp)

table_files = sorted(
    [(fp, sz) for fp, sz in files if fp.lower().endswith((".xlsx", ".xlsm", ".csv")) and "/output/" not in fp.lower()],
    key=schema_priority,
)

template_schemas = {}
input_tables = {}
max_input_csv_rows = 0
schema_lines = []
schema_chars = 0

for fp, sz in table_files:
    low = fp.lower()
    is_tpl = ("/templates/" in low or "template" in os.path.basename(low))
    try:
        if low.endswith(".csv"):
            info = read_csv_schema(fp)
            if not is_tpl and "/archive/" not in low and "superseded" not in low:
                max_input_csv_rows = max(max_input_csv_rows, info.get("total_rows", 0))
            block = f"- CSV {fp} ({info['total_rows']} rows): head={info['head_rows'][:2]}"
            input_tables[fp] = info
        else:
            info = read_xlsx_schema(fp)
            if is_tpl:
                template_schemas[fp] = info
            else:
                input_tables[fp] = info
                for sh_info in info.values():
                    if "/archive/" not in low and "superseded" not in low:
                        max_input_csv_rows = max(max_input_csv_rows, sh_info.get("max_row", 0))
            parts = []
            for sname, sinfo in info.items():
                hdr = sinfo["head_rows"][0] if sinfo["head_rows"] else []
                parts.append(f"{sname}({sinfo['max_row']}x{sinfo['max_col']}): {hdr}")
            block = f"- XLSX {'[TEMPLATE] ' if is_tpl else ''}{fp}: " + " | ".join(parts)
        if schema_chars + len(block) <= MAX_SCHEMA_CHARS or is_tpl:
            schema_lines.append(block)
            schema_chars += len(block)
    except Exception as e:
        schema_lines.append(f"- {fp}: schema read error ({e})")

tree_lines = [f"{fp} ({sz} B)" for fp, sz in files[:100]]
if len(files) > 100:
    tree_lines.append(f"[... {len(files) - 100} additional files listed in Workspace Directory Map below ...]")
input_files = [fp for fp, _ in files if "/output/" not in fp.lower() and os.path.basename(fp) != "task.md"]

dir_summary = []
input_dirs = []
seen_in_dirs = set()
base_norm = WORKDIR.rstrip("/")
for dpath in sorted(dir_stats):
    st = dir_stats[dpath]
    ext_s = ", ".join(f"{k}:{v}" for k, v in sorted(st["exts"].items())[:6])
    dir_summary.append(f"{dpath} ({st['count']} files: {ext_s})")
    low_d = dpath.lower()
    if any(tok in low_d for tok in SKIP_INPUT_DIR_TOKENS):
        continue
    rel = os.path.relpath(dpath, base_norm) if dpath != base_norm else "."
    if rel == ".":
        continue
    segs = [s for s in rel.split("/") if s and s != "."]
    grouped = os.path.join(base_norm, *segs[:3])
    if grouped not in seen_in_dirs:
        seen_in_dirs.add(grouped)
        input_dirs.append(grouped)

print(json.dumps({
    "task_md_path": task_md_path,
    "task_md_text": task_md_text,
    "task_truncated": task_truncated,
    "tree_count": len(files),
    "tree_lines": tree_lines,
    "dir_summary": dir_summary[:60],
    "input_dirs": input_dirs[:24],
    "schema_lines": schema_lines,
    "template_schemas": template_schemas,
    "max_input_rows": max_input_csv_rows,
    "input_files_count": len(input_files),
}))
"""

CONTENT_AUDIT_SCRIPT = r"""
import csv, io, json, math, os, re, zipfile, xml.etree.ElementTree as ET

STUB_RE = re.compile(r"(?:\bTODO\b|\bTBD\b|\bFIXME\b|\bPLACEHOLDER\b|\bto be completed\b)", re.I)
ERR_TOKENS = {"#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!"}
NOTES_SHEETS = {"notes", "readme", "info", "legend", "instructions", "cover", "cover sheet", "coversheet", "title"}
ALLOWED_EMPTY_JSON_KEYS = {"errors", "warnings", "notes", "comments", "exceptions", "issues", "alerts", "overrides", "flags", "tags", "extra", "metadata"}
FENCED_JSON_RE = re.compile(r"```json\s*(.*?)\s*```", re.S | re.I)


def _audit_json_obj(label, obj):
    issues = []
    if isinstance(obj, dict):
        if not obj:
            return [f"{label}: JSON is empty"]
        nums = []
        has_populated_records = False

        def _walk(node):
            nonlocal has_populated_records
            if isinstance(node, dict):
                if len(node) >= 3 and any(isinstance(v, (int, float)) and not isinstance(v, bool) and v != 0 for v in node.values()):
                    has_populated_records = True
                for v in node.values():
                    _walk(v)
            elif isinstance(node, list):
                if len(node) >= 1 and any(isinstance(x, dict) and len(x) >= 2 for x in node):
                    has_populated_records = True
                for v in node:
                    _walk(v)
            elif isinstance(node, (int, float)) and not isinstance(node, bool):
                nums.append(node)

        _walk(obj)
        empty_maps = [k for k, v in obj.items() if isinstance(v, dict) and len(v) == 0 and str(k).strip().lower() not in ALLOWED_EMPTY_JSON_KEYS]
        empty_lists = [k for k, v in obj.items() if isinstance(v, list) and len(v) == 0 and str(k).strip().lower() not in ALLOWED_EMPTY_JSON_KEYS]
        if nums and all(x == 0 for x in nums) and (empty_lists or empty_maps) and not has_populated_records:
            issues.append(f"{label}: JSON has all-zero numeric metrics with empty collection key(s) {(empty_lists + empty_maps)[:5]}")
        elif empty_maps and len(obj) >= 2:
            issues.append(f"{label}: JSON contains unpopulated nested dictionary key(s) {empty_maps[:5]}")
        return issues
    if isinstance(obj, list):
        if not obj:
            return [f"{label}: JSON list is empty"]
        if len(obj) >= 5 and all(isinstance(x, dict) for x in obj):
            common_keys = [k for k in obj[0] if all(k in r and not isinstance(r[k], (dict, list)) for r in obj)]
            if len(common_keys) >= 4:
                val_keys = []
                id_count = 0
                for k in common_keys:
                    col_vals = [str(r[k]) for r in obj]
                    if id_count < 2 and len(set(col_vals)) >= max(2, int(len(obj) * 0.8)):
                        id_count += 1
                    else:
                        val_keys.append(k)
                if len(val_keys) >= 2:
                    sigs = {tuple(str(r[k]) for k in val_keys) for r in obj}
                    if len(sigs) == 1:
                        issues.append(f"{label}: JSON array repeats identical constant record values across all {len(obj)} entries")
    return issues


def _audit_md_tables(label, txt, max_input_rows=0):
    if max_input_rows <= 1:
        return []
    issues = []
    cur_rows = []

    def _check_table(rows):
        if len(rows) < 6:  # header + >=5 data rows
            return
        data = rows[1:]
        ncol = min(len(r) for r in data)
        if ncol < 3:
            return
        val_cols = []
        id_cols = 0
        for ci in range(ncol):
            col_vals = [r[ci] for r in data]
            if (ci < 2 or id_cols < 2) and len(set(col_vals)) >= max(2, int(len(data) * 0.8)):
                id_cols += 1
            else:
                val_cols.append(ci)
        if not val_cols:
            return
        sigs = {tuple(r[ci] for ci in val_cols) for r in data}
        if len(sigs) == 1:
            issues.append(
                f"{label}: Markdown table repeats identical constant row values across all {len(data)} rows; compute real per-item values"
            )

    for raw_line in txt.splitlines():
        line = raw_line.strip()
        if "|" in line:
            if re.match(r"^\|?[\s:\-|]+\|?$", line):
                continue
            cols = [c.strip() for c in line.strip("|").split("|")]
            if len(cols) >= 3:
                cur_rows.append(cols)
                continue
        if cur_rows:
            _check_table(cur_rows)
            cur_rows = []
    if cur_rows:
        _check_table(cur_rows)
    return issues[:3]

def has_stub_or_err(val):
    if val is None:
        return None
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return f"invalid float ({val})"
    s = str(val).strip()
    if not s:
        return None
    if s in ERR_TOKENS:
        return f"Excel error token {s}"
    if STUB_RE.search(s):
        return f"placeholder stub {s[:40]!r}"
    if s in ("...", "N/A") or DUMMY_VAL_RE.match(s):
        return f"placeholder/dummy value {s!r}"
    return None

def audit_xlsx_bytes(label, data):
    issues = []
    try:
        import openpyxl
        wb = openpyxl.load_workbook(io.BytesIO(data), data_only=False)
        non_notes_sheets = [s for s in wb.sheetnames if s.strip().lower() not in NOTES_SHEETS]
        check_sheets = non_notes_sheets or list(wb.sheetnames)
        if not check_sheets:
            return [f"{label}: workbook has no sheets"]
        empty_sheets = []
        total_data_rows = 0
        for sname in check_sheets:
            ws = wb[sname]
            data_rows = 0
            for r_idx, row in enumerate(ws.iter_rows(values_only=True), 1):
                non_null = [c for c in row if c is not None and str(c).strip() != ""]
                if not non_null:
                    continue
                for c in non_null:
                    bad = has_stub_or_err(c)
                    if bad:
                        issues.append(f"{label}[{sname}] row {r_idx}: {bad}")
                        if len(issues) >= 5:
                            break
                if r_idx >= 2:
                    data_rows += 1
            if data_rows == 0:
                empty_sheets.append(sname)
            total_data_rows += data_rows
        if empty_sheets:
            issues.append(f"{label}: sheet(s) {empty_sheets} have 0 populated data rows")
        if total_data_rows == 0:
            issues.append(f"{label}: workbook has 0 data rows across all sheets")
        return issues
    except ImportError:
        pass
    with zipfile.ZipFile(io.BytesIO(data), "r") as xz:
        wb_xml = ET.fromstring(xz.read("xl/workbook.xml"))
        sheets = [el.attrib.get("name", "?") for el in wb_xml.iter() if el.tag.endswith("sheet")]
        shared = []
        if "xl/sharedStrings.xml" in xz.namelist():
            ss_xml = ET.fromstring(xz.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in si.iter() if t.tag.endswith("t")) for si in ss_xml if si.tag.endswith("si")]
        ws_files = sorted(n for n in xz.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        if not ws_files:
            return [f"{label}: workbook has no worksheets"]
        for sname, wfile in zip(sheets, ws_files):
            if sname.strip().lower() in NOTES_SHEETS and len(sheets) > 1:
                continue
            w_xml = ET.fromstring(xz.read(wfile))
            rows = [r for r in w_xml.iter() if r.tag.endswith("row")]
            data_rows = 0
            for r in rows:
                rnum = int(r.attrib.get("r", "1") or "1")
                row_vals = []
                for c in r:
                    t = c.attrib.get("t")
                    v = next((ch.text for ch in c if ch.tag.endswith("v") and ch.text is not None), None)
                    is_txt = next((ch.text for ch in c.iter() if ch.tag.endswith("t") and ch.text is not None), None)
                    val = is_txt if is_txt is not None else (shared[int(v)] if (v is not None and t == "s" and int(v) < len(shared)) else v)
                    if val is not None and str(val).strip() != "":
                        row_vals.append(str(val))
                        bad = has_stub_or_err(val)
                        if bad:
                            issues.append(f"{label}[{sname}] row {rnum}: {bad}")
                if rnum >= 2 and row_vals:
                    data_rows += 1
            if data_rows == 0:
                issues.append(f"{label}[{sname}]: 0 populated data rows")
    return issues

def audit_bytes(label, data, is_micro=False, max_input_rows=0):
    issues = []
    if len(data) <= 0:
        return [f"{label}: 0 bytes"]
    low = label.lower()
    if is_micro:
        return []
    if low.endswith((".xlsx", ".xlsm")):
        return audit_xlsx_bytes(label, data)
    if low.endswith(".csv"):
        rows = [r for r in csv.reader(io.StringIO(data.decode("utf-8", "replace"))) if any(c.strip() for c in r)]
        if len(rows) < 2:
            issues.append(f"{label}: CSV has <2 non-empty rows ({len(rows)})")
        for r_idx, r in enumerate(rows, 1):
            for c in r:
                bad = has_stub_or_err(c)
                if bad:
                    issues.append(f"{label} row {r_idx}: {bad}")
                    break
        return issues[:5]
    if low.endswith((".md", ".txt")):
        txt = data.decode("utf-8", "replace").strip()
        if len(txt) < 200:
            issues.append(f"{label}: text too short ({len(txt)} chars < 200; likely stub)")
        m = STUB_RE.search(txt)
        if m:
            issues.append(f"{label}: contains stub marker {m.group(0)!r}")
        for blk_idx, blk in enumerate(FENCED_JSON_RE.findall(txt), 1):
            try:
                fobj = json.loads(blk)
                issues.extend(_audit_json_obj(f"{label}[fenced-json #{blk_idx}]", fobj))
            except Exception as e:
                issues.append(f"{label}[fenced-json #{blk_idx}]: invalid JSON ({e})")
        issues.extend(_audit_md_tables(label, txt, max_input_rows=max_input_rows))
        return issues
    if low.endswith(".pdf"):
        txt = ""
        try:
            import fitz
            doc = fitz.open(stream=data, filetype="pdf")
            txt = "\n".join(page.get_text() for page in doc)
        except Exception:
            try:
                import pdfplumber
                with pdfplumber.open(io.BytesIO(data)) as pdf:
                    txt = "\n".join((pg.extract_text() or "") for pg in pdf.pages)
            except Exception:
                txt = data.decode("latin1", "ignore")
        if len(txt.strip()) < 150:
            issues.append(f"{label}: PDF extracted text too short ({len(txt.strip())} chars < 150)")
        m = STUB_RE.search(txt)
        if m:
            issues.append(f"{label}: PDF contains stub marker {m.group(0)!r}")
        return issues
    if low.endswith(".docx"):
        txt = ""
        try:
            import docx
            d = docx.Document(io.BytesIO(data))
            txt = "\n".join(par.text for par in d.paragraphs)
        except Exception:
            with zipfile.ZipFile(io.BytesIO(data), "r") as dz:
                if "word/document.xml" in dz.namelist():
                    xml_d = ET.fromstring(dz.read("word/document.xml"))
                    txt = " ".join(el.text or "" for el in xml_d.iter() if el.tag.endswith("t"))
        if len(txt.strip()) < 200:
            issues.append(f"{label}: DOCX text too short ({len(txt.strip())} chars < 200)")
        m = STUB_RE.search(txt)
        if m:
            issues.append(f"{label}: DOCX contains stub marker {m.group(0)!r}")
        return issues
    if low.endswith(".json"):
        try:
            obj = json.loads(data.decode("utf-8", "replace"))
            if not obj:
                issues.append(f"{label}: JSON is empty")
            else:
                issues.extend(_audit_json_obj(label, obj))
        except Exception as e:
            issues.append(f"{label}: invalid JSON ({e})")
        return issues
    if low.endswith(".dxf"):
        txt = data.decode("utf-8", "replace")
        if "ENTITIES" not in txt:
            return [f"{label}: missing ENTITIES section"]
        try:
            import ezdxf
            doc = ezdxf.read(io.StringIO(txt))
            if len(doc.modelspace()) == 0:
                issues.append(f"{label}: DXF modelspace has 0 entities")
        except ImportError:
            pass
        except Exception as e:
            issues.append(f"{label}: DXF parse error ({e})")
        return issues
    if low.endswith(".ifc"):
        txt = data.decode("utf-8", "replace")
        if "ISO-10303-21" not in txt or len(data) < 200:
            issues.append(f"{label}: invalid or empty IFC")
        return issues
    return issues

DUMMY_VAL_RE = re.compile(r"^(?:sample|dummy|test|placeholder)(?:[\s_-]*\d+)?$", re.I)

def norm_hdr(s):
    return re.sub(r"\s+", " ", str(s or "").strip().lower())

def norm_stem(name):
    base = os.path.splitext(os.path.basename(name))[0].lower()
    for tok in ("_template", "-template", "template_", "template-", "template"):
        base = base.replace(tok, "")
    return base.strip("_- ")

def extract_xlsx_table_info(data):
    # Returns {sheet_name: {data_rows: int, row1: [headers]}}
    out = {}
    try:
        import openpyxl
        wb = openpyxl.load_workbook(io.BytesIO(data), data_only=False)
        for sname in wb.sheetnames:
            ws = wb[sname]
            row1 = []
            data_rows = 0
            for r_idx, row in enumerate(ws.iter_rows(values_only=True), 1):
                vals = [str(c).strip() for c in row if c is not None and str(c).strip() != ""]
                if r_idx == 1:
                    row1 = vals
                elif vals:
                    data_rows += 1
            out[sname] = {"data_rows": data_rows, "row1": row1}
        return out
    except ImportError:
        pass
    with zipfile.ZipFile(io.BytesIO(data), "r") as xz:
        wb_xml = ET.fromstring(xz.read("xl/workbook.xml"))
        sheets = [el.attrib.get("name", "?") for el in wb_xml.iter() if el.tag.endswith("sheet")]
        shared = []
        if "xl/sharedStrings.xml" in xz.namelist():
            ss_xml = ET.fromstring(xz.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in si.iter() if t.tag.endswith("t")) for si in ss_xml if si.tag.endswith("si")]
        ws_files = sorted(n for n in xz.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        for sname, wfile in zip(sheets, ws_files):
            w_xml = ET.fromstring(xz.read(wfile))
            row1, data_rows = [], 0
            for r in w_xml.iter():
                if not r.tag.endswith("row"):
                    continue
                rnum = int(r.attrib.get("r", "1") or "1")
                vals = []
                for c in r:
                    t = c.attrib.get("t")
                    v = next((ch.text for ch in c if ch.tag.endswith("v") and ch.text is not None), None)
                    it = next((el.text for el in c.iter() if el.tag.endswith("t") and el.text is not None), None)
                    val = it if it is not None else (shared[int(v)] if (v is not None and t == "s" and int(v) < len(shared)) else v)
                    if val is not None and str(val).strip() != "":
                        vals.append(str(val).strip())
                if rnum == 1:
                    row1 = vals
                elif vals:
                    data_rows += 1
            out[sname] = {"data_rows": data_rows, "row1": row1}
    return out

def check_template_and_synthetic(label, data, template_schemas, max_input_rows, one_row_ok):
    issues = []
    tbl = extract_xlsx_table_info(data)
    non_notes = {k: v for k, v in tbl.items() if k.strip().lower() not in NOTES_SHEETS}
    # Match against discovered workspace templates dynamically
    out_stem = norm_stem(label.split("::")[-1])
    out_sheets_lower = {k.strip().lower() for k in non_notes}
    matched_tpl_path, matched_tpl = None, None
    for tpath, tinfo in (template_schemas or {}).items():
        t_stem = norm_stem(tpath)
        t_sheets_lower = {k.strip().lower() for k in tinfo if k.strip().lower() not in NOTES_SHEETS}
        overlap = len(out_sheets_lower & t_sheets_lower)
        if out_stem == t_stem or (t_sheets_lower and overlap >= max(1, len(t_sheets_lower) // 2)):
            matched_tpl_path, matched_tpl = tpath, tinfo
            break
    if matched_tpl:
        for t_sname, t_sinfo in matched_tpl.items():
            if t_sname.strip().lower() in NOTES_SHEETS:
                continue
            out_match = next((k for k in tbl if k.strip().lower() == t_sname.strip().lower()), None)
            if out_match is None:
                issues.append(f"{label}: missing required template sheet {t_sname!r} (from {os.path.basename(matched_tpl_path)})")
                continue
            t_hdrs = [norm_hdr(h) for h in (t_sinfo.get("head_rows") or [[]])[0] if norm_hdr(h)]
            o_hdrs = {norm_hdr(h) for h in tbl[out_match].get("row1", [])}
            missing_hdrs = [h for h in t_hdrs if h not in o_hdrs]
            if missing_hdrs:
                issues.append(f"{label}[{out_match}]: missing required template column headers {missing_hdrs[:6]}; load {matched_tpl_path} directly")
    # Per-sheet non-empty & anti-1-row synthetic check:
    # When multi-row workspace inputs exist (max_input_rows > 1), flag ANY individual
    # non-notes/non-readme/non-instructions/non-cover sheet with <=1 populated data rows.
    if not one_row_ok and max_input_rows > 1 and non_notes:
        low_row_sheets = [k for k, v in non_notes.items() if v["data_rows"] <= 1]
        if low_row_sheets:
            issues.append(
                f"{label}: sheet(s) {low_row_sheets} have <=1 populated data row(s) while workspace inputs have {max_input_rows} rows; populate ALL required sheets ({len(low_row_sheets)}/{len(non_notes)} under-populated)"
            )
    return issues

import ast, shutil, subprocess, sys, tempfile

SECRET_ENV_PAT = re.compile(r"(?:API_KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", re.I)
PY_WRITE_EXT_RE = re.compile(r"['\"]([^'\"\n]+\.(?:ifc|xlsx|xlsm|csv|json|dxf|pdf|md|txt|zip|out))['\"]", re.I)
TASK_OUT_EXT_RE = re.compile(r"\b(?:IFC4?|\.ifc|\.xlsx|\.csv|\.json|\.dxf|\.pdf|\.zip)\b", re.I)

def _scrubbed_env():
    env = {}
    for k, v in os.environ.items():
        if k in ("GEMINI_API_KEY", "MODEL_API_KEY", "HF_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
            continue
        if SECRET_ENV_PAT.search(k):
            continue
        env[k] = v
    return env

def _snapshot_tree(dirs):
    snap = {}
    for root_dir in dirs:
        if not root_dir or not os.path.isdir(root_dir):
            continue
        for cur, dnames, fnames in os.walk(root_dir):
            dnames[:] = [d for d in dnames if d not in ("__pycache__", ".git", ".venv", "venv")]
            for fn in fnames:
                if fn.endswith(".pyc"):
                    continue
                fp = os.path.abspath(os.path.join(cur, fn))
                try:
                    st = os.stat(fp)
                    snap[fp] = (st.st_size, st.st_mtime_ns)
                except OSError:
                    pass
    return snap

def audit_py_ast(label, code_str):
    issues = []
    if not code_str.strip():
        return [f"{label}: Python file is empty"]
    m_stub = STUB_RE.search(code_str)
    if m_stub:
        issues.append(f"{label}: contains stub marker {m_stub.group(0)!r}")
    try:
        tree = ast.parse(code_str)
    except SyntaxError as e:
        return [f"{label}: SyntaxError at line {e.lineno}: {e.msg}"]
    exec_stmts = 0
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Pass)):
            continue
        exec_stmts += 1
    if exec_stmts == 0:
        issues.append(f"{label}: module has no executable body")
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and node.exc is not None:
            exc_name = getattr(getattr(node.exc, "func", node.exc), "id", "")
            if exc_name == "NotImplementedError":
                issues.append(f"{label}: raises NotImplementedError at line {node.lineno}")
                break
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = list(node.body)
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
                body = body[1:]
            if not body:
                issues.append(f"{label}: function {node.name!r} has empty body")
                continue
            only_stub = all(
                isinstance(st, ast.Pass)
                or (isinstance(st, ast.Expr) and isinstance(getattr(st, "value", None), ast.Constant) and st.value.value is Ellipsis)
                or (isinstance(st, ast.Return) and (st.value is None or (isinstance(st.value, ast.Constant) and st.value.value is None)))
                for st in body
            )
            if only_stub:
                issues.append(f"{label}: function {node.name!r} is a pass/stub implementation")
    return issues[:5]

def _guess_argv1_ext(task_hint, code_str):
    for m in re.finditer(r"\.(ifc|xlsx|xlsm|csv|json|dxf|pdf|zip|txt|md)\b", (task_hint or "") + "\n" + (code_str or ""), re.I):
        ext = "." + m.group(1).lower()
        if ext != ".py":
            return ext
    return ".out"

def _expected_secondary_outputs(hit, code_str, task_hint, run_cwd):
    candidates = []
    hit_abs = os.path.abspath(hit)
    for raw in PY_WRITE_EXT_RE.findall(code_str or ""):
        low = raw.lower()
        if low.startswith("/tmp/") or low.endswith(".py"):
            continue
        p = raw if os.path.isabs(raw) else os.path.abspath(os.path.join(run_cwd, raw))
        if os.path.abspath(p) != hit_abs and p not in candidates:
            candidates.append(p)
    return candidates

def audit_py_deliverable(label, hit, code_str, task_hint="", template_schemas=None, max_input_rows=0, one_row_ok=False):
    issues = audit_py_ast(label, code_str)
    if issues:
        return issues
    script_dir = os.path.dirname(os.path.abspath(hit))
    run_cwd = os.path.dirname(script_dir) if os.path.basename(script_dir) in ("output", "submission") else script_dir
    env = _scrubbed_env()
    expects_argv1 = bool(re.search(r"sys\.argv\s*\[\s*1\s*\]|argparse", task_hint or ""))
    if expects_argv1:
        ext = _guess_argv1_ext(task_hint, code_str)
        with tempfile.TemporaryDirectory() as td:
            out_arg = os.path.join(td, f"gate_check_output{ext}")
            try:
                proc = subprocess.run(
                    [sys.executable, os.path.abspath(hit), out_arg],
                    cwd=run_cwd,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            except subprocess.TimeoutExpired:
                return [f"{label}: timed out (>30s) when executed with sys.argv[1]"]
            except Exception as e:
                return [f"{label}: execution failed ({e})"]
            if proc.returncode != 0 or "Traceback (most recent call last):" in (proc.stderr or ""):
                err_tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-500:]
                return [f"{label}: failed with exit={proc.returncode} on sys.argv[1] test: {err_tail}"]
            if not os.path.isfile(out_arg) or os.path.getsize(out_arg) <= 0:
                return [f"{label}: exited 0 but did NOT write non-empty output to sys.argv[1] ({out_arg}); parse sys.argv[1] cleanly instead of hardcoding output path"]
            out_bytes = open(out_arg, "rb").read()
            b_issues = audit_bytes(f"{os.path.basename(hit)}->argv[1]{ext}", out_bytes, is_micro=False, max_input_rows=max_input_rows)
            if ext in (".xlsx", ".xlsm"):
                b_issues.extend(check_template_and_synthetic(f"{os.path.basename(hit)}->argv[1]{ext}", out_bytes, template_schemas, max_input_rows, one_row_ok))
            return b_issues[:5]

    watch_dirs = list({script_dir, os.path.join(run_cwd, "output"), run_cwd})
    before = _snapshot_tree(watch_dirs)
    try:
        proc = subprocess.run(
            [sys.executable, os.path.abspath(hit)],
            cwd=run_cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return [f"{label}: timed out (>30s) during sandboxed verification run"]
    except Exception as e:
        return [f"{label}: execution failed ({e})"]
    if proc.returncode != 0 or "Traceback (most recent call last):" in (proc.stderr or ""):
        err_tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-500:]
        return [f"{label}: runtime failure (exit={proc.returncode}): {err_tail}"]
    after = _snapshot_tree(watch_dirs)
    hit_abs = os.path.abspath(hit)
    changed = [fp for fp, st in after.items() if fp != hit_abs and st != before.get(fp)]
    expected_sec = _expected_secondary_outputs(hit, code_str, task_hint, run_cwd)
    if expected_sec and not changed:
        missing_sec = [p for p in expected_sec if not os.path.isfile(p) or os.path.getsize(p) <= 0]
        if missing_sec:
            return [f"{label}: exited 0 without producing expected secondary output(s): {missing_sec[:3]}"]
    audit_targets = list(dict.fromkeys(changed + [p for p in expected_sec if os.path.isfile(p)]))
    for fp in audit_targets:
        if os.path.getsize(fp) <= 0:
            issues.append(f"{label}: produced empty secondary output {fp}")
            continue
        fbytes = open(fp, "rb").read()
        issues.extend(audit_bytes(f"{os.path.basename(hit)}->{os.path.basename(fp)}", fbytes, is_micro=False, max_input_rows=max_input_rows))
        if fp.lower().endswith((".xlsx", ".xlsm")):
            issues.extend(check_template_and_synthetic(f"{os.path.basename(hit)}->{os.path.basename(fp)}", fbytes, template_schemas, max_input_rows, one_row_ok))
    return issues[:5]

def run_audit(paths, is_micro=False, template_schemas=None, max_input_rows=0, one_row_ok=False, task_hint=""):
    missing, invalid, ok = [], [], []
    for p in paths:
        candidates = [p]
        if p.startswith("/filesystem/"):
            candidates.append("/workspace/" + p[len("/filesystem/"):])
        hit = next((c for c in candidates if os.path.exists(c)), None)
        if not hit:
            missing.append(p)
            continue
        sz = os.path.getsize(hit)
        if sz <= 0:
            invalid.append(f"{hit} (0 bytes)")
            continue
        if hit.endswith(".zip"):
            try:
                with zipfile.ZipFile(hit, "r") as zf:
                    names = [n for n in zf.namelist() if not n.endswith("/")]
                    if not names or zf.testzip() is not None:
                        invalid.append(f"{hit} (empty or corrupt zip)")
                        continue
                    zip_issues = []
                    for n in names:
                        mbytes = zf.read(n)
                        zip_issues.extend(audit_bytes(f"{os.path.basename(hit)}::{n}", mbytes, is_micro=False, max_input_rows=max_input_rows))
                        if not is_micro and n.lower().endswith((".xlsx", ".xlsm")):
                            zip_issues.extend(check_template_and_synthetic(f"{os.path.basename(hit)}::{n}", mbytes, template_schemas, max_input_rows, one_row_ok))
                    if zip_issues:
                        invalid.extend(zip_issues[:6])
                        continue
                    ok.append(f"{hit} ({sz} bytes, {len(names)} verified files)")
            except Exception as e:
                invalid.append(f"{hit} (zip error: {e})")
        elif hit.endswith(".py") and not is_micro and not (hit.startswith("/tmp/") and "/output/" not in hit and "/submission/" not in hit):
            code_str = open(hit, "r", encoding="utf-8", errors="replace").read()
            file_issues = audit_py_deliverable(
                hit, hit, code_str,
                task_hint=task_hint,
                template_schemas=template_schemas,
                max_input_rows=max_input_rows,
                one_row_ok=one_row_ok,
            )
            if file_issues:
                invalid.extend(file_issues[:6])
            else:
                ok.append(f"{hit} ({sz} bytes, sandboxed .py verified)")
        else:
            with open(hit, "rb") as fh:
                fbytes = fh.read()
            file_issues = audit_bytes(hit, fbytes, is_micro=is_micro, max_input_rows=max_input_rows)
            if not is_micro and hit.lower().endswith((".xlsx", ".xlsm")):
                file_issues.extend(check_template_and_synthetic(hit, fbytes, template_schemas, max_input_rows, one_row_ok))
            if file_issues:
                invalid.extend(file_issues[:6])
            else:
                ok.append(f"{hit} ({sz} bytes, content verified)")
    return {"ok": ok, "missing": missing, "invalid": invalid}
"""

def visible(text: str) -> str:
  """Strips `<think>...</think>` reasoning blocks from `text`.

  Args:
    text: Assistant response content string.

  Returns:
    The trimmed response text with inline `<think>` blocks removed.
  """
  return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()


def extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
  """Extracts non-null extra fields from a streamed SDK object `part`.

  The OpenAI SDK stores undeclared provider fields in `part.model_extra`.

  Args:
    part: Streamed Pydantic model object (delta, tool call, or function).
    known: Set of standard field names to exclude.

  Returns:
    Dictionary of extra fields not in `known` whose values are not `None`.
  """
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def merged(old: Any, new: Any, key: str = "") -> Any:
  """Merges a single delta's extra field value `new` into `old`.

  Merges dictionaries key-by-key, concatenates lists, and replaces scalars.
  Delegates `thinking_blocks` lists to `thinking_blocks()`.

  Args:
    old: Accumulated field value so far.
    new: Incoming delta field value.
    key: Field name being merged.

  Returns:
    The merged field value.
  """
  if key == "thinking_blocks" and isinstance(new, list):
    return thinking_blocks(old if isinstance(old, list) else [], new)
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: merged(old.get(k), v, k) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def thinking_blocks(
    blocks: list[dict[str, Any]], new: list[Any]
) -> list[dict[str, Any]]:
  """Accumulates streamed Claude `thinking_blocks` deltas.

  Joins consecutive deltas into the current block until a `signature` closes it;
  redacted blocks (containing `data`) arrive whole and are kept separate.

  Args:
    blocks: Existing list of accumulated thinking blocks.
    new: New list of thinking block deltas from the stream chunk.

  Returns:
    Updated list of thinking block dictionaries.
  """
  out = [dict(b) for b in blocks]
  for b in new:
    if not isinstance(b, dict):
      continue
    last = out[-1] if out else None
    if (
        last is None
        or last.get("signature")
        or last.get("data")
        or b.get("data")
        or last.get("type") != b.get("type")
    ):
      out.append(dict(b))
      continue
    last["thinking"] = (last.get("thinking") or "") + (b.get("thinking") or "")
    if b.get("signature"):
      last["signature"] = b["signature"]
  return out


def signed(block: Any) -> bool:
  """Returns whether `block` has a `signature` or redacted `data` field.

  Args:
    block: Candidate thinking block dictionary.

  Returns:
    `True` if Claude will accept `block` in a subsequent turn, else `False`.
  """
  return isinstance(block, dict) and bool(
      block.get("signature") or block.get("data")
  )


def drop_thinking(
    message: dict[str, Any], unless: Any = lambda block: False
) -> dict[str, Any]:
  """Filters `thinking_blocks` in `message`, keeping blocks matching `unless`.

  Args:
    message: Assistant message dictionary to modify in place.
    unless: Predicate `unless(block)` returning `True` for blocks to keep.

  Returns:
    The modified `message` dictionary.
  """
  if isinstance(message.get("thinking_blocks"), list):
    message["thinking_blocks"] = [
        b for b in message["thinking_blocks"] if unless(b)
    ]
  fields = message.get("provider_specific_fields")
  if isinstance(fields, dict) and isinstance(
      fields.get("thinking_blocks"), list
  ):
    message["provider_specific_fields"] = {
        **fields,
        "thinking_blocks": [b for b in fields["thinking_blocks"] if unless(b)],
    }
  return message


def marked(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Returns the messages a Chat Completions call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control` (2 of Claude's 4 cache breakpoints), so every turn reads the
  conversation so far from the cache instead of paying for all of it again.
  The stored conversation stays as it is.

  Args:
    messages: The conversation so far.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  clean = [{k: v for k, v in m.items() if k != "_pinned"} for m in messages]
  if not CACHE_MARK:
    return clean
  messages = clean
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Converts Chat Completions messages into Responses API input items.

  Assistant turns produced by the Responses API are replayed using their saved
  output items (including encrypted reasoning). Each function call takes its id
  and name from the turn's stored tool call, and its arguments as
  `parse_arguments` rewrote them.

  Args:
    messages: Conversation messages in Chat Completions format.

  Returns:
    The `input` list for a Responses API call.
  """
  items = []
  for m in messages:
    if m["role"] == "tool":
      items.append({
          "type": "function_call_output",
          "call_id": m["tool_call_id"],
          "output": m["content"],
      })
    elif m["role"] != "assistant":
      items.append({"role": m["role"], "content": m["content"]})
    elif "output_items" in m:
      calls = iter(m.get("tool_calls") or [])
      for item in m["output_items"]:
        call = None
        if item.get("type") == "function_call":
          call = next(calls, None)
        if call:
          item = {
              **item,
              "call_id": call["id"],
              "name": call["function"]["name"],
              "arguments": call["function"]["arguments"],
          }
        items.append(item)
    else:
      if m.get("content"):
        items.append({"role": "assistant", "content": m["content"]})
      items += [
          {
              "type": "function_call",
              "call_id": c["id"],
              "name": c["function"]["name"],
              "arguments": c["function"]["arguments"],
          }
          for c in m.get("tool_calls") or []
      ]
  return items


def chat_usage(usage: Any) -> Any:
  """Returns Responses API `usage` in the shape `record` and `report` read.

  Args:
    usage: A Responses API usage object, or None.

  Returns:
    An object with `prompt_tokens`, `completion_tokens` and
    `prompt_tokens_details.cached_tokens`, as Chat Completions reports them, or
    None.
  """
  if usage is None:
    return None
  details = getattr(usage, "input_tokens_details", None)
  return types.SimpleNamespace(
      prompt_tokens=usage.input_tokens or 0,
      completion_tokens=usage.output_tokens or 0,
      prompt_tokens_details=types.SimpleNamespace(
          cached_tokens=getattr(details, "cached_tokens", 0) or 0
      ),
  )


class MCPServer(taskbridge.MCPClient):
  """Client wrapper for a single task MCP server and its discovered tools."""

  def __init__(self, session: taskbridge.Session, spec: dict[str, Any]):
    super().__init__(session, spec["url"], client="custom-harness")
    self.name = spec["name"]
    self.tools: list[dict[str, Any]] = []

  async def start(self) -> None:
    """Initializes the MCP session and fetches the server's tool list."""
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name: str, arguments: dict[str, Any]) -> str:
    """Calls tool `name` on the MCP server and formats the result as text.

    Args:
      name: Unprefixed MCP tool name on this server.
      arguments: Tool input arguments dictionary.

    Returns:
      Formatted text output (prefixed with `error: ` if `isError` is set).
    """
    result = await self.call_tool(name, arguments)
    parts = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[:TOOL_RESULT_CHARS])
      elif kind == "resource_link":  # its uri, name and mimeType
        parts.append(json.dumps(item)[:TOOL_RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


class Reply:
  """Accumulates a streamed chat-completion response and its tool calls."""

  def __init__(self):
    self.text, self.reasoning, self.calls, self.usage, self.finish = (
        "",
        "",
        {},
        None,
        None,
    )
    self.extra = {}  # fields beyond DELTA_FIELDS, sent back with the message
    self._by_index, self._by_id, self._last = {}, {}, None

  def add_call(self, part: Any) -> None:
    """Adds one streamed tool-call delta to the accumulated calls.

    Groups deltas by `index`, or by `id` when an endpoint omits or reuses
    `index`. Deltas with neither continue the most recent call unless
    `_another_call` detects a new call boundary. Preserves provider-specific
    extra fields on both the call and its `function`.

    Args:
      part: Streamed tool-call delta object from a completion chunk.
    """
    index, call_id = (
        getattr(part, "index", None),
        getattr(part, "id", None) or "",
    )
    function = getattr(part, "function", None)
    name = (getattr(function, "name", None) or "") if function else ""
    key = self._by_index.get(index) if index is not None else None
    if (
        key is not None
        and call_id
        and self.calls[key]["id"] not in ("", call_id)
    ):
      key = None
    if (
        key is not None
        and not call_id
        and name
        and self._another_call(self.calls[key], name)
    ):
      key = None
    if key is None and call_id:
      key = self._by_id.get(call_id)
    if (
        key is None
        and index is None
        and not call_id
        and self._last is not None
        and not (name and self._another_call(self.calls[self._last], name))
    ):
      key = self._last
    if key is None:
      key = len(self.calls)
      self.calls[key] = {
          "id": "",
          "name": "",
          "arguments": "",
          "extra": {},
          "function_extra": {},
      }
    if index is not None:
      self._by_index[index] = key
    if call_id:
      self._by_id[call_id] = key
    call = self.calls[key]
    call["id"] = call["id"] or call_id
    call["name"] = call["name"] or name
    call["arguments"] += (
        (getattr(function, "arguments", None) or "") if function else ""
    )
    call["extra"] = merged(call["extra"], extra_fields(part, CALL_FIELDS))
    if function:
      call["function_extra"] = merged(
          call["function_extra"], extra_fields(function, FUNCTION_FIELDS)
      )
    self._last = key

  @staticmethod
  def _another_call(call: dict[str, Any], name: str) -> bool:
    """Checks whether a nameless-ID delta for `name` starts a new tool call.

    Returns `True` when `call` already has a function name and either `name`
    differs or `call["arguments"]` is already a complete JSON object.

    Args:
      call: Currently accumulating tool-call dictionary.
      name: Function name on the incoming delta.

    Returns:
      `True` if the delta begins a separate tool call, else `False`.
    """
    if not call["name"]:
      return False
    if name != call["name"]:
      return True
    try:
      return isinstance(json.loads(call["arguments"]), dict)
    except ValueError:
      return False

  def message(self) -> dict[str, Any]:
    """Builds the assistant message dict for the conversation history.

    Preserves provider-specific fields while stripping unsigned thinking blocks
    that Claude would reject.

    Returns:
      The formatted assistant message dictionary.
    """
    message = {**self.extra, "role": "assistant", "content": self.text or None}
    if self.calls:
      message["tool_calls"] = [
          {
              **c["extra"],
              "id": c["id"],
              "type": "function",
              "function": {
                  **c["function_extra"],
                  "name": c["name"],
                  "arguments": c["arguments"],
              },
          }
          for c in self.calls.values()
      ]
    if self.reasoning:
      message["reasoning_content"] = self.reasoning
    return drop_thinking(message, unless=signed)


class OutOfTime(Exception):  # pylint: disable=g-bad-exception-name
  """Raised when retrying a failed model call would exceed the time budget."""


class CutOff(asyncio.TimeoutError):  # pylint: disable=g-bad-exception-name
  """Raised when a streamed reply is cut off by its per-call deadline."""


class StreamBadRequest(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream reports a non-retryable bad request error.

  OpenAI streams report errors via `type` and `code` strings (such as
  `invalid_request_error` or `context_length_exceeded`) instead of an HTTP 400
  status. Treating them as 400-equivalent allows `remedy()` to adjust the
  request rather than retrying it unchanged.
  """


# `type` or `code` values of an in-stream error that mark a bad request
BAD_REQUEST = frozenset({
    "invalid_request_error",
    "context_length_exceeded",
    "invalid_value",
    "invalid_prompt",
})


def stream_error(error: Any) -> openai.OpenAIError:
  """Classifies an in-stream error object as a bad request or a truncated stream.

  Args:
    error: Error object or dict reported inside an SSE stream.

  Returns:
    `StreamBadRequest` if the error type, code, or message indicates an invalid
    request or context overflow; otherwise `StreamCut` so the call is retried.
  """
  def field(name: str) -> Any:
    if isinstance(error, dict):
      return error.get(name)
    return getattr(error, name, None)

  message = str(field("message") or "")
  named = {field("type"), field("code")} & BAD_REQUEST
  if named or CONTEXT_FULL.search(message):
    return StreamBadRequest(message)
  return StreamCut(f"the stream reported an error: {message}")


class StreamCut(openai.OpenAIError):  # pylint: disable=g-bad-exception-name
  """Raised when an SSE stream ends before reporting a finish reason.

  Indicates a dropped connection, proxy timeout, or transient in-stream error.
  The partial response is discarded and the call is retried.
  """


class Agent:
  """Manages the conversation, tool execution, and context compaction loop."""

  def __init__(self, session: taskbridge.Session):
    self.session = session
    self.tools = list(TOOLS)
    self.mcp: dict[str, tuple[MCPServer, dict[str, Any]]] = {}
    self.messages: list[dict[str, Any]] = []
    self.prompt_tokens = 0
    # Each call asks for output_limit(): output_ceiling (MAX_OUTPUT_TOKENS,
    # lowered by shrink_output when the endpoint refuses that many), or less
    # when the context window has less room beside the prompt.
    self.output_ceiling = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
    self.context_window: int | None = None  # learned from a context-full error
    self.max_output = self.output_ceiling  # the limit the last call asked for
    # max_tokens once an endpoint refuses this one
    self.token_limit = "max_completion_tokens"
    # empty once an endpoint refuses it
    self.effort = {"reasoning_effort": EFFORT}
    # whether calls go to the Responses API rather than Chat Completions
    self.responses = MODEL.lower().startswith(RESPONSES_MODELS)
    self.finish_margin = FINISH_MARGIN_SEC
    self.required_deliverables: list[str] = []
    self.read_task_md: bool = False
    self.template_schemas: dict[str, Any] = {}
    self.max_input_rows: int = 0
    self.workspace_input_count: int = 0
    self.input_files_read: int = 0
    self.workspace_input_dirs: list[str] = []
    self.touched_input_dirs: set[str] = set()
    self.comm_mcp_channels: set[str] = set()
    self.queried_comm_channels: set[str] = set()
    self.coverage_blocks: int = 0
    self.script_touched_dirs: dict[str, set[str]] = {}
    self.one_row_ok: bool = False
    self.turn0_preloaded: bool = False
    self.task_contract_excerpt: str = ""
    self.task_hint_text: str = (session.instruction or "")[:4000]
    self.created_files: list[str] = []
    self.stage: str = "1_DISCOVERY"
    self.recent_bash: list[str] = []
    self.progress_writes: int = 0
    self.window_turns: int = 0
    self.window_progress: int = 0
    self.window_heredocs: int = 0
    self.failed_imports: list[str] = []
    self.write_signatures: dict[str, set[str]] = {}
    self.py_append_counts: dict[str, int] = {}
    self.requests: int = 0
    self.gate_blocks: int = 0
    self.last_gate_report: str = ""
    self.pinned_message_idx: int | None = None
    self.pacer = RatePacer(TARGET_MIN_INTERVAL_SEC, MAX_TPM_BUDGET)
    self.turn_503_retries: int = 0
    self.turn_429_retries: int = 0
    self.turn_compactions: int = 0
    self.turn_gate_triggers: int = 0
    self.turn_stagnation_nudges: int = 0
    self.turn_failed_imports_blocked: int = 0
    self.quota_exhausted_rpd: bool = False
    self.telemetry_records: list[dict[str, Any]] = []
    if IS_GEMMA:
      self.effort = {}


  def register_deliverables(self, text: str) -> None:
    """Scans task instructions or task.md text for required deliverable paths."""
    for p in extract_deliverable_paths(text, self.session.workdir):
      if p not in self.required_deliverables:
        self.required_deliverables.append(p)
    # Also resolve /filesystem/... vs /workspace/... alias if taskdir uses /workspace
    if not self.task_contract_excerpt and "deliverable" in (text or "").lower():
      self.task_contract_excerpt = re.sub(r"\s+", " ", text.strip())[:500]

  def record_file_touch(self, path: str, genuine_progress: bool = True) -> None:
    resolved = self.path(path)
    if resolved not in self.created_files:
      self.created_files.append(resolved)
    output_real = genuine_progress and is_output_grounded_path(resolved, self.required_deliverables)
    if output_real:
      self.progress_writes += 1
      self.window_progress += 1
      self.window_turns = 0
      self.window_heredocs = 0
    if any(p in resolved for p in ("/output/", "submission", "solution", ".ifc")):
      self.stage = "4_PACKAGING"
    elif resolved.endswith(".py") and self.stage in ("1_DISCOVERY", "2_EXTRACTION"):
      self.stage = "3_CALCULATION"

  def record_failed_imports(self, output: str) -> list[str]:
    """Records any newly discovered unavailable modules/tools from output."""
    newly: list[str] = []
    for item in extract_failed_imports(output):
      if item not in self.failed_imports:
        self.failed_imports.append(item)
        newly.append(item)
    return newly

  def reset_window(self) -> None:
    self.window_turns = 0
    self.window_progress = 0
    self.window_heredocs = 0

  def render_pinned_state(self) -> str:
    """Builds compact pinned engineering state that survives all compactions."""
    req = ", ".join(self.required_deliverables) if self.required_deliverables else "check task.md"
    created = ", ".join(self.created_files[-8:]) if self.created_files else "none yet"
    lines = [
        "[PINNED ENGINEERING STATE - DO NOT DROP]",
        f"Stage: {self.stage}",
        f"Required deliverables: {req}",
        f"Created/modified files: {created}",
    ]
    if self.failed_imports:
      lines.append(
          "Unavailable modules/tools (DO NOT RETRY): "
          + ", ".join(self.failed_imports[-10:])
      )
    if self.task_contract_excerpt:
      lines.append(f"Contract excerpt: {self.task_contract_excerpt}")
    if self.last_gate_report:
      lines.append(f"Last deliverable check: {self.last_gate_report}")
    return "\n".join(lines)

  def sync_pinned_message(self) -> None:
    """Preserves prefix-cache stability; pinned state is refreshed on compaction/gate."""
    return

  def is_micro_task(self) -> bool:
    """Returns True for tiny kit-check smoke/MCP tasks exempt from deep content gates."""
    inst = (self.session.instruction or "").lower()
    if "do not create any other files" in inst:
      return True
    if self.required_deliverables and all(
        d in ("/app/hello.txt", "/app/mcp.txt") for d in self.required_deliverables
    ):
      return True
    return False

  def _dir_matches_text(self, dir_path: str, text: str) -> bool:
    if not text or not dir_path:
      return False
    wd = (self.session.workdir or "").rstrip("/")
    rel = posixpath.relpath(dir_path, wd) if wd and dir_path.startswith(wd + "/") else dir_path
    variants = [dir_path, rel]
    if dir_path.startswith("/filesystem/"):
      variants.append("/workspace/" + dir_path[len("/filesystem/"):])
    leaf = posixpath.basename(dir_path.rstrip("/"))
    if leaf and len(leaf) >= 4:
      variants.append(f"/{leaf}/")
    return any(v and v in text for v in variants)

  def mark_dir_coverage(self, text: str) -> None:
    if not text or not self.workspace_input_dirs:
      return
    for d in self.workspace_input_dirs:
      if d not in self.touched_input_dirs and self._dir_matches_text(d, text):
        self.touched_input_dirs.add(d)

  def mark_mcp_channel(self, tool_name: str, args_text: str = "") -> None:
    low = (tool_name or "").lower()
    for ch in self.comm_mcp_channels:
      if ch in low:
        self.queried_comm_channels.add(ch)
    if args_text:
      self.mark_dir_coverage(args_text)

  def missing_coverage_summary(self) -> str | None:
    if self.is_micro_task():
      return None
    uncovered_dirs = (
        [d for d in self.workspace_input_dirs if d not in self.touched_input_dirs]
        if len(self.workspace_input_dirs) >= 3
        else []
    )
    uncovered_mcp = sorted(self.comm_mcp_channels - self.queried_comm_channels)
    if not uncovered_dirs and not uncovered_mcp:
      return None
    notes = []
    if uncovered_dirs:
      notes.append(f"uninspected workspace directories ({len(uncovered_dirs)}/{len(self.workspace_input_dirs)}): {uncovered_dirs[:8]}")
    if uncovered_mcp:
      notes.append(f"unqueried communication/record MCP channels: {uncovered_mcp}")
    return "; ".join(notes)

  async def run_turn0_recon(self) -> str:
    """Runs deterministic Turn-0 workspace & template schema preload."""
    if self.is_micro_task():
      return ""
    py_cmd = "python3 - <<'PY'\n" + TURN0_RECON_SCRIPT.strip() + "\nPY"
    try:
      res = await self.session.exec(py_cmd, timeout_sec=30)
    except taskbridge.TaskError as exc:
      await self.session.log(f"turn0: recon failed ({exc})")
      return ""
    lines = (res.get("output") or "").strip().splitlines()
    if not lines:
      return ""
    try:
      info = json.loads(lines[-1])
    except Exception:
      return ""
    self.template_schemas = info.get("template_schemas") or {}
    self.max_input_rows = int(info.get("max_input_rows") or 0)
    self.workspace_input_count = int(info.get("input_files_count") or 0)
    self.workspace_input_dirs = list(info.get("input_dirs") or [])[:24]
    task_text = info.get("task_md_text") or ""
    if task_text:
      self.read_task_md = True
      self.task_hint_text = ((self.session.instruction or "")[:2000] + "\n" + task_text[:4000]).strip()
      self.register_deliverables(task_text)
      low_t = task_text.lower()
      self.one_row_ok = any(p in low_t for p in ("single summary row", "one-row summary", "1-row summary"))
    if not task_text and not info.get("schema_lines") and self.workspace_input_count <= 2:
      return ""
    self.turn0_preloaded = True
    await self.session.log(
        f"turn0: preloaded task_md={bool(task_text)} files={info.get('tree_count', 0)} "
        f"dirs={len(self.workspace_input_dirs)} templates={len(self.template_schemas)} "
        f"max_input_rows={self.max_input_rows} comm_mcp={sorted(self.comm_mcp_channels)}"
    )
    parts = ["[TURN-0 WORKSPACE GROUNDING BRIEF (AUTO-PRELOADED)]"]
    dir_txt = "\n".join(info.get("dir_summary") or [])
    comm_txt = ", ".join(sorted(self.comm_mcp_channels))
    if TURN0_PRELOAD_MAX_CHARS > 0:
      cap = TURN0_PRELOAD_MAX_CHARS
      schema_txt = "\n".join(info.get("schema_lines") or [])[: max(800, cap // 3)]
      dir_cap = dir_txt[: max(400, cap // 5)]
      tree_txt = "\n".join((info.get("tree_lines") or [])[:45])[: max(400, cap // 5)]
      rem = max(600, cap - len(schema_txt) - len(dir_cap) - len(tree_txt) - 280)
      if task_text:
        if len(task_text) > rem:
          h = rem * 2 // 3
          t_excerpt = task_text[:h] + "\n[... truncated for compact budget ...]\n" + task_text[-(rem - h):]
        else:
          t_excerpt = task_text
        parts.append(f"## Task Summary ({info.get('task_md_path')})\n{t_excerpt}")
      if dir_cap:
        parts.append("## Workspace Directory Map (ALL depths)\n" + dir_cap)
      if comm_txt:
        parts.append(f"## Active Communication/Record MCP Channels\n{comm_txt} (use mcp_find / mcp_call)")
      if tree_txt:
        parts.append("## Workspace Files (sample)\n" + tree_txt)
      if schema_txt:
        parts.append("## Template & Input Schemas\n" + schema_txt)
      brief = "\n\n".join(parts)
      if len(brief) > cap:
        brief = brief[: cap - 24] + "\n[... brief capped ...]"
      return brief
    if task_text:
      parts.append(f"## Full task.md ({info.get('task_md_path')})\n{task_text}")
    if dir_txt:
      parts.append("## Workspace Directory Map (ALL depths)\n" + dir_txt)
    if comm_txt:
      parts.append(f"## Active Communication/Record MCP Channels\n{comm_txt} (inspect via mcp_find / mcp_call)")
    if info.get("tree_lines"):
      parts.append("## Workspace Files\n" + "\n".join(info["tree_lines"]))
    if info.get("schema_lines"):
      parts.append("## Template & Input Table Schemas (Exact Sheet Names & Headers)\n" + "\n".join(info["schema_lines"]))
    return "\n\n".join(parts)

  async def verify_deliverables(self) -> tuple[bool, str]:
    """Runs deep content-aware audit on required deliverables and zip members."""
    if not self.required_deliverables:
      return True, "no explicit file deliverable path detected"
    is_micro = self.is_micro_task()
    audit_paths = list(self.required_deliverables)
    for cf in self.created_files:
      if cf.startswith("/tmp/") and "/output/" not in cf and "/submission/" not in cf:
        continue
      if ("/output/" in cf or "/submission/" in cf or "/app/files/" in cf) and cf not in audit_paths and not cf.endswith(".json"):
        if cf.endswith(".py") and not any(d.endswith(".py") for d in self.required_deliverables):
          continue
        audit_paths.append(cf)
    py_check = (
        "python3 - <<'PY'\n"
        + CONTENT_AUDIT_SCRIPT.strip()
        + "\n"
        + f"print(json.dumps(run_audit({json.dumps(audit_paths)}, is_micro={is_micro!r}, template_schemas={repr(self.template_schemas)}, max_input_rows={self.max_input_rows}, one_row_ok={self.one_row_ok!r}, task_hint={json.dumps(self.task_hint_text)})))\n"
        + "PY"
    )
    res = await self.session.exec(py_check, timeout_sec=45)
    raw = (res.get("output") or "").strip().splitlines()
    try:
      info = json.loads(raw[-1]) if raw else {}
    except Exception:
      return False, f"deliverable check error: {res.get('output', '')[:240]}"
    missing = info.get("missing") or []
    invalid = info.get("invalid") or []
    ok = info.get("ok") or []
    if ok and missing and all("/filesystem/filesystem/" in m for m in missing):
      missing = []
    if not is_micro and self.workspace_input_count >= 3 and self.input_files_read == 0:
      invalid.append("no workspace input files were opened/read by any script or read_file call; compute values from real inputs on disk")
    passed = (not missing) and (not invalid)
    summary = f"ok={ok}; missing={missing}; invalid={invalid}"
    self.last_gate_report = summary
    return passed, summary

  async def emit_telemetry(self, reply: Reply | None, latency_ms: float, tool_names: list[str]) -> None:
    """Logs one secret-free JSONL telemetry record for writeup plots."""
    usage = reply.usage if reply else None
    p_tok = getattr(usage, "prompt_tokens", 0) or 0
    o_tok = getattr(usage, "completion_tokens", 0) or 0
    cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
    thought = getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", 0) or 0
    rec = {
        "turn": self.requests,
        "phase": self.stage,
        "latency_ms": round(latency_ms, 1),
        "prompt_tokens": p_tok,
        "cached_tokens": cached,
        "output_tokens": o_tok,
        "thought_tokens": thought,
        "tool_names": tool_names,
        "retry_503": self.turn_503_retries,
        "retry_429": self.turn_429_retries,
        "compaction": self.turn_compactions,
        "deliverable_gate": self.turn_gate_triggers,
        "stagnation_nudge": self.turn_stagnation_nudges,
        "failed_import_blocked": self.turn_failed_imports_blocked,
        "quota_exhausted_rpd": self.quota_exhausted_rpd,
    }
    self.telemetry_records.append(rec)
    await self.session.log("TELEMETRY_JSONL: " + json.dumps(rec, separators=(",", ":")))
    self.turn_503_retries = 0
    self.turn_429_retries = 0
    self.turn_compactions = 0
    self.turn_gate_triggers = 0
    self.turn_stagnation_nudges = 0
    self.turn_failed_imports_blocked = 0

  async def run(self) -> str:
    """Runs the agent tool-calling loop until the task is complete.

    Returns:
      The final summary message produced by the agent.
    """
    mcp = await self.connect_mcp()
    left = self.session.time_left()
    # time kept for the final summary: FINISH_MARGIN_SEC, or a quarter of a
    # short task's time
    self.finish_margin = (
        FINISH_MARGIN_SEC
        if left is None
        else min(FINISH_MARGIN_SEC, max(left, 0) / 4)
    )
    self.register_deliverables(self.session.instruction)
    turn0_brief = await self.run_turn0_recon()
    initial_user = self.session.instruction + ("\n\n" + turn0_brief if turn0_brief else "")
    self.messages = [
        {
            "role": "system",
            "content": SYSTEM.format(
                workdir=self.session.workdir,
                mcp=mcp,
                minutes=int(left / 60) if left else "unlimited",
            ),
        },
        {"role": "user", "content": initial_user},
    ]
    # head: the text of an answer cut off at the output limit
    nudges, head = 0, ""
    while True:
      left = self.session.time_left()
      if left is not None and left < self.finish_margin:
        return await self.finish("Time is almost up.")
      if MAX_REQUESTS > 0 and self.requests >= MAX_REQUESTS:
        await self.session.log(f"cap: reached local MAX_REQUESTS={MAX_REQUESTS}")
        return await self.finish(f"Reached local MAX_REQUESTS={MAX_REQUESTS} cap.")
      self.requests += 1
      _t0 = time.monotonic()
      try:
        reply = await self.complete(head=head)
      except OutOfTime:
        return await self.finish(
            "Time is almost up, and the model is not answering."
        )
      # what it streamed is the answer if the summary call fails too
      except CutOff:
        return await self.finish("Time is almost up.")
      _lat_ms = (time.monotonic() - _t0) * 1000.0
      arguments = [parse_arguments(call) for call in reply.calls.values()]
      if reply.text or reply.calls:
        # A turn with neither (its output went to hidden reasoning, or a content
        # filter stopped it) is not sent back: endpoints refuse an assistant
        # message with null content and no tool calls.
        self.messages.append(reply.message())
      text = visible(head + reply.text)
      if text:
        self.session.final_message = text
      if not reply.calls:
        await self.emit_telemetry(reply, _lat_ms, [])
        if visible(reply.text) and reply.finish == "length":
          # cut off at the output limit: ask for the rest, and reset the
          # empty-turn count
          nudges, head = 0, head + reply.text
          self.messages.append({
              "role": "user",
              "content": (
                  f"Your reply was cut off at the {self.max_output}-token"
                  " output limit. Continue where it stopped, and put long"
                  " content in files with write_file rather than in a reply."
              ),
          })
          continue
        if not text:
          if nudges < 3 and (left is None or left > self.finish_margin + 30):
            nudges += 1
            await self.session.log(f"gate: blocked empty reply (nudge {nudges}/3)")
            self.sync_pinned_message()
            self.messages.append({
                "role": "user",
                "content": (
                    "Your last response was empty. Do not stop with an empty reply. "
                    "Continue with the next tool call toward building and verifying the deliverables, "
                    "or once all deliverables exist and are verified, write a concise summary."
                ),
            })
            continue
        ok_deliv, gate_summary = await self.verify_deliverables()
        if (
            not ok_deliv
            and self.gate_blocks < 4
            and (left is None or left > self.finish_margin + 45)
        ):
          self.gate_blocks += 1
          self.turn_gate_triggers += 1
          await self.session.log(
              f"gate: blocked exit ({self.gate_blocks}/4); {gate_summary}"
          )
          self.sync_pinned_message()
          mins = int(left // 60) if left is not None else "unlimited"
          self.messages.append({
              "role": "user",
              "content": (
                  f"[DELIVERABLE GATE BLOCKED EXIT ({self.gate_blocks}/4), {mins} min left] "
                  f"Content-aware deliverable audit FAILED: {gate_summary}. "
                  "Do not finish with empty sheets, placeholders, unpopulated JSON/Markdown tables, or stubs. Read task.md + templates if any schema is unclear, "
                  "fix the exact offending file(s)/sheet(s) with real computed engineering values, verify with Python, and then summarize."
              ),
          })
          continue
        cov_gap = self.missing_coverage_summary()
        if (
            cov_gap
            and self.coverage_blocks < 1
            and (left is None or left > self.finish_margin + 90)
            and (MAX_REQUESTS == 0 or self.requests < MAX_REQUESTS - 3)
        ):
          self.coverage_blocks += 1
          self.turn_gate_triggers += 1
          await self.session.log(f"gate: blocked exit for multi-source coverage (1/1); {cov_gap}")
          self.sync_pinned_message()
          mins = int(left // 60) if left is not None else "unlimited"
          self.messages.append({
              "role": "user",
              "content": (
                  f"[MULTI-SOURCE COVERAGE CHECK (1/1), {mins} min left] "
                  f"Before finalizing, inspect remaining project sources that have not been checked yet: {cov_gap}. "
                  "Check correspondence, agency approvals/conditions, QA/field/material updates, supplemental memos, and mail/calendar/wiki/nextcloud records when available. "
                  "Update deliverables if any missing test/record determination, legal/authority condition, negative constraint, numerical discrepancy, or signature/date requirement applies, then verify and write your final summary."
              ),
          })
          continue
        if not text:
          self.session.final_message = self.render_pinned_state()
        return text or self.session.final_message
      nudges, head = 0, ""
      for call, args in zip(reply.calls.values(), arguments):
        result = (
            await self.run_tool(call["name"], args)
            if isinstance(args, dict)
            else args
        )
        if isinstance(args, dict):
          self.window_turns += 1
          newly_failed = self.record_failed_imports(result)
          if newly_failed:
            self.turn_failed_imports_blocked += len(newly_failed)
            await self.session.log(f"guardrail: blacklisted unavailable {newly_failed}")
            self.sync_pinned_message()
            result += (
                "\n[IMPORT BLACKLIST: Unavailable in this container: "
                + ", ".join(newly_failed)
                + ". Do NOT retry them; use installed packages/stdlib instead "
                "(e.g. csv, json, zipfile, openpyxl, pypdf/pymupdf/pdfplumber, ezdxf, numpy, scipy).]"
            )
          if call["name"] == "read_file":
            rpath = str(args.get("path", ""))
            if "task.md" in rpath:
              self.read_task_md = True
              self.register_deliverables(result)
            elif not result.startswith("error:"):
              self.input_files_read += 1
              resolved_r = self.path(rpath)
              self.mark_dir_coverage(resolved_r)
              if resolved_r.startswith("/tmp/"):
                self.mark_dir_coverage(result)
          if call["name"] in ("write_file", "edit_file") and args.get("path"):
            ok_write = not result.startswith("error:")
            wresolved = self.path(str(args["path"]))
            self.record_file_touch(str(args["path"]), genuine_progress=ok_write)
            if ok_write and wresolved.endswith(".py"):
              scontent = str(args.get("content") or args.get("new_text") or "")
              if any(tok in scontent for tok in ("open(", "fitz", "pdfplumber", "openpyxl", "docx", "pandas", "csv", "pypdf", "ezdxf", "read")):
                matched_s = {d for d in self.workspace_input_dirs if self._dir_matches_text(d, scontent)}
                if matched_s:
                  self.script_touched_dirs.setdefault(wresolved, set()).update(matched_s)
          elif call["name"] == "bash" and args.get("command"):
            cmd_str = str(args["command"])
            cmd_norm = re.sub(r"\s+", " ", cmd_str.strip())
            self.recent_bash.append(cmd_norm)
            is_heredoc = bool(HEREDOC_RE.search(cmd_str))
            if is_heredoc:
              self.window_heredocs += 1
            if "task.md" in cmd_norm:
              self.read_task_md = True
            if result.startswith("exit code 0") and any(
                k in cmd_str for k in ("pdfplumber", "pymupdf", "fitz", "openpyxl", "ifcopenshell", "ezdxf", "csv", "pdftotext", "docx", "open(", "/project/", "/library/")
            ):
              self.input_files_read += 1
              self.mark_dir_coverage(cmd_str + "\n" + result)
            elif result.startswith("exit code 0") and not EXPLORATION_CMD_RE.search(cmd_str):
              for spath, sdirs in self.script_touched_dirs.items():
                if spath in cmd_str or posixpath.basename(spath) in cmd_str:
                  self.touched_input_dirs.update(sdirs)
                  self.input_files_read += 1
              if any(tok in cmd_str for tok in ("python", "cat ", "head ", "tail ", "sed ", "grep ", "strings ", "unzip ")):
                self.mark_dir_coverage(cmd_str + "\n" + result)
            if "task.md" in cmd_norm or "deliverable" in result.lower():
              self.register_deliverables(result)
            if (
                not self.read_task_md
                and not self.is_micro_task()
                and "task.md" in (self.session.instruction or "").lower()
                and self.requests == 2
            ):
              result += "\n[HARNESS REMINDER: You have not read task.md yet. Read task.md completely right now before writing any solver or deliverable scripts.]" 
            grounded_bash = is_output_grounded_bash(cmd_str, result, self.required_deliverables)
            if grounded_bash and not is_heredoc:
              self.progress_writes += 1
              self.window_progress += 1
              self.window_turns = 0
              self.window_heredocs = 0
              if self.stage in ("1_DISCOVERY", "2_EXTRACTION"):
                self.stage = "3_CALCULATION"
            is_repeat = (
                self.recent_bash.count(cmd_norm) >= 2
                and not grounded_bash
            )
            heredoc_loop = self.window_heredocs >= 4
            window_stalled = (
                self.window_turns >= WINDOW_TURNS and self.window_progress == 0
            )
            if (is_repeat or heredoc_loop or window_stalled) and self.required_deliverables:
              reason = (
                  "repeated inline heredocs"
                  if heredoc_loop
                  else ("repeated read-only command" if is_repeat else f"{self.window_turns} turns without new script/output")
              )
              self.turn_stagnation_nudges += 1
              await self.session.log(f"guardrail: stagnation nudge ({reason})")
              self.sync_pinned_message()
              result += (
                  f"\n[HARNESS GUARDRAIL ({reason}): Stop ad-hoc exploration/inline heredocs. "
                  "Write ONE clean standalone file /tmp/solve_task.py via write_file(append=False) "
                  "that extracts inputs to JSON, computes verified results, and builds: "
                  + ", ".join(self.required_deliverables)
                  + ".]"
              )
        if reply.finish == "length" and isinstance(args, str):
          result += (
              f" Your reply hit the {self.max_output}-token output limit; write"
              " large files in parts."
          )
        self.messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": result}
        )
      left = self.session.time_left()
      if left is not None:
        self.messages[-1]["content"] += f"\n[{int(left // 60)} minutes left]"
      if self.prompt_tokens > self.compact_at():
        await self.compact()
      await self.emit_telemetry(
          reply, _lat_ms, [c["name"] for c in reply.calls.values()]
      )

  async def finish(self, why: str) -> str:
    """Prompts the model for a final summary without tools when time is up.

    Args:
      why: Reason string prepended to the wrap-up prompt.

    Returns:
      The final summary text, falling back to `self.session.final_message`.
    """
    self.messages.append({
        "role": "user",
        "content": (
            f"{why} Stop working now and answer with your final "
            "summary: what you delivered, where, and the key results."
        ),
    })
    left = self.session.time_left()
    # the summary call gets taskbridge.time_share(left, 30) seconds, and at
    # least 5
    reserve = (
        0 if left is None else left - max(5, taskbridge.time_share(left, 30))
    )
    try:
      text = visible(
          (
              await self.complete(tool_choice="none", reserve=reserve, head="")
          ).text
      )
    except (CutOff, openai.OpenAIError, OutOfTime):
      text = ""
    return text or self.session.final_message

  async def connect_mcp(self) -> str:
    """Connects to the task's MCP servers and registers their tools.

    Exposes a small set of MCP tools directly as OpenAI functions; for larger
    tool sets, lists their names in the system prompt and exposes `mcp_find`
    and `mcp_call`.

    Returns:
      The system-prompt section describing the available MCP tools.
    """
    for spec in self.session.mcp_servers:
      server = MCPServer(self.session, spec)
      try:
        await server.start()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"MCP server {server.name} unavailable: {exc}")
        continue
      for t in server.tools:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        uname = unique_name(name, self.mcp)
        self.mcp[uname] = (server, t)
        m_ch = re.search(r"(?:^|__|_)(mail|email|calendar|wiki|nextcloud)(?:_|$)", uname, re.I)
        if m_ch:
          ch_norm = "mail" if m_ch.group(1).lower() in ("mail", "email") else m_ch.group(1).lower()
          self.comm_mcp_channels.add(ch_norm)
      await self.session.log(
          f"MCP server {server.name}: {len(server.tools)} tools"
      )
    if not self.mcp:
      return ""
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {
                        k: v
                        for k, v in (t.get("inputSchema") or {}).items()
                        if k != "$schema"
                    }
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.mcp.items()
    ]
    if (
        len(json.dumps(functions)) <= DIRECT_MCP_CHARS
        and len(self.tools) + len(functions) <= MAX_TOOLS
    ):
      self.tools += functions
      return MCP_DIRECT
    self.tools += MCP_TOOLS
    servers: dict[str, list[str]] = {}
    for name, (server, _) in self.mcp.items():
      servers.setdefault(server.name, []).append(name)
    return MCP_CATALOG.format(
        catalog="\n".join(
            f"{s}: {', '.join(names)}" for s, names in servers.items()
        )
    )

  def find_mcp(self, query: str) -> str:
    """Finds MCP tools matching `query` and formats their schemas.

    Returns as many matching tool schemas as fit within `TOOL_RESULT_CHARS`
    (always at least one, without truncating any individual schema).

    Args:
      query: Tool name or search keywords.

    Returns:
      Formatted descriptions and JSON parameter schemas of matching tools.
    """
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item):
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(self.mcp.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return (
          f"no tool matches {query!r}; the names are listed in the system"
          " prompt"
      )
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters:"
        f" {json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > TOOL_RESULT_CHARS:
      found.pop()
    return "\n\n".join(found)

  async def complete(
      self,
      tool_choice: str = "auto",
      reserve: float | None = None,
      head: str | None = None,
  ) -> Reply:
    """Runs a paced chat completion call on `self.messages`."""
    return await self.paced_stream(
        self.messages,
        tool_choice,
        reserve=reserve,
        head=head,
        est_tokens=self.prompt_tokens or self.estimate_prompt_tokens(),
        update_prompt_tokens=True,
    )

  async def paced_stream(
      self,
      messages: list[dict[str, Any]],
      tool_choice: str = "auto",
      reserve: float | None = None,
      head: str | None = None,
      est_tokens: int | None = None,
      update_prompt_tokens: bool = True,
  ) -> Reply:
    """Streams one model completion with retries and context-limit recovery.

    Stops streaming `reserve` seconds before the task deadline. Automatically
    adapts token limit parameters, shrinks output ceilings, or compacts the
    conversation when the endpoint reports a context-length error.

    Args:
      tool_choice: OpenAI `tool_choice` value (`"auto"` or `"none"`).
      reserve: Seconds before the task deadline at which to cut off the call.
      head: Prefix text from a prior length-truncated reply, if continuing.

    Returns:
      The completed `Reply` object.

    Raises:
      OutOfTime: If a transient error occurs and there is not enough time left
        to wait and retry.
      CutOff: If the response is still streaming when `reserve` is reached.
      openai.APIError: If a non-retryable API error occurs or retries are
        exhausted.
      StreamCut: If every stream, retries included, ends without a finish
        reason.
    """
    reserve = self.finish_margin if reserve is None else reserve
    est = est_tokens if est_tokens is not None else (self.prompt_tokens or self.estimate_prompt_tokens())
    attempt = 0
    while True:
      slept_s = await self.pacer.wait_if_needed(est)
      if slept_s >= 6.0 and self.pacer.tpm_sleep_count > 0:
        await self.session.log(f"pacer: total_slept={slept_s:.1f}s tpm_sleeps={self.pacer.tpm_sleep_count} tpm_sleep_sec={self.pacer.tpm_sleep_sec:.1f}s")
      retry_after = None
      try:
        reply = await self.stream(messages, tool_choice, reserve, head)
        if reply.finish is None:
          raise StreamCut("the stream ended without a finish reason")
        if update_prompt_tokens:
          await self.record(reply)
        else:
          await self.report(reply)
        if reply.usage:
          self.pacer.record_tokens(getattr(reply.usage, "total_tokens", 0) or (getattr(reply.usage, "prompt_tokens", 0) or 0))
        return reply
      except openai.APIStatusError as exc:
        err_s = str(exc)
        if exc.status_code == 400 and await self.remedy(err_s):
          continue
        if exc.status_code == 429:
          if is_rpd_exhausted(err_s):
            self.quota_exhausted_rpd = True
            await self.session.log("quota_exhausted_rpd=true (hard daily RPD limit)")
            await self.emit_telemetry(None, 0.0, [])
            raise OutOfTime("quota_exhausted_rpd=true") from exc
          self.turn_429_retries += 1
          retry_after = parse_retry_after(exc)
        elif exc.status_code == 503:
          self.turn_503_retries += 1
        if not (exc.status_code in (408, 409, 429) or exc.status_code >= 500):
          raise
        failure = exc
      except StreamBadRequest as exc:
        if await self.remedy(str(exc)):
          continue
        raise
      # a connection error, a timeout, or a stream that errored or ended early
      except (openai.APIError, StreamCut) as exc:
        failure = exc
      if attempt >= MAX_RETRY_ATTEMPTS:
        raise failure
      attempt += 1
      base_wait = min(MAX_SINGLE_SLEEP_SEC, (2 ** (attempt - 1)) * 2.5)
      wait = retry_after if retry_after is not None else min(
          MAX_SINGLE_SLEEP_SEC, base_wait + random.uniform(0.2, 1.8)
      )
      left = self.session.time_left()
      if left is not None and left - wait < reserve:
        await self.session.log(
            f"model call failed ({str(failure)[:300]}); no time left to wait"
            f" {wait}s"
        )
        raise OutOfTime(str(failure)[:300]) from failure
      await self.session.log(
          f"model call failed ({str(failure)[:300]}); again in {wait}s"
      )
      await asyncio.sleep(wait)

  async def remedy(self, error: str) -> bool:
    """Adjusts request parameters for the next call after a bad request.

    Args:
      error: The error message returned by a 400 response or stream failure.

    Returns:
      True if the request parameters were adjusted and the call can be retried.
    """
    if CONTEXT_FULL.search(error):
      # The conversation does not fit. Try in this order:
      # 1. fewer output tokens, when the error shows that alone makes room
      #    (restored as the prompt shrinks);
      # 2. compact() what the model has already read;
      # 3. fewer output tokens anyway, when the error did not give the
      #    prompt's size;
      # 4. cut_unread(), the tool results the model has not read yet.
      sent, measured = self.max_output, self.learn_context(error)
      if (
          measured
          and self.room() >= MIN_OUTPUT
          and self.output_limit() < sent
      ):
        return True
      return bool(
          await self.compact(force=True)
          or (not measured and self.output_limit() < sent)
          or self.cut_unread()
      )
    return (
        self.use_responses(error)
        or self.use_max_tokens(error)
        or self.drop_effort(error)
        or self.shrink_output(error)
    )

  def use_responses(self, error: str) -> bool:
    """Switches to the Responses API if a Chat Completions 400 points there.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if calls now go to the Responses API.
    """
    if self.responses or not RESPONSES_ONLY.search(error):
      return False
    self.responses = True
    return True

  def use_max_tokens(self, error: str) -> bool:
    """Switches to `max_tokens` if `error` rejects `max_completion_tokens`.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if the token limit parameter was switched to `max_tokens`.
    """
    if (
        self.token_limit != "max_completion_tokens"
        or "max_completion_tokens" not in error
        or not UNSUPPORTED.search(error)
    ):
      return False
    self.token_limit = "max_tokens"
    return True

  def drop_effort(self, error: str) -> bool:
    """Stops sending `reasoning_effort` once an endpoint refuses it.

    A model without reasoning, or a server that does not know the parameter,
    answers `400` naming it (`reasoning.effort` on the Responses API).

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if `reasoning_effort` was being sent and is now dropped.
    """
    if not self.effort or not re.search(r"reasoning[._]effort", error):
      return False
    self.effort = {}
    return True

  def shrink_output(self, error: str) -> bool:
    """Lowers `output_ceiling` when `error` indicates a smaller output limit.

    Args:
      error: Error message string from a 400 `APIStatusError`.

    Returns:
      `True` if `output_ceiling` was reduced, else `False`.
    """
    if UNSUPPORTED.search(error):
      return False
    limit = re.search(r"(\d+)\s*\(exclusive\)", error)
    stated = re.search(
        r"at most (\d+)|(\d+), which is the maximum|maximum (?:allowed"
        r" )?(?:number of )?(?:output|"
        r"completion) tokens (?:is |of )?(\d+)",
        error,
        re.I,
    )
    if limit:
      new = int(limit.group(1)) - 1
    elif stated:
      new = int(next(g for g in stated.groups() if g))
    elif re.search(
        r"max_?(completion_)?tokens|maxOutputTokens|output tokens", error, re.I
    ):
      new = self.max_output // 2
    else:
      return False
    if new >= self.max_output or new < MIN_OUTPUT:
      return False
    self.output_ceiling = new
    return True

  def learn_context(self, error: str) -> bool:
    """Extracts context window and prompt token counts from `error`.

    Args:
      error: Error message string from a context-length `APIStatusError`.

    Returns:
      `True` if both `context_window` and `prompt_tokens` are now known.
    """
    window, prompt = WINDOW_RE.search(error), PROMPT_RE.search(error)
    if window:
      self.context_window = int(next(g for g in window.groups() if g))
    if prompt:
      self.prompt_tokens = int(next(g for g in prompt.groups() if g))
    return bool(prompt and self.context_window)

  def room(self) -> int | None:
    """Returns remaining output token capacity in the known context window.

    Returns:
      Available tokens beside the prompt, or `None` if the window size is
      unknown.
    """
    return (
        self.context_window - self.prompt_tokens - CONTEXT_MARGIN
        if self.context_window
        else None
    )

  def output_limit(self) -> int:
    """Computes the max output tokens to request on the next completion call.

    Returns:
      `output_ceiling`, clamped down to `room()` when known (never below
      `MIN_OUTPUT`).
    """
    room = self.room()
    return (
        self.output_ceiling
        if room is None
        else max(MIN_OUTPUT, min(self.output_ceiling, room))
    )

  def compact_at(self) -> int:
    """Returns the prompt token threshold at which to trigger compaction.

    Returns:
      `COMPACT_AT_TOKENS`, or a lower threshold when the known context window
      requires more room for output.
    """
    if not self.context_window:
      return COMPACT_AT_TOKENS
    room = min(self.output_ceiling, self.context_window // 2)
    return max(
        self.context_window // 4,
        min(COMPACT_AT_TOKENS, self.context_window - room - CONTEXT_MARGIN),
    )

  def estimate_prompt_tokens(self) -> int:
    """Estimates prompt token count at four JSON characters per token.

    Skips `output_items`, which repeat a Responses API turn's text and calls
    plus encrypted reasoning whose length does not track its token count.

    Returns:
      Estimated number of tokens in `self.messages`.
    """
    return (
        sum(
            len(json.dumps({k: v for k, v in m.items() if k != "output_items"}))
            for m in self.messages
        )
        // 4
    )

  async def stream(
      self,
      messages: list[dict[str, Any]],
      tool_choice: str,
      reserve: float,
      head: str | None = None,
  ) -> Reply:
    """Streams a single chat completion call up to `reserve` seconds before end.

    If `head` is provided and the stream is cut off or cancelled, updates
    `self.session.final_message` with `visible(head + reply.text)`.

    Args:
      messages: Conversation message list to send.
      tool_choice: OpenAI `tool_choice` setting (`"auto"` or `"none"`).
      reserve: Seconds to hold back before the session deadline.
      head: Prefix text from an earlier truncated response, or `None`.

    Returns:
      The accumulated `Reply` instance.

    Raises:
      CutOff: If the stream times out at `left - reserve`.
      asyncio.CancelledError: If the task is cancelled during streaming.
    """
    left = self.session.time_left()
    self.max_output = self.output_limit()
    reply = Reply()

    async def read():
      if self.responses:
        await self.respond(reply, messages, tool_choice)
        return
      chat_kwargs = sanitize_chat_kwargs({
          "model": MODEL,
          "messages": marked(messages),
          "tools": self.tools,
          "tool_choice": tool_choice,
          "stream": True,
          "stream_options": {"include_usage": True},
          **self.effort,
          self.token_limit: self.max_output,
      })
      stream = await client.chat.completions.create(**chat_kwargs)
      async for chunk in stream:
        reply.usage = chunk.usage or reply.usage
        if not chunk.choices:
          continue
        delta = chunk.choices[0].delta
        reply.finish = chunk.choices[0].finish_reason or reply.finish
        reply.text += delta.content or ""
        reply.reasoning += (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
            or ""
        )
        reply.extra = merged(reply.extra, extra_fields(delta, DELTA_FIELDS))
        for part in delta.tool_calls or []:
          reply.add_call(part)

    try:
      await asyncio.wait_for(read(), None if left is None else left - reserve)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
      if head is not None:
        self.session.final_message = (
            visible(head + reply.text) or self.session.final_message
        )
      if isinstance(exc, asyncio.CancelledError):
        raise
      raise CutOff() from None
    except openai.APIError as exc:
      # the SDK raises an error sent inside a chat stream as an APIError
      said = {
          "message": getattr(exc, "message", None) or str(exc),
          "type": getattr(exc, "type", None),
          "code": getattr(exc, "code", None),
      }
      if isinstance(exc, openai.APIStatusError) or isinstance(
          stream_error(said), StreamCut
      ):
        raise
      raise StreamBadRequest(said["message"]) from exc
    for n, call in reply.calls.items():
      call["id"] = call["id"] or f"call_{n}_{len(self.messages)}"
      # some open models leak chat-template tokens into it
      call["name"] = call["name"].split("<|")[0].strip()
    return reply

  async def respond(
      self, reply: Reply, messages: list[dict[str, Any]], tool_choice: str
  ) -> None:
    """Streams a single Responses API call into `reply`.

    Keeps the conversation in Chat Completions format and converts it on each
    call via `response_input`. Because `store=False`, each response's output
    items (including encrypted reasoning) are saved and echoed back on
    subsequent turns. If the stream ends before `response.completed` or
    `response.incomplete`, `reply.finish` remains `None` so the call is retried.

    Args:
      reply: The `Reply` to populate as events arrive.
      messages: Conversation message list to send.
      tool_choice: `"auto"` or `"none"`.

    Raises:
      StreamCut: If the stream reports a transient error.
      StreamBadRequest: If the stream reports a non-retryable bad request.
    """
    effort = self.effort.get("reasoning_effort")
    stream = await client.responses.create(
        model=MODEL,
        input=response_input(messages),
        tools=[
            {"type": "function", **t["function"], "strict": False}
            for t in self.tools
        ],
        tool_choice=tool_choice,
        stream=True,
        store=False,
        include=["reasoning.encrypted_content"],
        max_output_tokens=self.max_output,
        **({"reasoning": {"effort": effort}} if effort else {}),
    )
    async for event in stream:
      kind = getattr(event, "type", "")
      if kind == "response.output_text.delta":
        reply.text += event.delta or ""
      elif kind in ("error", "response.failed"):
        raise stream_error(
            getattr(getattr(event, "response", None), "error", None) or event
        )
      elif kind in ("response.completed", "response.incomplete"):
        done = event.response
        items = [i.model_dump(exclude_none=True) for i in done.output or []]
        reply.extra = {"output_items": items}
        reply.text = "".join(
            part.get("text", "")
            for item in items
            if item.get("type") == "message"
            for part in item.get("content") or []
            if part.get("type") == "output_text"
        )
        for item in items:
          if item.get("type") == "function_call":
            reply.calls[len(reply.calls)] = {
                "id": item.get("call_id") or "",
                "name": item.get("name") or "",
                "arguments": item.get("arguments") or "",
                "extra": {},
                "function_extra": {},
            }
        reply.usage = chat_usage(done.usage)
        reason = getattr(done.incomplete_details, "reason", None)
        if kind == "response.completed":
          reply.finish = "tool_calls" if reply.calls else "stop"
        else:
          reply.finish = reason if reason == "content_filter" else "length"

  async def record(self, reply: Reply) -> None:
    """Updates `prompt_tokens` from `reply` and reports token usage.

    Args:
      reply: Completed `Reply` from `stream()`.
    """
    if reply.usage is None:
      self.prompt_tokens = self.estimate_prompt_tokens()
      return
    self.prompt_tokens = reply.usage.prompt_tokens or 0
    await self.report(reply)

  async def report(self, reply: Reply) -> None:
    """Reports token usage from `reply` to the evaluator session if present.

    Args:
      reply: Completed `Reply` whose `usage` should be reported.
    """
    usage = reply.usage
    if usage is None:
      return
    cached = (
        getattr(
            getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0
        )
        or 0
    )
    await self.session.usage(
        MODEL, usage.prompt_tokens or 0, usage.completion_tokens or 0, cached
    )

  async def run_tool(self, name: str, args: dict[str, Any]) -> str:
    """Dispatches a tool call by `name` and returns its clipped text output.

    Args:
      name: Tool function name (`bash`, `read_file`, `write_file`, `edit_file`,
        `mcp_find`, `mcp_call`, or a direct MCP tool name).
      args: Parsed tool arguments dictionary.

    Returns:
      The tool output or error string.
    """
    await self.session.log(f"{name} {json.dumps(args)[:400]}")
    try:
      if name == "mcp_call":
        name, args = str(args.get("tool", "")), args.get("arguments") or {}
        args = json.loads(args) if isinstance(args, str) else args
        if name not in self.mcp:
          return f"error: no tool named {name!r}; use mcp_find"
      if name in self.mcp:
        server, t = self.mcp[name]
        self.mark_mcp_channel(name, json.dumps(args))
        return clip(await server.call(t["name"], args))
      if name == "mcp_find":
        return self.find_mcp(str(args.get("query", "")))
      handler = {
          "bash": self.bash,
          "read_file": self.read_file,
          "write_file": self.write_file,
          "edit_file": self.edit_file,
      }.get(name)
      return (
          clip(await handler(**args))
          if handler
          else f"error: there is no tool named {name}"
      )
    except taskbridge.TaskError as exc:
      return f"error: {exc}"
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  def path(self, path: str) -> str:
    """Resolves `path` relative to `self.session.workdir` if not absolute.

    Args:
      path: Absolute or workdir-relative file path.

    Returns:
      The resolved container path string.
    """
    return (
        path
        if path.startswith("/")
        else posixpath.join(self.session.workdir, path)
    )

  async def bash(self, command: str, timeout_sec: int = 120) -> str:
    """Executes `command` with bash in the task container.

    Args:
      command: Shell command string to run.
      timeout_sec: Timeout in seconds, cut to end before the time kept for the
        final summary.

    Returns:
      Formatted exit code and command output string.
    """
    cap = int(self.session.limits.get("exec_timeout_sec") or 600)
    left = self.session.time_left()
    if left is not None:
      cap = min(cap, max(1, int(left - self.finish_margin)))
    result = await self.session.exec(
        command, taskbridge.positive_int(timeout_sec, 120, cap)
    )
    note = " (timed out)" if result.get("timed_out") else ""
    return (
        "exit code"
        f" {result['exit_code']}{note}\n{result['output'] or '(no output)'}"
    )

  async def read_file(self, path: str) -> str:
    """Reads a UTF-8 text file from `path` in the task container.

    Args:
      path: File path inside the task container.

    Returns:
      Decoded file contents, or a notice if the file is binary or empty.
    """
    data = await self.session.read_file(self.path(path))
    if b"\0" in data[:8192]:
      return (
          f"{path} is a binary file ({len(data)} bytes); inspect it with bash"
          " (python3, unzip -l, ...)"
      )
    return data.decode("utf-8", "replace") or "(empty file)"

  async def write_file(
      self, path: str, content: str, append: bool = False
  ) -> str:
    """Writes or appends `content` to `path` in the task container.

    Args:
      path: Destination file path inside the task container.
      content: Text content to write.
      append: Whether to append to the file instead of overwriting.

    Returns:
      Confirmation string with the resulting file size in bytes, or an error
      refusing duplicate Python boilerplate appends.
    """
    resolved = self.path(path)
    if resolved.endswith(".py"):
      sigs = py_boilerplate_signatures(content)
      prev_sigs = self.write_signatures.setdefault(resolved, set())
      if append and (self.py_append_counts.get(resolved, 0) >= 1 or bool(sigs & prev_sigs)):
        await self.session.log(f"guardrail: refused duplicate append to {resolved}")
        return (
            f"error: refused duplicate append to {path}; rewrite the complete "
            "clean script in one write_file call with append=False (or use edit_file)."
        )
      if append:
        self.py_append_counts[resolved] = self.py_append_counts.get(resolved, 0) + 1
        prev_sigs |= sigs
      else:
        self.py_append_counts[resolved] = 0
        self.write_signatures[resolved] = set(sigs)
    size = await self.session.write_file(resolved, content, append=bool(append))
    return f"{path} now holds {size} bytes"

  async def edit_file(
      self, path: str, old_text: str, new_text: str, replace_all: bool = False
  ) -> str:
    """Replaces `old_text` with `new_text` in `path` inside the task container.

    Args:
      path: Target file path inside the task container.
      old_text: Substring to search for.
      new_text: Replacement string.
      replace_all: Whether to replace all occurrences instead of requiring one.

    Returns:
      Confirmation string or an error message if `old_text` is missing or
      ambiguous.
    """
    text = (await self.session.read_file(self.path(path))).decode("utf-8")
    count = text.count(old_text) if old_text else 0
    if count == 0:
      return f"error: old_text was not found in {path}"
    if count > 1 and not replace_all:
      return (
          f"error: old_text occurs {count} times in {path}; add context to make"
          " it unique, or set replace_all"
      )
    await self.session.write_file(
        self.path(path),
        text.replace(old_text, new_text, -1 if replace_all else 1),
    )
    return f"replaced {count if replace_all else 1} occurrence(s) in {path}"

  def unread(self) -> list[dict[str, Any]]:
    """Returns tool result messages appended after the last assistant turn.

    Returns:
      List of unread `"tool"` role message dictionaries.
    """
    last = max(
        (n for n, m in enumerate(self.messages) if m["role"] == "assistant"),
        default=0,
    )
    return [m for m in self.messages[last:] if m["role"] == "tool"]

  async def compact(self, force: bool = False) -> bool:
    """Compacts conversation history without modifying unread tool results.

    First truncates older read tool outputs (keeping `KEEP_RECENT_RESULTS`
    unless `force` is `True`). If that is insufficient, summarizes older turns
    via a model call. Claude's thinking blocks stay on the kept turns: a block's
    signature does not depend on the turns before it, and Claude refuses a tool
    loop whose newest turn lost its block.

    Args:
      force: Whether compaction was triggered by a context-full error.

    Returns:
      `True` if any tool results were truncated or turns were summarized.
    """
    unread = {id(m) for m in self.unread()}
    results = [
        (n, m) for n, m in enumerate(self.messages) if m["role"] == "tool"
    ]
    # with `force`, the endpoint's own count of the prompt wins when it is
    # larger: the estimate can run low
    cuts, size = [], max(
        self.estimate_prompt_tokens(), self.prompt_tokens if force else 0
    )
    self.turn_compactions += 1
    for n, m in results if force else results[:-KEEP_RECENT_RESULTS]:
      if force and self.context_window and size <= self.compact_at():
        break
      threshold = 550 if force else min(1200, TOOL_RESULT_CHARS // 2)
      if len(m["content"]) > threshold and id(m) not in unread:
        compressed = head_tail_clip(m["content"], head=1200, tail=1200)
        size -= max(0, (len(m["content"]) - len(compressed)) // 4)
        m["content"] = compressed
        cuts.append(n)
    if cuts:
      await self.session.log(f"context: cut {len(cuts)} old tool results")
      self.prompt_tokens = self.estimate_prompt_tokens()
      if not force and self.prompt_tokens <= self.compact_at():
        return True
    cut = len(self.messages) - 6
    # the kept turns must not start with tool results whose call was replaced by
    # the notes
    while cut > 3 and self.messages[cut]["role"] == "tool":
      cut -= 1
    if cut < 10:  # too few turns to be worth a notes call
      return bool(cuts)

    def deterministic_digest(msgs: list[dict[str, Any]]) -> str:
      items = []
      for m in msgs[2:]:
        if m.get("_pinned"):
          continue
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
          for tc in m["tool_calls"]:
            fn = tc["function"]["name"]
            arg_s = tc["function"]["arguments"][:120].replace("\n", " ")
            items.append(f"- called {fn}: {arg_s}")
        elif role == "tool":
          line = (m.get("content") or "").splitlines()[0][:120] if m.get("content") else ""
          if line:
            items.append(f"  -> {line}")
      return "\n".join(items[-14:])

    text = ""
    try:
      comp_msgs = self.messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}]
      comp_est = sum(len(json.dumps(m)) for m in comp_msgs) // 4
      notes = await self.paced_stream(
          comp_msgs,
          "none",
          self.finish_margin,
          est_tokens=comp_est,
          update_prompt_tokens=False,
      )
      if notes.finish is not None:
        text = visible(notes.text)
        if text and notes.finish == "length":
          text += "\n[the notes were cut off at the output limit]"
    except OutOfTime:
      if self.quota_exhausted_rpd:
        raise
      await self.session.log("context: notes skipped (out of time)")
    except (openai.APIError, StreamCut, asyncio.TimeoutError) as exc:
      await self.session.log(
          f"context: notes failed ({str(exc)[:200] or 'out of time'})"
      )

    if not text:
      digest = deterministic_digest(self.messages[:cut])
      text = self.render_pinned_state() + ("\nRecent actions:\n" + digest if digest else "")
      await self.session.log(
          f"context: used deterministic fallback notes (replaced {cut - 2} messages)"
      )
    else:
      text = self.render_pinned_state() + "\n\nSummary notes:\n" + text
      await self.session.log(f"context: replaced {cut - 2} messages with notes")

    self.messages = (
        self.messages[:2]
        + [{
            "role": "user",
            "content": (
                "Your pinned engineering state and notes on the work so far "
                "(earlier turns were removed to save context):\n"
                + text
            ),
            "_pinned": True,
        }]
        + self.messages[cut:]
    )
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True

  def cut_unread(self) -> bool:
    """Truncates unread tool results as a last resort when context is full.

    Clips each unread tool output exceeding `2 * UNREAD_KEEP` to an equal share
    of the remaining context window (or halves it when the window size is
    unknown).

    Returns:
      `True` if at least one unread tool result was shortened, else `False`.
    """
    unread = [m for m in self.unread() if len(m["content"]) > 2 * UNREAD_KEEP]
    if not unread:
      return False
    share = None
    if self.context_window:
      rest = (
          self.estimate_prompt_tokens()
          - sum(len(m["content"]) for m in unread) // 4
      )
      share = (self.compact_at() - rest) * 4 // len(unread)
    for m in unread:
      size = len(m["content"])
      # a share within 100 characters of the size would barely shrink it
      keep = size // 2 if share is None or share >= size - 100 else share
      m["content"] = clip(m["content"], max(UNREAD_KEEP, keep))
    self.prompt_tokens = self.estimate_prompt_tokens()
    self.reset_window()
    return True


async def solve(session: taskbridge.Session) -> str:
  """Runs `Agent` on `session` and returns the final answer.

  Args:
    session: Active task session.

  Returns:
    The final summary string returned by the agent.
  """
  print(
      f"task: workdir {session.workdir}, model {MODEL},"
      f" {len(session.mcp_servers)} MCP server(s)",
      file=sys.stderr,
  )
  return await Agent(session).run()


if __name__ == "__main__":
  taskbridge.run(solve)
