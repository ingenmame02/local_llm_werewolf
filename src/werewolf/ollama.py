import json
import os
import re
import socket
import subprocess
from dataclasses import dataclass
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class OllamaError(Exception):
    kind: str
    message: str
    attempts: int
    status_code: int | None = None

    def __str__(self) -> str:
        status = f" (HTTP {self.status_code})" if self.status_code is not None else ""
        return f"Ollama {self.kind} error after {self.attempts} attempt(s){status}: {self.message}"

    def to_dict(self) -> dict[str, str | int | None]:
        return {
            "kind": self.kind,
            "message": self.message,
            "attempts": self.attempts,
            "status_code": self.status_code,
        }


# 同じ要求を再送しても同じ結果になるエラー（能力非対応・モデル不在）は再試行しない。
# 思考生成・ツール非対応の400を3回送ると、実送信3回分の無駄な時間と
# 「ERROR」表示が発生するため、初回で確定させて上位の能力切替へ委ねる。
NON_RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset({400, 404, 422})

NON_RETRYABLE_HTTP_MARKERS: tuple[str, ...] = (
    "does not support thinking",
    "doesn't support thinking",
    "thinking is not supported",
    "thinking not supported",
    "does not support tools",
    "doesn't support tools",
    "tool calling is not supported",
    "tool calls are not supported",
    "tools are not supported",
    "does not exist",
    "model not found",
)

_HARMONY_ANALYSIS_HEADER = re.compile(
    r"<\|channel\|>\s*analysis\s*<\|message\|>", re.IGNORECASE
)
_HARMONY_FINAL_BLOCK = re.compile(
    r"<\|channel\|>\s*final\s*<\|message\|>"
    r"(.*?)(?=<\|(?:end|return)\|>|$)",
    re.IGNORECASE | re.DOTALL,
)


def normalize_harmony_response(content: str) -> tuple[str, bool]:
    """Extract the final answer from LLM-jp/OpenAI Harmony channel output.

    Older Ollama/model packages may return Harmony tags in ``message.content``
    instead of populating the API's separate ``thinking`` field.
    """
    if not isinstance(content, str):
        return "" if content is None else str(content), False
    has_analysis = bool(_HARMONY_ANALYSIS_HEADER.search(content))
    final_match = _HARMONY_FINAL_BLOCK.search(content)
    if final_match is None:
        return ("" if has_analysis else content), has_analysis
    return final_match.group(1).strip(), True


def is_non_retryable_http_error(message: str, status_code: int | None) -> bool:
    """HTTPステータスとメッセージから、再試行しても同じ結果になるエラーかを判定する。"""
    if status_code not in NON_RETRYABLE_HTTP_STATUS_CODES:
        return False
    lowered = message.casefold()
    return any(marker in lowered for marker in NON_RETRYABLE_HTTP_MARKERS)


Transport = Callable[[Request, float], bytes]


def _urlopen_transport(request: Request, timeout: float) -> bytes:
    with urlopen(request, timeout=timeout) as response:
        return response.read()


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, object]
    call_id: str | None = None


@dataclass(frozen=True)
class ChatResponse:
    content: str
    attempts: int
    done_reason: str | None = None
    content_length: int | None = None
    thinking_present: bool = False
    tool_calls: tuple[ToolCall, ...] = ()
    eval_count: int | None = None
    eval_duration_ms: int | None = None
    prompt_eval_count: int | None = None
    requested_num_ctx: int | None = None
    effective_num_ctx: int | None = None
    num_ctx_source: str | None = None

    def __post_init__(self) -> None:
        # 応答本文は下流の正規表現・検証処理で文字列前提になるため、Noneを
        # 空文字へ正規化する（Noneのまま渡すとTypeErrorになる）。
        if self.content is None:
            object.__setattr__(self, "content", "")
        if not isinstance(self.content, str):
            object.__setattr__(self, "content", str(self.content))

    def to_metadata(self) -> dict[str, str | int | bool | None]:
        metadata: dict[str, str | int | bool | None] = {
            "done_reason": self.done_reason,
            "content_length": (
                self.content_length
                if self.content_length is not None
                else len(self.content)
            ),
            "thinking_present": self.thinking_present,
            "eval_count": self.eval_count,
            "eval_duration_ms": self.eval_duration_ms,
            "prompt_eval_count": self.prompt_eval_count,
        }
        if self.num_ctx_source is not None:
            metadata["requested_num_ctx"] = self.requested_num_ctx
            metadata["effective_num_ctx"] = self.effective_num_ctx
            metadata["num_ctx_source"] = self.num_ctx_source
        return metadata


class OllamaClient:
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
        max_retries: int = 2,
        timeout_retries: int = 1,
        transport: Transport | None = None,
        unload_on_switch: bool = False,
    ) -> None:
        if timeout <= 0:
            raise ValueError("Timeout must be greater than zero.")
        if not 0 <= max_retries <= 2:
            raise ValueError("At most 2 retries are supported.")
        if not 0 <= timeout_retries <= max_retries:
            raise ValueError("Timeout retries must be between 0 and max_retries.")
        if not base_url.strip():
            raise ValueError("Ollama base URL cannot be empty.")

        self.endpoint = f"{base_url.rstrip('/')}/api/chat"
        self.tags_endpoint = f"{base_url.rstrip('/')}/api/tags"
        self.ps_endpoint = f"{base_url.rstrip('/')}/api/ps"
        self.timeout = timeout
        self.max_retries = max_retries
        # タイムアウトは同じ要求の再送が同じタイムアウトを繰り返すため、http・通信失敗より
        # 少ない再送回数に限定する（TASK-035: 180秒×3回の再送による長時間待避の対策）。
        self.timeout_retries = timeout_retries
        self._transport = transport or _urlopen_transport
        self._modelfile_context_cache: dict[str, int | None] = {}
        self.unload_on_switch = unload_on_switch
        self._active_model: str | None = None

    def unload_model(self, model: str) -> bool:
        """Ollama に keep_alive=0 を送信して指定モデルを VRAM からアンロードする。"""
        if not model or not model.strip():
            return False
        payload = {
            "model": model,
            "messages": [],
            "keep_alive": 0,
            "stream": False,
        }
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            self.endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            self._transport(request, min(self.timeout, 10.0))
            if self._active_model == model:
                self._active_model = None
            return True
        except Exception:
            return False

    def ping(self) -> bool:
        request = Request(self.tags_endpoint, headers={"Content-Type": "application/json"}, method="GET")
        try:
            self._transport(request, min(self.timeout, 5.0))
            return True
        except Exception:
            return False

    def chat_with_metadata(
        self,
        model: str,
        messages: list[dict[str, object]],
        options: dict[str, object] | None = None,
        tools: list[dict[str, object]] | None = None,
    ) -> ChatResponse:
        content = self.chat(
            model=model, messages=messages, options=options, tools=tools
        )
        if content is None or not isinstance(content, str):
            content = "" if content is None else str(content)
        return getattr(
            self,
            "_last_chat_response",
            ChatResponse(
                content=content,
                attempts=getattr(self, "_last_attempts", 1),
                content_length=len(content),
            ),
        )

    def chat(
        self,
        model: str,
        messages: list[dict[str, object]],
        options: dict[str, object] | None = None,
        tools: list[dict[str, object]] | None = None,
    ) -> str:
        if not model.strip():
            raise ValueError("Model name cannot be empty.")
        if self.unload_on_switch and self._active_model and self._active_model != model:
            self.unload_model(self._active_model)
        self._active_model = model
        payload: dict[str, object] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        request_options = dict(options) if options else {}
        # `thinking` はOllamaのリクエスト引数 `think`（思考生成のon/off）へ変換する。
        # 本プロジェクトのPython実行環境やアプリのコンテキスト設定ではなく、
        # このリクエストだけを制御する。num_predict は思考トークンも消費するため、
        # 1行回答の行動では思考をoffにすることで空応答・切り詰めを減らせる。
        thinking = request_options.pop("thinking", None)
        if isinstance(thinking, bool):
            payload["think"] = thinking
        response_format = request_options.pop("format", None)
        if isinstance(response_format, (str, dict)):
            payload["format"] = response_format
        if request_options:
            payload["options"] = request_options
        if tools:
            payload["tools"] = tools
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            self.endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        timeout_attempts = 0
        for attempt in range(1, self.max_retries + 2):
            self._last_attempts = attempt
            try:
                response_body = self._transport(request, self.timeout)
                response = json.loads(response_body)
                if not isinstance(response, dict):
                    raise ValueError("The response body is not a JSON object.")
                message = response["message"]
                if not isinstance(message, dict):
                    raise ValueError("The response message is not a JSON object.")
                content = message["content"]
                if not isinstance(content, str):
                    raise ValueError("The response message content is not a string.")
                raw_content = content
                content, harmony_thinking = normalize_harmony_response(content)
                raw_tool_calls = message.get("tool_calls", [])
                if not isinstance(raw_tool_calls, list):
                    raise ValueError("The response message tool_calls is not an array.")
                tool_calls: list[ToolCall] = []
                for raw_tool_call in raw_tool_calls:
                    if not isinstance(raw_tool_call, dict):
                        raise ValueError("A response tool call is not an object.")
                    function = raw_tool_call.get("function")
                    if not isinstance(function, dict):
                        raise ValueError("A response tool call has no function object.")
                    name = function.get("name")
                    arguments = function.get("arguments")
                    if not isinstance(name, str) or not isinstance(arguments, dict):
                        raise ValueError("A response tool call has invalid function data.")
                    call_id = raw_tool_call.get("id")
                    tool_calls.append(
                        ToolCall(
                            name=name,
                            arguments=arguments,
                            call_id=call_id if isinstance(call_id, str) else None,
                        )
                    )
                done_reason = response.get("done_reason")
                thinking = message.get("thinking")
                eval_count = response.get("eval_count")
                eval_duration = response.get("eval_duration")
                prompt_eval_count = response.get("prompt_eval_count")
                self._last_chat_response = ChatResponse(
                    content=content,
                    attempts=attempt,
                    done_reason=done_reason if isinstance(done_reason, str) else None,
                    content_length=len(content),
                    thinking_present=(
                        bool(thinking)
                        or "<think" in raw_content.casefold()
                        or harmony_thinking
                    ),
                    tool_calls=tuple(tool_calls),
                    eval_count=(
                        eval_count
                        if isinstance(eval_count, int)
                        and not isinstance(eval_count, bool)
                        and eval_count >= 0
                        else None
                    ),
                    eval_duration_ms=(
                        int(eval_duration // 1_000_000)
                        if isinstance(eval_duration, (int, float))
                        and not isinstance(eval_duration, bool)
                        and eval_duration >= 0
                        else None
                    ),
                    prompt_eval_count=(
                        prompt_eval_count
                        if isinstance(prompt_eval_count, int)
                        and not isinstance(prompt_eval_count, bool)
                        and prompt_eval_count >= 0
                        else None
                    ),
                )
                return content
            except HTTPError as error:
                error_body = error.read().decode("utf-8", errors="replace")[:500]
                last_error = OllamaError(
                    kind="http",
                    message=error_body or str(error.reason),
                    attempts=attempt,
                    status_code=error.code,
                )
                if is_non_retryable_http_error(last_error.message, error.code):
                    raise last_error
            except (TimeoutError, socket.timeout) as error:
                timeout_attempts += 1
                last_error = OllamaError(
                    kind="timeout", message=str(error) or "Request timed out.", attempts=attempt
                )
                # 同じ要求の再送は同じ生成時間を消費するため、タイムアウト再送は上限で打ち切る。
                if timeout_attempts > self.timeout_retries:
                    raise last_error
            except URLError as error:
                reason = error.reason
                timed_out = isinstance(reason, (TimeoutError, socket.timeout))
                if timed_out:
                    timeout_attempts += 1
                last_error = OllamaError(
                    kind="timeout" if timed_out else "connection",
                    message=str(reason),
                    attempts=attempt,
                )
                if timed_out and timeout_attempts > self.timeout_retries:
                    raise last_error
            except OSError as error:
                last_error = OllamaError(
                    kind="connection", message=str(error), attempts=attempt
                )
            except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError, ValueError) as error:
                last_error = OllamaError(
                    kind="invalid_response", message=str(error), attempts=attempt
                )

            if attempt > self.max_retries:
                raise last_error

        raise RuntimeError("Ollama retry loop exited unexpectedly.")

    @staticmethod
    def parse_ollama_ps_context(output: str, model: str) -> int | None:
        raw_lines = [line.rstrip() for line in output.splitlines() if line.strip()]
        lines = [
            re.split(r"\s{2,}", line.strip()) for line in raw_lines
        ]
        if not lines:
            return None
        header = lines[0]
        try:
            context_index = header.index("CONTEXT")
        except ValueError:
            return None
        for line_index, columns in enumerate(lines[1:], start=1):
            if columns and (
                columns[0] == model
                or columns[0].startswith(f"{model}:")
                or model.startswith(f"{columns[0]}:")
            ):
                if context_index >= len(columns):
                    fallback_columns = raw_lines[line_index].split()
                    if context_index >= len(fallback_columns):
                        return None
                    columns = fallback_columns
                try:
                    return int(columns[context_index].replace(",", ""))
                except ValueError:
                    return None
        return None

    def context_diagnostics(self, model: str) -> dict[str, object]:
        process_env_context = os.environ.get("OLLAMA_CONTEXT_LENGTH")
        diagnostics: dict[str, object] = {
            "process_ollama_context_length_env": process_env_context,
            "process_ollama_num_ctx_env": os.environ.get("OLLAMA_NUM_CTX"),
            "process_ollama_num_parallel_env": os.environ.get("OLLAMA_NUM_PARALLEL"),
            "modelfile_num_ctx": None,
            "modelfile_num_ctx_error": None,
            "ollama_ps_context": None,
            "ollama_ps_processor": None,
            "ollama_ps_runner": None,
            "ollama_ps_error": None,
            "ollama_ps_source": "api",
        }
        try:
            if model in self._modelfile_context_cache:
                diagnostics["modelfile_num_ctx"] = (
                    self._modelfile_context_cache[model]
                )
            else:
                modelfile = subprocess.run(
                    ["ollama", "show", "--modelfile", model],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5.0,
                    check=False,
                )
                if modelfile.returncode == 0:
                    parsed_context = self.parse_modelfile_num_ctx(
                        modelfile.stdout
                    )
                    self._modelfile_context_cache[model] = parsed_context
                    diagnostics["modelfile_num_ctx"] = parsed_context
                else:
                    diagnostics["modelfile_num_ctx_error"] = (
                        modelfile.stderr.strip()
                        or f"ollama show exited with {modelfile.returncode}"
                    )
        except FileNotFoundError:
            diagnostics["modelfile_num_ctx_error"] = "ollama executable not found"
        except subprocess.TimeoutExpired:
            diagnostics["modelfile_num_ctx_error"] = "ollama show --modelfile timed out"
        except OSError as error:
            diagnostics["modelfile_num_ctx_error"] = str(error)

        request = Request(
            self.ps_endpoint,
            headers={"Content-Type": "application/json"},
            method="GET",
        )
        try:
            response_body = self._transport(request, min(self.timeout, 3.0))
            response = json.loads(response_body)
            api_model = self.parse_api_ps_model(response, model)
            if api_model is None:
                diagnostics["ollama_ps_error"] = "model is not currently loaded"
            else:
                diagnostics["ollama_ps_context"] = api_model.get("context_length")
                diagnostics["ollama_ps_processor"] = api_model.get("processor")
                diagnostics["ollama_ps_runner"] = api_model.get("runner")
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError, ValueError) as error:
            diagnostics["ollama_ps_error"] = f"invalid /api/ps response: {error}"
        except HTTPError as error:
            diagnostics["ollama_ps_error"] = f"HTTP {error.code} from /api/ps"
        except (TimeoutError, socket.timeout) as error:
            diagnostics["ollama_ps_error"] = str(error) or "/api/ps timed out"
        except URLError as error:
            diagnostics["ollama_ps_error"] = str(error.reason)
        except OSError as error:
            diagnostics["ollama_ps_error"] = str(error)
        return diagnostics

    @staticmethod
    def parse_api_ps_model(
        response: object, model: str
    ) -> dict[str, object] | None:
        if not isinstance(response, dict):
            raise ValueError("/api/ps response is not an object")
        models = response.get("models")
        if not isinstance(models, list):
            raise ValueError("/api/ps response has no models array")
        for item in models:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("model")
            if not isinstance(name, str):
                continue
            if not (
                name == model
                or name.startswith(f"{model}:")
                or model.startswith(f"{name}:")
            ):
                continue
            context = item.get("context_length", item.get("context"))
            processor = item.get("processor")
            if processor is None:
                details = item.get("details")
                if isinstance(details, dict):
                    processor = details.get("processor")
            return {
                "context_length": context
                if isinstance(context, int) and not isinstance(context, bool)
                else None,
                "processor": processor if isinstance(processor, str) else None,
                "runner": item.get("runner")
                if isinstance(item.get("runner"), str)
                else None,
            }
        return None

    @staticmethod
    def parse_modelfile_num_ctx(output: str) -> int | None:
        match = re.search(
            r"(?im)^\s*PARAMETER\s+num_ctx\s+(\d+)\s*$",
            output,
        )
        return int(match.group(1)) if match is not None else None

    @staticmethod
    def parse_ollama_ps_column(output: str, model: str, column: str) -> str | None:
        lines = [
            re.split(r"\s{2,}", line.strip())
            for line in output.splitlines()
            if line.strip()
        ]
        if not lines or column not in lines[0]:
            return None
        column_index = lines[0].index(column)
        for values in lines[1:]:
            if values and (
                values[0] == model
                or values[0].startswith(f"{model}:")
                or model.startswith(f"{values[0]}:")
            ):
                return values[column_index] if column_index < len(values) else None
        return None


CLAIM_ROLE_TOOL: dict[str, object] = {
    "type": "function",
    "function": {
        "name": "claim_role",
        "description": (
            "Record the role you claim in the public day discussion, and the divination result "
            "you publish if you claim Seer. Never publish your actual role."
        ),
        "parameters": {
            "type": "object",
            "required": ["role"],
            "properties": {
                "role": {
                    "type": "string",
                    "enum": ["seer", "wolf", "madman", "villager"],
                },
                "target": {"type": "string"},
                "result": {
                    "type": "string",
                    "enum": ["wolf", "human"],
                },
                "reason": {"type": "string"},
                "vote_proposal": {"type": "string"},
            },
        },
    },
}
