import json
import socket
from urllib.error import HTTPError, URLError
from urllib.request import Request

from .ollama import (
    ChatResponse,
    OllamaError,
    ToolCall,
    Transport,
    _urlopen_transport,
    is_non_retryable_http_error,
    normalize_harmony_response,
)


def _convert_options_to_llamacpp_payload(options: dict[str, object] | None) -> dict[str, object]:
    """Ollama 形式の options 辞書を llama-server (OpenAI互換) のリクエストパラメータへ変換する。"""
    if not options:
        return {}
    request_options = dict(options)
    converted: dict[str, object] = {}

    thinking = request_options.pop("thinking", None)
    if isinstance(thinking, bool):
        converted["chat_template_kwargs"] = {"enable_thinking": thinking}

    response_format = request_options.pop("format", None)
    if response_format == "json":
        converted["response_format"] = {"type": "json_object"}
    elif isinstance(response_format, dict):
        converted["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": response_format},
        }

    if "num_predict" in request_options:
        num_predict = request_options.pop("num_predict")
        if isinstance(num_predict, int) and not isinstance(num_predict, bool) and num_predict > 0:
            converted["max_tokens"] = num_predict

    # llama-server はサーバー起動時のコンテキスト長 (-c) を使用するため num_ctx は送らない
    request_options.pop("num_ctx", None)

    for key in ("temperature", "top_p", "top_k", "repeat_penalty", "seed", "stop"):
        if key in request_options:
            converted[key] = request_options.pop(key)

    return converted


class LlamaCppClient:
    """llama-server (llama.cpp OpenAI互換API) 用の HTTP クライアント。"""

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        timeout: float = 120.0,
        max_retries: int = 2,
        timeout_retries: int = 1,
        transport: Transport | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("Timeout must be greater than zero.")
        if not 0 <= max_retries <= 2:
            raise ValueError("At most 2 retries are supported.")
        if not 0 <= timeout_retries <= max_retries:
            raise ValueError("Timeout retries must be between 0 and max_retries.")
        if not base_url.strip():
            raise ValueError("llama.cpp base URL cannot be empty.")

        stripped = base_url.rstrip("/")
        self.endpoint = f"{stripped}/v1/chat/completions"
        self.health_endpoint = f"{stripped}/health"
        self.models_endpoint = f"{stripped}/v1/models"
        self.props_endpoint = f"{stripped}/props"
        self.timeout = timeout
        self.max_retries = max_retries
        self.timeout_retries = timeout_retries
        self._transport = transport or _urlopen_transport
        self._last_attempts = 0
        self._last_chat_response: ChatResponse | None = None

    def ping(self) -> bool:
        for url in (self.health_endpoint, self.models_endpoint):
            request = Request(url, headers={"Content-Type": "application/json"}, method="GET")
            try:
                self._transport(request, min(self.timeout, 5.0))
                return True
            except Exception:
                continue
        return False

    def context_diagnostics(self, model: str) -> dict[str, object]:
        """llama-server の /props から実効コンテキスト長を取得する（失敗時は空辞書）。"""
        request = Request(self.props_endpoint, headers={"Content-Type": "application/json"}, method="GET")
        try:
            body = self._transport(request, min(self.timeout, 5.0))
            data = json.loads(body)
            if isinstance(data, dict):
                default_gen = data.get("default_generation_settings")
                if isinstance(default_gen, dict):
                    n_ctx = default_gen.get("n_ctx")
                    if isinstance(n_ctx, int) and not isinstance(n_ctx, bool) and n_ctx > 0:
                        return {"ps_loaded_context": n_ctx, "model": model}
        except Exception:
            pass
        return {}

    def chat_with_metadata(
        self,
        model: str,
        messages: list[dict[str, object]],
        options: dict[str, object] | None = None,
        tools: list[dict[str, object]] | None = None,
    ) -> ChatResponse:
        content = self.chat(model=model, messages=messages, options=options, tools=tools)
        if content is None or not isinstance(content, str):
            content = "" if content is None else str(content)
        if self._last_chat_response is not None:
            return self._last_chat_response
        return ChatResponse(
            content=content,
            attempts=getattr(self, "_last_attempts", 1),
            content_length=len(content),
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

        payload: dict[str, object] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        payload.update(_convert_options_to_llamacpp_payload(options))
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
        last_error: OllamaError | None = None
        for attempt in range(1, self.max_retries + 2):
            self._last_attempts = attempt
            try:
                response_body = self._transport(request, self.timeout)
                response = json.loads(response_body)
                if not isinstance(response, dict):
                    raise ValueError("The response body is not a JSON object.")
                choices = response.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise ValueError("The response choices is missing or empty.")
                first_choice = choices[0]
                if not isinstance(first_choice, dict):
                    raise ValueError("The response choice is not an object.")
                message = first_choice.get("message")
                if not isinstance(message, dict):
                    raise ValueError("The response message is not a JSON object.")

                raw_content_val = message.get("content")
                if raw_content_val is None:
                    raw_content = ""
                elif isinstance(raw_content_val, str):
                    raw_content = raw_content_val
                else:
                    raise ValueError("The response message content is not a string.")

                content, harmony_thinking = normalize_harmony_response(raw_content)

                raw_tool_calls = message.get("tool_calls") or []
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
                    raw_arguments = function.get("arguments")
                    if isinstance(raw_arguments, str):
                        parsed_args = json.loads(raw_arguments) if raw_arguments.strip() else {}
                    elif isinstance(raw_arguments, dict):
                        parsed_args = raw_arguments
                    else:
                        raise ValueError("A response tool call has invalid arguments.")
                    if not isinstance(name, str) or not isinstance(parsed_args, dict):
                        raise ValueError("A response tool call has invalid function data.")
                    call_id = raw_tool_call.get("id")
                    tool_calls.append(
                        ToolCall(
                            name=name,
                            arguments=parsed_args,
                            call_id=call_id if isinstance(call_id, str) else None,
                        )
                    )

                done_reason = first_choice.get("finish_reason")
                reasoning_content = message.get("reasoning_content")
                usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
                eval_count = usage.get("completion_tokens")
                prompt_eval_count = usage.get("prompt_tokens")
                timings = response.get("timings") if isinstance(response.get("timings"), dict) else {}
                predicted_ms = timings.get("predicted_ms")

                self._last_chat_response = ChatResponse(
                    content=content,
                    attempts=attempt,
                    done_reason=done_reason if isinstance(done_reason, str) else None,
                    content_length=len(content),
                    thinking_present=(
                        bool(reasoning_content)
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
                        int(predicted_ms)
                        if isinstance(predicted_ms, (int, float))
                        and not isinstance(predicted_ms, bool)
                        and predicted_ms >= 0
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
                    kind="response",
                    message=f"Invalid llama.cpp response: {error}",
                    attempts=attempt,
                )

        assert last_error is not None
        raise last_error


class HybridClient:
    """モデル名ごとに OllamaClient と LlamaCppClient へ振り分けるハイブリッドクライアント。"""

    def __init__(
        self,
        ollama_client: object,
        llamacpp_client: LlamaCppClient,
        model_backends: dict[str, str] | None = None,
    ) -> None:
        self.ollama_client = ollama_client
        self.llamacpp_client = llamacpp_client
        self.model_backends: dict[str, str] = dict(model_backends or {})
        self.timeout = getattr(ollama_client, "timeout", llamacpp_client.timeout)
        self.max_retries = getattr(ollama_client, "max_retries", llamacpp_client.max_retries)
        self.timeout_retries = getattr(
            ollama_client, "timeout_retries", llamacpp_client.timeout_retries
        )
        self._last_attempts = 0
        self._last_chat_response: ChatResponse | None = None

    def _client_for(self, model: str):
        backend = self.model_backends.get(model, "ollama")
        if backend == "llamacpp":
            active_ollama = getattr(self.ollama_client, "_active_model", None)
            unload_fn = getattr(self.ollama_client, "unload_model", None)
            if active_ollama and callable(unload_fn):
                unload_fn(active_ollama)
            return self.llamacpp_client
        return self.ollama_client

    def ping(self) -> bool:
        return bool(self.ollama_client.ping()) and bool(self.llamacpp_client.ping())

    def context_diagnostics(self, model: str) -> dict[str, object]:
        client = self._client_for(model)
        diag_fn = getattr(client, "context_diagnostics", None)
        if callable(diag_fn):
            return diag_fn(model)
        return {}

    def chat_with_metadata(
        self,
        model: str,
        messages: list[dict[str, object]],
        options: dict[str, object] | None = None,
        tools: list[dict[str, object]] | None = None,
    ) -> ChatResponse:
        client = self._client_for(model)
        if hasattr(client, "timeout"):
            client.timeout = self.timeout
        response = client.chat_with_metadata(
            model=model, messages=messages, options=options, tools=tools
        )
        self._last_attempts = getattr(client, "_last_attempts", response.attempts)
        self._last_chat_response = response
        return response

    def chat(
        self,
        model: str,
        messages: list[dict[str, object]],
        options: dict[str, object] | None = None,
        tools: list[dict[str, object]] | None = None,
    ) -> str:
        client = self._client_for(model)
        if hasattr(client, "timeout"):
            client.timeout = self.timeout
        content = client.chat(model=model, messages=messages, options=options, tools=tools)
        self._last_attempts = getattr(client, "_last_attempts", 1)
        self._last_chat_response = getattr(client, "_last_chat_response", None)
        return content
