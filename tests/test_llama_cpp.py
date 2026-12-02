import json
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from werewolf.cli import build_parser
from werewolf.llama_cpp import LlamaCppClient
from werewolf.ollama import OllamaError


def test_llamacpp_chat_and_options_conversion() -> None:
    captured_payloads: list[dict[str, object]] = []

    def fake_transport(request: Request, timeout: float) -> bytes:
        assert request.full_url == "http://localhost:8080/v1/chat/completions"
        assert request.data is not None
        captured_payloads.append(json.loads(request.data.decode("utf-8")))
        return json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "投票先はPlayer 2にします。",
                            "reasoning_content": "Player 2の発言が矛盾している。",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 15},
                "timings": {"predicted_ms": 250.5},
            }
        ).encode("utf-8")

    client = LlamaCppClient(base_url="http://localhost:8080", transport=fake_transport)
    res = client.chat_with_metadata(
        model="local-gguf",
        messages=[{"role": "user", "content": "投票先を決めてください。"}],
        options={
            "temperature": 0.6,
            "num_predict": 256,
            "num_ctx": 8192,
            "thinking": False,
            "format": "json",
            "seed": 42,
        },
    )

    assert res.content == "投票先はPlayer 2にします。"
    assert res.done_reason == "stop"
    assert res.thinking_present is True
    assert res.prompt_eval_count == 120
    assert res.eval_count == 15
    assert res.eval_duration_ms == 250

    sent = captured_payloads[0]
    assert sent["model"] == "local-gguf"
    assert sent["max_tokens"] == 256
    assert "num_ctx" not in sent
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["response_format"] == {"type": "json_object"}
    assert sent["temperature"] == 0.6
    assert sent["seed"] == 42


def test_llamacpp_tool_calls_parsing() -> None:
    def fake_transport(request: Request, timeout: float) -> bytes:
        return json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "claim_role",
                                        "arguments": '{"role": "seer"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ).encode("utf-8")

    client = LlamaCppClient(transport=fake_transport)
    res = client.chat_with_metadata(
        model="local-gguf",
        messages=[{"role": "user", "content": "COしてください"}],
    )
    assert res.content == ""
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].name == "claim_role"
    assert res.tool_calls[0].arguments == {"role": "seer"}
    assert res.tool_calls[0].call_id == "call_1"


def test_llamacpp_ping_and_context_diagnostics() -> None:
    def fake_transport(request: Request, timeout: float) -> bytes:
        if request.full_url.endswith("/health"):
            return b'{"status":"ok"}'
        if request.full_url.endswith("/props"):
            return json.dumps({"default_generation_settings": {"n_ctx": 16384}}).encode("utf-8")
        raise AssertionError(f"Unexpected URL: {request.full_url}")

    client = LlamaCppClient(transport=fake_transport)
    assert client.ping() is True
    diag = client.context_diagnostics("local-gguf")
    assert diag["ps_loaded_context"] == 16384


def test_llamacpp_non_retryable_http_error() -> None:
    attempts = 0

    def fake_transport(request: Request, timeout: float) -> bytes:
        nonlocal attempts
        attempts += 1
        raise HTTPError(
            url=request.full_url,
            code=404,
            msg="Not Found",
            hdrs=None,  # type: ignore[arg-type]
            fp=None,
        )

    client = LlamaCppClient(max_retries=2, transport=fake_transport)
    with pytest.raises(OllamaError) as exc_info:
        client.chat(model="missing-model", messages=[{"role": "user", "content": "hi"}])
    assert exc_info.value.kind == "http"
    assert exc_info.value.status_code == 404


def test_cli_parser_supports_llamacpp_mode() -> None:
    parser = build_parser()
    args = parser.parse_args(["--mode", "llamacpp", "--llamacpp-url", "http://127.0.0.1:8081"])
    assert args.mode == "llamacpp"
    assert args.llamacpp_url == "http://127.0.0.1:8081"


def test_hybrid_client_routes_by_model_backend() -> None:
    from werewolf.llama_cpp import HybridClient
    from werewolf.ollama import OllamaClient

    ollama_calls: list[str] = []
    llamacpp_calls: list[str] = []

    def fake_ollama_transport(request: Request, timeout: float) -> bytes:
        if request.full_url.endswith("/api/tags"):
            return b'{"models":[]}'
        payload = json.loads(request.data.decode("utf-8"))  # type: ignore[union-attr]
        if payload.get("keep_alive") != 0:
            ollama_calls.append(payload["model"])
        return json.dumps({"message": {"content": "ollama reply"}, "done_reason": "stop"}).encode("utf-8")

    def fake_llamacpp_transport(request: Request, timeout: float) -> bytes:
        if request.full_url.endswith("/health"):
            return b'{"status":"ok"}'
        payload = json.loads(request.data.decode("utf-8"))  # type: ignore[union-attr]
        llamacpp_calls.append(payload["model"])
        return json.dumps(
            {"choices": [{"message": {"content": "llamacpp reply"}, "finish_reason": "stop"}]}
        ).encode("utf-8")

    hybrid = HybridClient(
        ollama_client=OllamaClient(transport=fake_ollama_transport),
        llamacpp_client=LlamaCppClient(transport=fake_llamacpp_transport),
        model_backends={"gguf-model": "llamacpp"},
    )
    assert hybrid.ping() is True
    assert hybrid.chat(model="ollama-model-1", messages=[{"role": "user", "content": "hi"}]) == "ollama reply"
    assert hybrid.chat(model="gguf-model", messages=[{"role": "user", "content": "hi"}]) == "llamacpp reply"
    assert ollama_calls == ["ollama-model-1"]
    assert llamacpp_calls == ["gguf-model"]


def test_nine_players_config_and_game_setup(tmp_path) -> None:
    from werewolf.setup import create_game

    players_data = {
        "players": [
            {"name": f"Player {i}", "model": f"ollama-m{i}"}
            for i in range(1, 9)
        ]
        + [{"name": "Player 9", "model": "gguf-m9", "backend": "llamacpp"}]
    }
    cfg_path = tmp_path / "players9.json"
    cfg_path.write_text(json.dumps(players_data), encoding="utf-8")

    state = create_game(seed=42, config_path=cfg_path)
    assert len(state.players) == 9
    assert state.players[8].backend == "llamacpp"
    assert state.players[0].backend is None


def test_cli_parser_supports_hybrid_mode() -> None:
    parser = build_parser()
    args = parser.parse_args(["--mode", "hybrid", "--llamacpp-url", "http://127.0.0.1:8080"])
    assert args.mode == "hybrid"
    assert args.llamacpp_url == "http://127.0.0.1:8080"


def test_hybrid_client_unloads_ollama_model_on_switch() -> None:
    from werewolf.llama_cpp import HybridClient
    from werewolf.ollama import OllamaClient

    ollama_requests: list[dict[str, object]] = []

    def fake_ollama_transport(request: Request, timeout: float) -> bytes:
        payload = json.loads(request.data.decode("utf-8"))  # type: ignore[union-attr]
        ollama_requests.append(payload)
        return json.dumps({"message": {"content": "ok"}, "done_reason": "stop"}).encode("utf-8")

    def fake_llamacpp_transport(request: Request, timeout: float) -> bytes:
        return json.dumps(
            {"choices": [{"message": {"content": "gguf ok"}, "finish_reason": "stop"}]}
        ).encode("utf-8")

    hybrid = HybridClient(
        ollama_client=OllamaClient(transport=fake_ollama_transport, unload_on_switch=True),
        llamacpp_client=LlamaCppClient(transport=fake_llamacpp_transport),
        model_backends={"lnkling2Mini-26b-A3b": "llamacpp"},
    )
    hybrid.chat(model="ollama-a", messages=[{"role": "user", "content": "1"}])
    hybrid.chat(model="ollama-b", messages=[{"role": "user", "content": "2"}])
    hybrid.chat(model="lnkling2Mini-26b-A3b", messages=[{"role": "user", "content": "3"}])

    unload_calls = [req for req in ollama_requests if req.get("keep_alive") == 0]
    assert [req["model"] for req in unload_calls] == ["ollama-a", "ollama-b"]
