import asyncio
import json
from collections import deque
from pathlib import Path
from typing import cast

import httpx
import pytest

from thecla.providers import (
    CodexProvider,
    OpenAICompatibleProvider,
    ProviderError,
    VllmProvider,
)


def test_vllm_posts_sampling_parameters_and_orders_choices() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"index": 1, "text": "second"},
                    {"index": 0, "text": "first"},
                ]
            },
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            provider = VllmProvider(client, "http://model.test/v1/", "base", "secret")
            assert await provider.sample("p", n=2, temperature=0.6, max_tokens=91) == [
                "first",
                "second",
            ]

    asyncio.run(run())
    request = requests[0]
    assert request.url == "http://model.test/v1/completions"
    assert request.headers["authorization"] == "Bearer secret"
    assert request.read() == (
        b'{"model":"base","prompt":"p","n":2,"temperature":0.6,'
        b'"top_p":0.95,"max_tokens":91}'
    )


def test_vllm_wraps_http_and_invalid_choice_errors() -> None:
    async def request_error() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(503))
        ) as client:
            provider = VllmProvider(client, "http://model.test", "base")
            with pytest.raises(ProviderError, match="vLLM completions request failed"):
                await provider.sample("p", n=1, temperature=0, max_tokens=3)

    async def shape_error() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={"choices": [{"index": 0, "text": "a"}]})
            )
        ) as client:
            provider = VllmProvider(client, "http://model.test", "base")
            with pytest.raises(ProviderError, match="invalid number"):
                await provider.sample("p", n=2, temperature=0, max_tokens=3)

    asyncio.run(request_error())
    asyncio.run(shape_error())


def test_openai_compatible_uses_strict_json_schema() -> None:
    requests: list[httpx.Request] = []
    schema: dict[str, object] = {"type": "object", "properties": {"ok": {"type": "boolean"}}}

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"ok":true}'}}]},
        )

    async def run() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            return await OpenAICompatibleProvider(
                client, "http://frontier.test/v1", "frontier"
            ).decide("decide", schema)

    assert asyncio.run(run()) == '{"ok":true}'
    request = requests[0]
    assert request.url == "http://frontier.test/v1/chat/completions"
    assert request.read() == (
        b'{"model":"frontier","messages":[{"role":"user","content":"decide"}],'
        b'"response_format":{"type":"json_schema","json_schema":{"name":"decision",'
        b'"strict":true,"schema":{"type":"object","properties":{"ok":{"type":"boolean"}}}}}}'
    )


def test_openai_compatible_reports_transport_and_missing_content() -> None:
    async def transport_error() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(401))
        ) as client:
            provider = OpenAICompatibleProvider(client, "http://frontier.test", "frontier")
            with pytest.raises(ProviderError, match="chat request failed"):
                await provider.decide("decide", {})

    async def malformed_response() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"choices": []}))
        ) as client:
            provider = OpenAICompatibleProvider(client, "http://frontier.test", "frontier")
            with pytest.raises(ProviderError, match="no assistant content"):
                await provider.decide("decide", {})

    asyncio.run(transport_error())
    asyncio.run(malformed_response())

class _FakeCodexProcess:
    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []
        self.stdout = self._Stdout()
        self.stdin = self._Stdin(self)
        self.returncode: int | None = None
        self.turn_number = 0

    class _Stdout:
        def __init__(self) -> None:
            self.lines: deque[bytes] = deque()

        async def readline(self) -> bytes:
            return self.lines.popleft()

    class _Stdin:
        def __init__(self, process: "_FakeCodexProcess") -> None:
            self.process = process
            self.request: dict[str, object] | None = None

        def write(self, data: bytes) -> None:
            self.request = json.loads(data)

        async def drain(self) -> None:
            request = self.request
            if request is None or "id" not in request:
                return
            self.process.requests.append(request)
            method = request["method"]
            if method == "account/login/start":
                result: dict[str, object] = {
                    "verificationUrl": "https://auth.openai.com/codex/device",
                    "userCode": "ABCD-EFGH",
                }
            elif method == "account/read":
                result = {"account": {"type": "chatgpt"}}
            elif method == "model/list":
                params = cast(dict[str, object], request["params"])
                assert params["includeHidden"] is False
                if params["cursor"] is None:
                    result = {
                        "data": [{"model": "default", "displayName": "Default", "isDefault": True}],
                        "nextCursor": "second",
                    }
                else:
                    assert params["cursor"] == "second"
                    result = {
                        "data": [{"model": "other", "displayName": "Other", "isDefault": False}],
                        "nextCursor": None,
                    }
            elif method == "thread/start":
                result = {"thread": {"id": f"thread-{self.process.turn_number + 1}"}}
            elif method == "turn/start":
                self.process.turn_number += 1
                turn_id = f"turn-{self.process.turn_number}"
                result = {"turn": {"id": turn_id}}
                self.process.stdout.lines.extend(
                    [
                        *(
                            json.dumps(
                                {
                                    "method": "item/completed",
                                    "params": {
                                        "turnId": turn_id,
                                        "item": {
                                            "type": "agentMessage",
                                            "phase": phase,
                                            "text": text,
                                        },
                                    },
                                }
                            ).encode() + b"\n"
                            for phase, text in (
                                ("commentary", "Working…"),
                                ("final_answer", f"answer-{self.process.turn_number}"),
                            )
                        ),
                        json.dumps(
                            {
                                "method": "turn/completed",
                                "params": {
                                    "threadId": f"thread-{self.process.turn_number}",
                                    "turn": {
                                        "id": turn_id,
                                        "status": "completed",
                                        "items": [],
                                    },
                                },
                            }
                        ).encode()
                        + b"\n",
                    ]
                )
            else:
                result = {}
            self.process.stdout.lines.appendleft(
                json.dumps({"id": request["id"], "result": result}).encode() + b"\n"
            )

    def terminate(self) -> None:
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = -9

    async def wait(self) -> int:
        return self.returncode or 0


def test_codex_app_server_device_login_and_fresh_schema_constrained_turns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    process = _FakeCodexProcess()
    args: list[tuple[object, ...]] = []

    async def spawn(*argv: object, **kwargs: object) -> _FakeCodexProcess:
        args.append(argv)
        environment = cast(dict[str, str], kwargs["env"])
        assert environment["CODEX_HOME"] == str(tmp_path)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    schemas: list[dict[str, object]] = [
        {"type": "object", "properties": {"result": {"type": "string"}}},
        {"type": "object", "properties": {"result": {"type": "integer"}}},
    ]

    async def run() -> None:
        provider = CodexProvider(model="default", executable="codex", home=tmp_path)
        challenge = await provider.login()
        assert challenge.verification_url == "https://auth.openai.com/codex/device"
        assert challenge.user_code == "ABCD-EFGH"
        assert (await provider.auth_status()).state == "signed_in"
        models = await provider.list_models()
        assert [(model.id, model.display_name, model.is_default) for model in models] == [
            ("default", "Default", True),
            ("other", "Other", False),
        ]
        assert await provider.decide("one", schemas[0], model="other") == "answer-1"
        assert await provider.decide("two", schemas[1]) == "answer-2"
        await provider.aclose()

    asyncio.run(run())
    assert args[0][:4] == ("codex", "app-server", "--listen", "stdio://")
    assert "--disable" in args[0]
    assert 'default_permissions="thecla"' in args[0]
    assert (
        'permissions={thecla={filesystem={":workspace_roots"={"."="read"}},'
        'network={enabled=false}}}'
    ) in args[0]
    initialize = cast(dict[str, object], process.requests[0]["params"])
    assert cast(dict[str, object], initialize["capabilities"])["experimentalApi"] is True
    turns = [request for request in process.requests if request["method"] == "turn/start"]
    turn_params = [cast(dict[str, object], request["params"]) for request in turns]
    assert [params["outputSchema"] for params in turn_params] == schemas
    assert [params["model"] for params in turn_params] == ["other", "default"]
    assert all("sandboxPolicy" not in params for params in turn_params)
    threads = [request for request in process.requests if request["method"] == "thread/start"]
    thread_params = [cast(dict[str, object], request["params"]) for request in threads]
    assert [params["ephemeral"] for params in thread_params] == [True, True]
    assert [params["model"] for params in thread_params] == ["other", "default"]
    assert all(params["environments"] == [] for params in thread_params)
    assert all("sandbox" not in params for params in thread_params)
    unsubscribes = [
        request for request in process.requests if request["method"] == "thread/unsubscribe"
    ]
    assert len(unsubscribes) == 2
