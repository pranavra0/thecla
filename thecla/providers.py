from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import suppress
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, Field, ValidationError


class ProviderError(RuntimeError):
    """A provider could not complete a valid request."""


class AuthStatus(BaseModel):
    state: Literal["signed_in", "signed_out", "not_required", "unavailable"]
    message: str | None = None


class LoginChallenge(BaseModel):
    verification_url: str
    user_code: str


class CodexModel(BaseModel):
    id: str = Field(validation_alias="model", min_length=1)
    display_name: str = Field(validation_alias="displayName")
    is_default: bool = Field(validation_alias="isDefault")


class Usage(BaseModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    context_window: int | None = Field(default=None, gt=0)


def _completion_usage(body: object) -> Usage | None:
    if not isinstance(body, dict) or not isinstance(raw := body.get("usage"), dict):
        return None
    details = raw.get("prompt_tokens_details")
    try:
        return Usage(
            input_tokens=raw.get("prompt_tokens"),
            output_tokens=raw.get("completion_tokens"),
            cached_input_tokens=details.get("cached_tokens") if isinstance(details, dict) else None,
        )
    except ValidationError:
        return None


def _versioned_url(base_url: str, suffix: str) -> str:
    root = base_url.rstrip("/")
    if not root.endswith("/v1"):
        root += "/v1"
    return f"{root}/{suffix.lstrip('/')}"


def _auth_headers(api_key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


class VllmProvider:
    """vLLM OpenAI-compatible text-completions client."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        seed: int | None = None,
        top_p: float = 0.95,
    ) -> None:
        self.client = client
        self.url = _versioned_url(base_url, "completions")
        self.model = model
        self.api_key = api_key
        self.seed = seed
        self.top_p = top_p
        self.completion_metadata: list[dict[str, object]] = []
        self.usage: Usage | None = None

    async def sample(
        self, prompt: str, *, n: int, temperature: float, max_tokens: int
    ) -> list[str]:
        self.usage = None
        self.completion_metadata = []
        payload = {
            "model": self.model,
            "prompt": prompt,
            "n": n,
            "temperature": temperature,
            "top_p": self.top_p,
            "max_tokens": max_tokens,
        }
        if self.seed is not None:
            payload["seed"] = self.seed
        try:
            response = await self.client.post(
                self.url, json=payload, headers=_auth_headers(self.api_key)
            )
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError(f"vLLM completions request failed: {exc}") from exc

        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or len(choices) != n:
            raise ProviderError("vLLM returned an invalid number of completion choices")
        ordered: list[str | None] = [None] * n
        for choice in choices:
            if not isinstance(choice, dict):
                raise ProviderError("vLLM returned a malformed completion choice")
            index, text = choice.get("index"), choice.get("text")
            if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < n:
                raise ProviderError("vLLM returned an invalid completion index")
            if ordered[index] is not None or not isinstance(text, str):
                raise ProviderError("vLLM returned duplicate or invalid completion choices")
            ordered[index] = text
        if any(text is None for text in ordered):
            raise ProviderError("vLLM returned incomplete completion choices")
        self.completion_metadata = [
            {"index": choice["index"], "finish_reason": choice.get("finish_reason"),
             "stop_reason": choice.get("stop_reason")}
            for choice in sorted(choices, key=lambda item: item["index"])
        ]
        self.usage = _completion_usage(body)
        return [text for text in ordered if text is not None]


class OpenAICompatibleProvider:
    """Frontier chat-completions client with strict JSON-schema output."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        model: str,
        api_key: str | None = None,
    ) -> None:
        self.client = client
        self.url = _versioned_url(base_url, "chat/completions")
        self.model = model
        self.api_key = api_key
        self.usage: Usage | None = None

    async def decide(self, prompt: str, output_schema: dict[str, object]) -> str:
        self.usage = None
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "decision",
                    "strict": True,
                    "schema": output_schema,
                },
            },
        }
        try:
            response = await self.client.post(
                self.url, json=payload, headers=_auth_headers(self.api_key)
            )
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError(f"OpenAI-compatible chat request failed: {exc}") from exc
        try:
            content = body["choices"][0]["message"]["content"]
        except (TypeError, KeyError, IndexError) as exc:
            raise ProviderError("OpenAI-compatible provider returned no assistant content") from exc
        if not isinstance(content, str):
            raise ProviderError("OpenAI-compatible provider returned non-text assistant content")
        self.usage = _completion_usage(body)
        return content


class CodexProvider:
    """Official Codex app-server client using its managed ChatGPT subscription auth."""

    def __init__(
        self,
        model: str | None = None,
        executable: str = "codex",
        home: Path | None = None,
        *,
        effort: str | None = None,
        turn_timeout: float = 180,
    ) -> None:
        self.model = model
        self.executable = executable
        self.effort = effort
        self.turn_timeout = turn_timeout
        self.usage: Usage | None = None
        default_home = Path.home() / ".local/share/thecla/codex"
        configured_home = os.environ.get("THECLA_CODEX_HOME")
        self.home = Path(home) if home is not None else Path(configured_home or default_home)
        self._process: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._request_id = 0
        self._device_login_pending = False
        self._last_auth_reload = 0.0
        self._closed = False

    async def _start(self) -> asyncio.subprocess.Process:
        if self._closed:
            raise ProviderError("Codex provider is closed")
        if self._process is not None and self._process.returncode is None:
            return self._process
        try:
            self.home.mkdir(mode=0o700, parents=True, exist_ok=True)
            workspace = self.home / "workspace"
            workspace.mkdir(exist_ok=True)
        except OSError as exc:
            raise ProviderError(f"Could not prepare isolated Codex home: {exc}") from exc
        env = os.environ.copy()
        env["HOME"] = str(self.home)
        env["CODEX_HOME"] = str(self.home)
        # Do not inherit API-key authentication or a user's normal Codex state.
        for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"):
            env.pop(key, None)
        try:
            self._process = await asyncio.create_subprocess_exec(
                self.executable,
                "app-server",
                "--listen",
                "stdio://",
                "-c",
                'model_provider="openai"',
                "-c",
                "mcp_servers={}",
                "-c",
                'cli_auth_credentials_store="file"',
                "-c",
                'approval_policy="never"',
                "-c",
                'default_permissions="thecla"',
                "-c",
                'permissions={thecla={filesystem={":workspace_roots"={"."="read"}},'
                'network={enabled=false}}}',
                "--disable",
                "shell_tool",
                "--disable",
                "unified_exec",
                "--disable",
                "plugins",
                "--disable",
                "multi_agent_v2",
                "-c",
                'web_search="disabled"',
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                cwd=workspace,
                limit=1024 * 1024,
                env=env,
            )
            await self._rpc(
                "initialize",
                {
                    "clientInfo": {"name": "thecla", "title": "Thecla", "version": "0.1.0"},
                    "capabilities": {
                        "experimentalApi": True,
                        "optOutNotificationMethods": ["item/agentMessage/delta"],
                    },
                },
            )
            await self._notify("initialized", {})
            return self._process
        except asyncio.CancelledError:
            await asyncio.shield(self._stop_process())
            raise
        except (OSError, ProviderError) as exc:
            await self._stop_process()
            raise ProviderError(f"Could not start Codex app-server: {exc}") from exc

    async def _notify(self, method: str, params: dict[str, object]) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise ProviderError("Codex app-server is not running")
        process.stdin.write((json.dumps({"method": method, "params": params}) + "\n").encode())
        try:
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionError) as exc:
            raise ProviderError("Codex app-server closed its input") from exc

    async def _rpc(self, method: str, params: dict[str, object]) -> dict[str, object]:
        process = self._process
        if process is None or process.stdin is None or process.stdout is None:
            raise ProviderError("Codex app-server is not running")
        self._request_id += 1
        request_id = self._request_id
        request = {"id": request_id, "method": method, "params": params}
        process.stdin.write((json.dumps(request) + "\n").encode())
        try:
            await process.stdin.drain()
            while True:
                line = await asyncio.wait_for(process.stdout.readline(), timeout=30)
                if not line:
                    raise ProviderError("Codex app-server exited unexpectedly")
                try:
                    message = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ProviderError("Codex app-server sent invalid protocol data") from exc
                if not isinstance(message, dict):
                    raise ProviderError("Codex app-server sent an invalid protocol message")
                if message.get("id") == request_id:
                    if "error" in message:
                        error = message["error"]
                        detail = error.get("message") if isinstance(error, dict) else None
                        detail = detail or "request failed"
                        raise ProviderError(f"Codex {method} failed: {detail}")
                    result = message.get("result")
                    if not isinstance(result, dict):
                        raise ProviderError(f"Codex {method} returned an invalid response")
                    return result
                if "method" in message and "id" in message:
                    await self._deny_request(message["id"])
                elif message.get("method") == "account/login/completed":
                    self._device_login_pending = False
        except TimeoutError as exc:
            raise ProviderError(f"Codex {method} timed out") from exc
        except (BrokenPipeError, ConnectionError) as exc:
            raise ProviderError("Codex app-server closed its input") from exc

    async def auth_status(self) -> AuthStatus:
        async with self._lock:
            was_running = self._process is not None and self._process.returncode is None
            try:
                await self._start()
                result = await self._rpc("account/read", {"refreshToken": False})
                account = result.get("account")
                if isinstance(account, dict) and account.get("type") == "chatgpt":
                    self._device_login_pending = False
                    return AuthStatus(state="signed_in", message=None)
                if (
                    was_running
                    and not self._device_login_pending
                    and time.monotonic() - self._last_auth_reload >= 15
                ):
                    await self._stop_process()
                    await self._start()
                    result = await self._rpc("account/read", {"refreshToken": False})
                    self._last_auth_reload = time.monotonic()
                    account = result.get("account")
                    if isinstance(account, dict) and account.get("type") == "chatgpt":
                        return AuthStatus(state="signed_in", message=None)
            except asyncio.CancelledError:
                await asyncio.shield(self._stop_process())
                raise
            except ProviderError as exc:
                return AuthStatus(state="unavailable", message=str(exc))
            return AuthStatus(state="signed_out", message=None)

    async def login(self) -> LoginChallenge:
        async with self._lock:
            try:
                await self._start()
                response = await self._rpc("account/login/start", {"type": "chatgptDeviceCode"})
            except asyncio.CancelledError:
                await asyncio.shield(self._stop_process())
                raise
            except ProviderError as exc:
                raise ProviderError(f"Could not start ChatGPT device-code login: {exc}") from exc
            url, code = response.get("verificationUrl"), response.get("userCode")
            expected_url = "https://auth.openai.com/codex/device"
            if url != expected_url or not isinstance(code, str) or not code:
                raise ProviderError("Codex did not return a device-code login challenge")
            self._device_login_pending = True
            return LoginChallenge(verification_url=expected_url, user_code=code)

    async def list_models(self) -> list[CodexModel]:
        async with self._lock:
            await self._start()
            models: dict[str, CodexModel] = {}
            cursor: str | None = None
            seen_cursors: set[str] = set()
            while True:
                page = await self._rpc("model/list", {"includeHidden": False, "cursor": cursor})
                data = page.get("data")
                if not isinstance(data, list):
                    raise ProviderError("Codex returned an invalid model list")
                try:
                    for item in data:
                        model = CodexModel.model_validate(item)
                        models.setdefault(model.id, model)
                except ValidationError as exc:
                    raise ProviderError("Codex returned an invalid model entry") from exc
                next_cursor = page.get("nextCursor")
                if next_cursor is None:
                    return list(models.values())
                if not isinstance(next_cursor, str) or next_cursor in seen_cursors:
                    raise ProviderError("Codex returned an invalid model list cursor")
                cursor = next_cursor
                seen_cursors.add(cursor)

    async def decide(
        self, prompt: str, output_schema: dict[str, object], *, model: str | None = None
    ) -> str:
        selected_model = model if model is not None else self.model
        async with self._lock:
            self.usage = None
            try:
                await self._start()
                account_result = await self._rpc("account/read", {"refreshToken": False})
                account = account_result.get("account")
                if not isinstance(account, dict) or account.get("type") != "chatgpt":
                    raise ProviderError(
                        "Sign in to Codex with ChatGPT; API-key auth is not supported."
                    )
                workspace = self.home / "workspace"
                params: dict[str, object] = {
                    "cwd": str(workspace),
                    "ephemeral": True,
                    "environments": [],
                    "approvalPolicy": "never",
                    "baseInstructions": (
                        "Respond with the requested JSON object only. Do not use any tools, "
                        "execute commands, access files, or access the network."
                    ),
                }
                if selected_model:
                    params["model"] = selected_model
                thread = await self._rpc("thread/start", params)
                thread_obj = thread.get("thread")
                if not isinstance(thread_obj, dict) or not isinstance(thread_obj.get("id"), str):
                    raise ProviderError("Codex did not return a thread identifier")
                thread_id = thread_obj["id"]
                start: dict[str, object] = {
                    "threadId": thread_id,
                    "input": [{"type": "text", "text": prompt}],
                    "approvalPolicy": "never",
                    "outputSchema": output_schema,
                }
                if selected_model:
                    start["model"] = selected_model
                if self.effort:
                    start["effort"] = self.effort
                started = await self._rpc("turn/start", start)
                turn = started.get("turn")
                if not isinstance(turn, dict) or not isinstance(turn.get("id"), str):
                    raise ProviderError("Codex did not return a turn identifier")
                try:
                    async with asyncio.timeout(self.turn_timeout):
                        answer = await self._read_turn(turn["id"])
                except TimeoutError as exc:
                    raise ProviderError("Codex inference timed out") from exc
                await self._rpc("thread/unsubscribe", {"threadId": thread_id})
                return answer
            except asyncio.CancelledError:
                await asyncio.shield(self._stop_process())
                raise
            except ProviderError:
                await self._stop_process()
                raise
            except Exception as exc:
                await self._stop_process()
                raise ProviderError(f"Codex inference failed: {exc}") from exc

    async def _read_turn(self, turn_id: str) -> str:
        process = self._process
        if process is None or process.stdout is None:
            raise ProviderError("Codex app-server is not running")
        answer: str | None = None
        while True:
            line = await process.stdout.readline()
            if not line:
                raise ProviderError("Codex app-server exited during inference")
            try:
                message = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ProviderError("Codex app-server sent invalid protocol data") from exc
            if not isinstance(message, dict):
                raise ProviderError("Codex app-server sent an invalid protocol message")
            if "method" in message and "id" in message:
                await self._deny_request(message["id"])
                continue
            method = message.get("method")
            params = message.get("params")
            if not isinstance(params, dict):
                continue
            if method == "thread/tokenUsage/updated" and params.get("turnId") == turn_id:
                usage = params.get("tokenUsage")
                if isinstance(usage, dict) and isinstance(total := usage.get("total"), dict):
                    with suppress(ValidationError):
                        self.usage = Usage(
                            input_tokens=total.get("inputTokens"),
                            output_tokens=total.get("outputTokens"),
                            cached_input_tokens=total.get("cachedInputTokens"),
                            context_window=usage.get("modelContextWindow"),
                        )
                continue
            if method == "item/completed" and params.get("turnId") == turn_id:
                item = params.get("item")
                if (
                    isinstance(item, dict)
                    and item.get("type") == "agentMessage"
                    and item.get("phase") in (None, "final_answer")
                    and isinstance(item.get("text"), str)
                ):
                    answer = item["text"]
                continue
            if method == "turn/completed":
                completed = params.get("turn")
                if not isinstance(completed, dict) or completed.get("id") != turn_id:
                    continue
                if completed.get("status") != "completed":
                    error = completed.get("error")
                    detail = error.get("message") if isinstance(error, dict) else None
                    raise ProviderError(
                        f"Codex turn did not complete: {detail or 'request failed'}"
                    )
                if not answer:
                    raise ProviderError("Codex returned no assistant text")
                return answer

    async def _deny_request(self, request_id: object) -> None:
        process = self._process
        if process is None or process.stdin is None:
            return
        error = {"code": -32000, "message": "Thecla does not permit server tools or approvals"}
        process.stdin.write((json.dumps({"id": request_id, "error": error}) + "\n").encode())
        await process.stdin.drain()

    async def _stop_process(self) -> None:
        process, self._process = self._process, None
        self._device_login_pending = False
        if process is None or process.returncode is not None:
            return
        with suppress(ProcessLookupError):
            process.terminate()
        try:
            await asyncio.wait_for(process.wait(), timeout=3)
        except TimeoutError:
            with suppress(ProcessLookupError):
                process.kill()
            await process.wait()

    async def aclose(self) -> None:
        async with self._lock:
            self._closed = True
            await asyncio.shield(self._stop_process())
