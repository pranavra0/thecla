import json
from collections.abc import Iterator
from typing import cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from thecla.providers import AuthStatus, CodexModel, CodexProvider
from thecla.server import Providers, Settings, create_app, get_providers


class WritingBase:
    async def sample(
        self, prompt: str, *, n: int, temperature: float, max_tokens: int
    ) -> list[str]:
        assert prompt == "The coastline at dawn:"
        return ["A lighthouse."] * n


class WritingFrontier:
    def __init__(self) -> None:
        draft = "<copy gen=0 c0=0 c1=13/>"
        self.responses = iter([
            {"action": "sample", "prompt": "The coastline at dawn:", "n": 1},
            {"action": "check_copy_rate", "draft": draft},
            {"action": "submit", "draft": draft},
        ])

    async def decide(self, prompt: str, output_schema: dict[str, object]) -> str:
        return json.dumps(next(self.responses))


@pytest.fixture
def client() -> Iterator[TestClient]:
    app = create_app(Settings(frontier_provider="openai-compatible", frontier_model="test-model"))
    with TestClient(app, base_url="http://localhost") as client:
        yield client


def test_run_stream_resolves_references_and_reports_provenance(client: TestClient) -> None:
    app = cast(FastAPI, client.app)
    app.dependency_overrides[get_providers] = lambda: Providers(WritingBase(), WritingFrontier())
    with client.stream(
        "POST", "/api/run", json={"brief": "Write a sentence about the coast.", "sample_budget": 1}
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/x-ndjson"
        events = [json.loads(line) for line in response.iter_lines()]

    assert [event["type"] for event in events] == ["sampling", "samples", "checked", "result"]
    assert events[1]["samples"] == [{"id": 0, "text": "A lighthouse."}]
    assert events[2]["copy_rate"] == 1.0
    assert events[3]["text"] == "A lighthouse."
    assert events[3]["segments"] == [
        {"kind": "base", "source_id": 0, "start": 0, "end": 13, "text": "A lighthouse."}
    ]


@pytest.mark.parametrize("path", ["/api/run", "/api/auth/login"])
def test_cross_origin_writes_are_rejected(client: TestClient, path: str) -> None:
    response = client.post(path, headers={"Origin": "https://other.example"}, json={"brief": "Run"})
    assert response.status_code == 403


def test_codex_catalog_and_model_selection_for_all_draft_turns(client: TestClient) -> None:
    class FakeCodex(CodexProvider):
        def __init__(self) -> None:
            super().__init__()
            self.frontier = WritingFrontier()
            self.selected: list[str | None] = []

        async def auth_status(self) -> AuthStatus:
            return AuthStatus(state="signed_in")

        async def list_models(self) -> list[CodexModel]:
            return [CodexModel.model_validate({
                "model": "picked", "displayName": "Picked", "isDefault": False,
            })]

        async def decide(
            self, prompt: str, output_schema: dict[str, object], *, model: str | None = None
        ) -> str:
            self.selected.append(model)
            return await self.frontier.decide(prompt, output_schema)

    codex = FakeCodex()
    app = cast(FastAPI, client.app)
    app.dependency_overrides[get_providers] = lambda: Providers(WritingBase(), codex, codex)
    catalog = client.get("/api/codex/models")
    assert catalog.status_code == 200
    assert catalog.json() == [{"id": "picked", "display_name": "Picked", "is_default": False}]

    response = client.post("/api/run", json={"brief": "Draft", "codex_model": "missing"})
    assert response.status_code == 422
    assert codex.selected == []

    response = client.post("/api/run", json={"brief": "Draft", "codex_model": "picked"})
    assert response.status_code == 200
    assert json.loads(response.text.splitlines()[-1])["type"] == "result"
    assert codex.selected == ["picked"] * 3
