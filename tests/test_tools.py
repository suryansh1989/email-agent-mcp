"""Tests for FastMCP tool adapters.

The service layer is mocked so these tests never use network, credentials, or a
live Azure AI Search datasource.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock

import pytest
from pydantic import SecretStr

import rfi_ingest_v1_mcp as tools


class ServiceDouble:
    """Dynamic async service mock that supports any adapter service method."""

    def __init__(
        self,
        *,
        return_value: dict[str, Any] | None = None,
        side_effect: Exception | None = None,
    ) -> None:
        self.return_value = return_value if return_value is not None else {"ok": True}
        self.side_effect = side_effect
        self.mocks: dict[str, AsyncMock] = {}

    def __getattr__(self, name: str) -> AsyncMock:
        mock = AsyncMock(return_value=self.return_value)
        if self.side_effect is not None:
            mock.side_effect = self.side_effect
        self.mocks[name] = mock
        return mock

    def awaited_mocks(self) -> list[tuple[str, AsyncMock]]:
        return [
            (name, mock)
            for name, mock in self.mocks.items()
            if mock.await_count > 0
        ]


def _secret(value: str = "secret-value") -> SecretStr:
    return SecretStr(value)


def _argument_for(name: str) -> Any:
    values: dict[str, Any] = {
        "search_endpoint": "https://search.example.test",
        "embedding_endpoint": (
            "https://embedding.example.test/openai/deployments/embed/embeddings"
        ),
        "search_api_key": _secret("search-key"),
        "embedding_api_key": _secret("embedding-key"),
        "search_index_name": "rfi-articles",
        "search_api_version": "2024-07-01",
        "embedding_api_version": "2024-06-01",
        "embedding_auth_header": "Ocp-Apim-Subscription-Key",
        "resource_type": "catalog",
        "resource_id": "doc-1",
        "query": "policy",
        "text": "Text to embed.",
        "document_id": "doc-1",
        "document_name": "Example document",
        "description": "Example catalog description.",
        "topics": ["topic-a", "topic-b"],
        "questions_it_answers": ["What is the policy?"],
        "does_not_cover": ["Unrelated topics"],
        "access_groups": ["group-a"],
        "sharepoint_url": "https://sharepoint.example.test/sites/docs/doc-1",
        "last_modified": "2025-01-01T00:00:00Z",
        "doc_type": "policy",
        "department": "Engineering",
        "authority": "Knowledge Management",
        "include_inactive": False,
        "offset": 0,
        "limit": 2,
        "response_format": "concise",
        "max_chars": 1000,
        "max_text_chars": 1000,
        "timeout_seconds": 5,
    }
    if name in values:
        return values[name]
    if "api_key" in name or "token" in name or "password" in name or "secret" in name:
        return _secret(f"{name}-secret")
    if name.endswith("_ids") or name in {"ids", "document_ids", "resource_ids"}:
        return ["doc-1"]
    if name.endswith("_id") or name == "id":
        return "doc-1"
    if (
        name.startswith("include_")
        or name.startswith("allow_")
        or name.startswith("hard_")
        or name.startswith("dry_")
        or name in {"delete", "confirm", "deactivate"}
    ):
        return False
    if (
        name.endswith("_seconds")
        or name.startswith("max_")
        or name in {"offset", "limit", "cursor", "top", "skip"}
    ):
        return 1
    if (
        name.endswith("_groups")
        or name.endswith("_topics")
        or name.endswith("_questions")
        or name in {"topics", "questions", "rows"}
    ):
        return [f"{name}-value"]
    return f"{name}-value"


def _kwargs_for(tool_func: Callable[..., Any]) -> dict[str, Any]:
    signature = inspect.signature(tool_func)
    return {
        name: _argument_for(name)
        for name, parameter in signature.parameters.items()
        if parameter.kind
        in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        }
    }


PLANNED_TOOL_CASES: list[tuple[str, Callable[..., Any]]] = [
    ("create_resource", tools.create_resource),
    ("delete_document_rows", tools.delete_document_rows),
    ("embed_text", tools.embed_text),
    ("get_resource", tools.get_resource),
    ("list_resources", tools.list_resources),
    ("upsert_catalog_row", tools.upsert_catalog_row),
]


@pytest.mark.parametrize(("tool_name", "tool_func"), PLANNED_TOOL_CASES)
async def test_planned_tools_return_success_envelope(
    monkeypatch: pytest.MonkeyPatch,
    tool_name: str,
    tool_func: Callable[..., Any],
) -> None:
    service_double = ServiceDouble(
        return_value={
            "tool": tool_name,
            "document_id": "doc-1",
            "truncated": False,
        }
    )
    monkeypatch.setattr(tools, "service", service_double)

    result = await tool_func(**_kwargs_for(tool_func))

    assert result["status"] == "success"
    assert result["tool"] == tool_name
    assert result["document_id"] == "doc-1"
    assert result["truncated"] is False

    awaited = service_double.awaited_mocks()
    assert awaited, f"{tool_name} did not call the service layer"
    _, service_mock = awaited[0]
    call_kwargs = service_mock.await_args.kwargs
    for key in ("search_api_key", "embedding_api_key"):
        if key in call_kwargs:
            assert isinstance(call_kwargs[key], str)
            assert not isinstance(call_kwargs[key], SecretStr)


@pytest.mark.parametrize(
    ("tool_name", "tool_func"),
    [
        ("get_resource", tools.get_resource),
        ("create_resource", tools.create_resource),
    ],
)
async def test_tools_return_failure_envelope_when_service_raises(
    monkeypatch: pytest.MonkeyPatch,
    tool_name: str,
    tool_func: Callable[..., Any],
) -> None:
    service_double = ServiceDouble(
        side_effect=RuntimeError(f"{tool_name} failed; update the inputs.")
    )
    monkeypatch.setattr(tools, "service", service_double)

    result = await tool_func(**_kwargs_for(tool_func))

    assert result["status"] == "failed"
    assert result["message"] == f"{tool_name} failed; update the inputs."

    awaited = service_double.awaited_mocks()
    assert awaited, f"{tool_name} did not call the service layer"


async def test_test_connection_returns_success_envelope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service_double = ServiceDouble(
        return_value={
            "overall": "passed",
            "services": {
                "embeddings": {"passed": True, "embedding_dimensions": 3072},
                "search": {"passed": True, "embedding_field_dimensions": 3072},
            },
        }
    )
    monkeypatch.setattr(tools, "service", service_double)

    result = await tools.test_connection(
        search_endpoint="https://search.example.test",
        embedding_endpoint="https://embedding.example.test/openai/deployments/e/embeddings",
        search_api_key=_secret("search-key"),
        embedding_api_key=_secret("embedding-key"),
    )

    assert result["status"] == "success"
    assert result["overall"] == "passed"
    assert result["services"]["embeddings"]["embedding_dimensions"] == 3072
    assert result["services"]["search"]["embedding_field_dimensions"] == 3072

    awaited = service_double.awaited_mocks()
    assert awaited
    _, service_mock = awaited[0]
    call_kwargs = service_mock.await_args.kwargs
    assert call_kwargs["search_api_key"] == "search-key"
    assert call_kwargs["embedding_api_key"] == "embedding-key"


async def test_test_connection_returns_failure_envelope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service_double = ServiceDouble(
        side_effect=RuntimeError(
            "Connection test failed; update the Azure Search API key."
        )
    )
    monkeypatch.setattr(tools, "service", service_double)

    result = await tools.test_connection(
        search_endpoint="https://search.example.test",
        embedding_endpoint="https://embedding.example.test/openai/deployments/e/embeddings",
        search_api_key=_secret("bad-search-key"),
        embedding_api_key=_secret("embedding-key"),
    )

    assert result["status"] == "failed"
    assert (
        result["message"]
        == "Connection test failed; update the Azure Search API key."
    )


async def test_search_returns_success_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    service_double = ServiceDouble(
        return_value={
            "matches": {
                "columns": ["score", "id", "document_id", "document_name"],
                "rows": [[1.0, "doc-1", "doc-1", "Example document"]],
            },
            "offset": 0,
            "limit": 20,
            "total": 1,
            "truncated": False,
        }
    )
    monkeypatch.setattr(tools, "service", service_double)

    result = await tools.search(
        search_endpoint="https://search.example.test",
        search_api_key=_secret("search-key"),
        query="policy",
    )

    assert result["status"] == "success"
    assert result["offset"] == 0
    assert result["limit"] == 20
    assert result["total"] == 1
    assert result["truncated"] is False
    assert result["matches"]["rows"][0][1] == "doc-1"

    awaited = service_double.awaited_mocks()
    assert awaited
    _, service_mock = awaited[0]
    call_kwargs = service_mock.await_args.kwargs
    assert call_kwargs["search_api_key"] == "search-key"
    assert call_kwargs["query"] == "policy"


async def test_search_returns_failure_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    service_double = ServiceDouble(
        side_effect=ValueError("Search failed; provide a non-empty query.")
    )
    monkeypatch.setattr(tools, "service", service_double)

    result = await tools.search(
        search_endpoint="https://search.example.test",
        search_api_key=_secret("search-key"),
        query=" ",
    )

    assert result["status"] == "failed"
    assert result["message"] == "Search failed; provide a non-empty query."