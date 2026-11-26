"""Tests for thin FastMCP tool adapters.

These tests mock the service layer only: no network, no credentials, and no
live Azure AI Search datasource are required.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import SecretStr

import saving_embedding_acs_mcp as tools


@pytest.mark.asyncio
async def test_test_connection_success_envelope_and_service_call() -> None:
    service_result: dict[str, Any] = {
        "ok": True,
        "target_type": "index",
        "index_exists": True,
        "message": "Azure AI Search endpoint, API key, and index are reachable.",
    }

    with patch.object(
        tools.service,
        "test_connection",
        new=AsyncMock(return_value=service_result),
    ) as mocked:
        result = await tools.test_connection(
            api_endpoint="https://example.search.windows.net",
            index_name="knowledge-index",
            api_key=SecretStr("test-secret"),
            timeout_seconds=7,
        )

    assert result["status"] == "success"
    assert result["ok"] is True
    assert result["target_type"] == "index"
    assert result["index_exists"] is True
    assert "reachable" in result["message"]

    mocked.assert_awaited_once_with(
        api_endpoint="https://example.search.windows.net",
        api_key="test-secret",
        index_name="knowledge-index",
        timeout_seconds=7,
    )


@pytest.mark.asyncio
async def test_test_connection_failure_envelope_when_service_raises() -> None:
    with patch.object(
        tools.service,
        "test_connection",
        new=AsyncMock(side_effect=RuntimeError("invalid api key")),
    ):
        result = await tools.test_connection(
            api_endpoint="https://example.search.windows.net",
            index_name="knowledge-index",
            api_key=SecretStr("bad-secret"),
            timeout_seconds=15,
        )

    assert result["status"] == "failed"
    assert "Azure AI Search operation failed" in result["message"]
    assert "invalid api key" in result["message"]
    assert "credentials" in result["message"]


@pytest.mark.asyncio
async def test_list_resources_success_envelope_and_service_call() -> None:
    service_result: dict[str, Any] = {
        "resource_type": "fields",
        "columns": ["path", "name", "type", "key", "searchable", "filterable"],
        "rows": [
            {
                "path": "id",
                "name": "id",
                "type": "Edm.String",
                "key": True,
                "searchable": False,
                "filterable": True,
            },
            {
                "path": "title",
                "name": "title",
                "type": "Edm.String",
                "searchable": True,
                "filterable": False,
            },
        ],
        "total": 2,
        "truncated": False,
    }

    with patch.object(
        tools.service,
        "list_resources",
        new=AsyncMock(return_value=service_result),
    ) as mocked:
        result = await tools.list_resources(
            api_endpoint="https://example.search.windows.net",
            index_name="knowledge-index",
            api_key=SecretStr("test-secret"),
            resource_type="fields",
            limit=50,
            offset=0,
            response_format="concise",
            access_filter=None,
            active_filter="is_active eq true",
            select_fields=None,
            timeout_seconds=15,
        )

    assert result["status"] == "success"
    assert result["resource_type"] == "fields"
    assert result["rows"][0]["path"] == "id"
    assert result["rows"][0]["key"] is True
    assert result["total"] == 2
    assert result["truncated"] is False

    mocked.assert_awaited_once_with(
        api_endpoint="https://example.search.windows.net",
        api_key="test-secret",
        resource_type="fields",
        index_name="knowledge-index",
        limit=50,
        offset=0,
        response_format="concise",
        access_filter=None,
        active_filter="is_active eq true",
        select_fields=None,
        timeout_seconds=15,
    )


@pytest.mark.asyncio
async def test_list_resources_failure_envelope_when_service_raises() -> None:
    with patch.object(
        tools.service,
        "list_resources",
        new=AsyncMock(side_effect=ValueError("fields require index_name")),
    ):
        result = await tools.list_resources(
            api_endpoint="https://example.search.windows.net",
            index_name=None,
            api_key=SecretStr("test-secret"),
            resource_type="fields",
        )

    assert result["status"] == "failed"
    assert "Azure AI Search operation failed" in result["message"]
    assert "fields require index_name" in result["message"]
    assert "datasource parameters" in result["message"]


@pytest.mark.asyncio
async def test_get_resource_success_envelope_and_service_call() -> None:
    service_result: dict[str, Any] = {
        "resource_type": "document",
        "resource": {
            "id": "doc-1",
            "title": "Bridge Inspection Report",
            "document_id": "doc-1",
            "snippet": "Inspection notes.",
        },
        "truncated": False,
    }

    with patch.object(
        tools.service,
        "get_resource",
        new=AsyncMock(return_value=service_result),
    ) as mocked:
        result = await tools.get_resource(
            api_endpoint="https://example.search.windows.net",
            index_name="knowledge-index",
            api_key=SecretStr("test-secret"),
            resource_type="document",
            resource_id="doc-1",
            id_field="id",
            response_format="concise",
            access_filter="allowed_users/any(u: u eq 'alice')",
            active_filter="is_active eq true",
            max_chars=8000,
            timeout_seconds=10,
        )

    assert result["status"] == "success"
    assert result["resource_type"] == "document"
    assert result["resource"]["id"] == "doc-1"
    assert result["resource"]["title"] == "Bridge Inspection Report"
    assert result["truncated"] is False

    mocked.assert_awaited_once_with(
        api_endpoint="https://example.search.windows.net",
        api_key="test-secret",
        resource_type="document",
        resource_id="doc-1",
        index_name="knowledge-index",
        id_field="id",
        response_format="concise",
        access_filter="allowed_users/any(u: u eq 'alice')",
        active_filter="is_active eq true",
        max_chars=8000,
        timeout_seconds=10,
    )


@pytest.mark.asyncio
async def test_get_resource_failure_envelope_when_service_raises() -> None:
    with patch.object(
        tools.service,
        "get_resource",
        new=AsyncMock(side_effect=ValueError("Resource was not found or is not visible")),
    ):
        result = await tools.get_resource(
            api_endpoint="https://example.search.windows.net",
            index_name="knowledge-index",
            api_key=SecretStr("test-secret"),
            resource_type="chunk",
            resource_id="chunk-404",
        )

    assert result["status"] == "failed"
    assert "Azure AI Search operation failed" in result["message"]
    assert "Resource was not found or is not visible" in result["message"]
    assert "filters" in result["message"]


@pytest.mark.asyncio
async def test_search_success_envelope_and_service_call() -> None:
    service_result: dict[str, Any] = {
        "query": "bridge inspection",
        "resource_type": "catalog",
        "columns": ["id", "title", "score"],
        "rows": [
            {"id": "doc-1", "title": "Bridge Inspection Report", "score": 3.5},
        ],
        "total": 1,
        "truncated": False,
    }

    with patch.object(
        tools.service,
        "search",
        new=AsyncMock(return_value=service_result),
    ) as mocked:
        result = await tools.search(
            api_endpoint="https://example.search.windows.net",
            index_name="knowledge-index",
            api_key=SecretStr("test-secret"),
            query="bridge inspection",
            resource_type="catalog",
            document_ids=None,
            document_id_field="document_id",
            kind_field="resource_type",
            limit=10,
            offset=0,
            response_format="concise",
            access_filter="allowed_users/any(u: u eq 'alice')",
            active_filter="is_active eq true",
            select_fields=["id", "title"],
            semantic_configuration=None,
            max_chars=4000,
            timeout_seconds=12,
        )

    assert result["status"] == "success"
    assert result["query"] == "bridge inspection"
    assert result["resource_type"] == "catalog"
    assert result["rows"][0]["id"] == "doc-1"
    assert result["rows"][0]["title"] == "Bridge Inspection Report"
    assert result["total"] == 1
    assert result["truncated"] is False

    mocked.assert_awaited_once_with(
        api_endpoint="https://example.search.windows.net",
        index_name="knowledge-index",
        api_key="test-secret",
        query="bridge inspection",
        resource_type="catalog",
        document_ids=None,
        document_id_field="document_id",
        kind_field="resource_type",
        limit=10,
        offset=0,
        response_format="concise",
        access_filter="allowed_users/any(u: u eq 'alice')",
        active_filter="is_active eq true",
        select_fields=["id", "title"],
        semantic_configuration=None,
        max_chars=4000,
        timeout_seconds=12,
    )


@pytest.mark.asyncio
async def test_search_failure_envelope_when_service_raises() -> None:
    with patch.object(
        tools.service,
        "search",
        new=AsyncMock(side_effect=ValueError("query returned no visible results")),
    ):
        result = await tools.search(
            api_endpoint="https://example.search.windows.net",
            index_name="knowledge-index",
            api_key=SecretStr("test-secret"),
            query="missing record",
        )

    assert result["status"] == "failed"
    assert "Azure AI Search operation failed" in result["message"]
    assert "query returned no visible results" in result["message"]
    assert "filters" in result["message"]


@pytest.mark.asyncio
async def test_create_resource_success_envelope_and_service_call() -> None:
    service_result: dict[str, Any] = {
        "action": "mergeOrUpload",
        "resource_type": "document",
        "key": "doc-1",
        "succeeded": True,
        "result_count": 1,
    }

    with patch.object(
        tools.service,
        "create_resource",
        new=AsyncMock(return_value=service_result),
    ) as mocked:
        result = await tools.create_resource(
            api_endpoint="https://example.search.windows.net",
            index_name="knowledge-index",
            api_key=SecretStr("test-secret"),
            resource_type="document",
            document={"id": "doc-1", "title": "A document"},
            action="mergeOrUpload",
            id_field="id",
            timeout_seconds=30,
        )

    assert result["status"] == "success"
    assert result["action"] == "mergeOrUpload"
    assert result["resource_type"] == "document"
    assert result["key"] == "doc-1"
    assert result["succeeded"] is True
    assert result["result_count"] == 1

    mocked.assert_awaited_once_with(
        api_endpoint="https://example.search.windows.net",
        index_name="knowledge-index",
        api_key="test-secret",
        resource_type="document",
        document={"id": "doc-1", "title": "A document"},
        action="mergeOrUpload",
        id_field="id",
        timeout_seconds=30,
    )


@pytest.mark.asyncio
async def test_create_resource_failure_envelope_when_service_raises() -> None:
    with patch.object(
        tools.service,
        "create_resource",
        new=AsyncMock(side_effect=ValueError("document must include key field")),
    ):
        result = await tools.create_resource(
            api_endpoint="https://example.search.windows.net",
            index_name="knowledge-index",
            api_key=SecretStr("test-secret"),
            resource_type="document",
            document={"title": "Missing id"},
            action="mergeOrUpload",
            id_field="id",
            timeout_seconds=30,
        )

    assert result["status"] == "failed"
    assert "Azure AI Search operation failed" in result["message"]
    assert "document must include key field" in result["message"]
    assert "datasource parameters" in result["message"]


@pytest.mark.asyncio
async def test_delete_resource_success_envelope_and_service_call() -> None:
    service_result: dict[str, Any] = {
        "action": "delete",
        "resource_type": "chunk",
        "key": "chunk-1",
        "succeeded": True,
        "result_count": 1,
    }

    with patch.object(
        tools.service,
        "delete_resource",
        new=AsyncMock(return_value=service_result),
    ) as mocked:
        result = await tools.delete_resource(
            api_endpoint="https://example.search.windows.net",
            index_name="knowledge-index",
            api_key=SecretStr("test-secret"),
            resource_type="chunk",
            resource_id="chunk-1",
            id_field="id",
            timeout_seconds=30,
        )

    assert result["status"] == "success"
    assert result["action"] == "delete"
    assert result["resource_type"] == "chunk"
    assert result["key"] == "chunk-1"
    assert result["succeeded"] is True
    assert result["result_count"] == 1

    mocked.assert_awaited_once_with(
        api_endpoint="https://example.search.windows.net",
        index_name="knowledge-index",
        api_key="test-secret",
        resource_type="chunk",
        resource_id="chunk-1",
        id_field="id",
        timeout_seconds=30,
    )


@pytest.mark.asyncio
async def test_delete_resource_failure_envelope_when_service_raises() -> None:
    with patch.object(
        tools.service,
        "delete_resource",
        new=AsyncMock(side_effect=RuntimeError("document delete was rejected")),
    ):
        result = await tools.delete_resource(
            api_endpoint="https://example.search.windows.net",
            index_name="knowledge-index",
            api_key=SecretStr("test-secret"),
            resource_type="chunk",
            resource_id="chunk-1",
            id_field="id",
            timeout_seconds=30,
        )

    assert result["status"] == "failed"
    assert "Azure AI Search operation failed" in result["message"]
    assert "document delete was rejected" in result["message"]
    assert "datasource parameters" in result["message"]