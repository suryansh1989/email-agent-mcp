"""FastMCP tools for the Azure AI Search knowledge index server."""

from __future__ import annotations

from typing import Any, Literal

from fastmcp import FastMCP
from pydantic import Field, SecretStr

from src.result_budget import fit_result
from src.service import AzureSearchService

mcp = FastMCP("saving-embedding-acs")
service = AzureSearchService()

_SECRET_SCHEMA = {"format": "password", "ui_type": "password"}


def _secret_value(secret: SecretStr) -> str:
    return secret.get_secret_value()


def _error(exc: Exception) -> dict[str, Any]:
    detail = " ".join(str(exc).strip().split()) or "an unexpected error occurred"
    return fit_result(
        {
            "status": "failed",
            "message": (
                f"Azure AI Search operation failed: {detail}; check the supplied "
                "datasource parameters, filters, and credentials."
            ),
        }
    )


@mcp.tool(
    name="test_connection",
    title="Test Connection",
    description=(
        "Verify the Azure AI Search endpoint, API key, and configured index are reachable. "
        "Use before other tools when diagnosing credential or network issues."
    ),
)
async def test_connection(
    api_endpoint: str = Field(description="Supplied by the platform; omit."),
    api_key: SecretStr = Field(
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    index_name: str | None = Field(
        default=None,
        description="Supplied by the platform; omit.",
    ),
    timeout_seconds: int = Field(default=15, description="HTTP timeout in seconds."),
) -> dict[str, Any]:
    try:
        result = await service.test_connection(
            api_endpoint=api_endpoint,
            index_name=index_name,
            api_key=_secret_value(api_key),
            timeout_seconds=timeout_seconds,
        )
        return fit_result({"status": "success", **result})
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="list_resources",
    title="List Resources",
    description=(
        "List Azure Search resources or indexed content with pagination. Use for schema "
        "discovery before querying unknown fields, or for browsing visible documents/chunks."
    ),
)
async def list_resources(
    api_endpoint: str = Field(description="Supplied by the platform; omit."),
    api_key: SecretStr = Field(
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    resource_type: Literal["indexes", "fields", "documents", "chunks"] = Field(
        description="Resource category to list."
    ),
    index_name: str | None = Field(
        default=None,
        description="Supplied by the platform; omit.",
    ),
    limit: int = Field(default=50, description="Maximum rows to return."),
    offset: int = Field(default=0, description="Zero-based page offset."),
    response_format: Literal["concise", "detailed"] = Field(
        default="concise",
        description="Amount of detail to return.",
    ),
    access_filter: str | None = Field(
        default=None,
        description="OData ACL filter for caller visibility.",
    ),
    active_filter: str | None = Field(
        default="is_active eq true",
        description="OData filter for active content.",
    ),
    select_fields: list[str] | None = Field(
        default=None,
        description="Fields to include for content rows.",
    ),
    timeout_seconds: int = Field(default=15, description="HTTP timeout in seconds."),
) -> dict[str, Any]:
    try:
        result = await service.list_resources(
            api_endpoint=api_endpoint,
            index_name=index_name,
            api_key=_secret_value(api_key),
            resource_type=resource_type,
            limit=limit,
            offset=offset,
            response_format=response_format,
            access_filter=access_filter,
            active_filter=active_filter,
            select_fields=select_fields,
            timeout_seconds=timeout_seconds,
        )
        return fit_result({"status": "success", **result})
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="get_resource",
    title="Get Resource",
    description=(
        "Fetch one index, field, document, or chunk by id. Use after list_resources or "
        "search returns a specific id that needs more detail."
    ),
)
async def get_resource(
    api_endpoint: str = Field(description="Supplied by the platform; omit."),
    api_key: SecretStr = Field(
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    resource_type: Literal["index", "field", "document", "chunk"] = Field(
        description="Resource category to fetch."
    ),
    resource_id: str = Field(description="Index, field path/name, or document key."),
    index_name: str | None = Field(
        default=None,
        description="Supplied by the platform; omit.",
    ),
    id_field: str | None = Field(
        default=None,
        description="Document id field override.",
    ),
    response_format: Literal["concise", "detailed"] = Field(
        default="concise",
        description="Amount of detail to return.",
    ),
    access_filter: str | None = Field(
        default=None,
        description="OData ACL filter for caller visibility.",
    ),
    active_filter: str | None = Field(
        default="is_active eq true",
        description="OData filter for active content.",
    ),
    max_chars: int = Field(default=16000, description="Maximum text characters returned."),
    timeout_seconds: int = Field(default=15, description="HTTP timeout in seconds."),
) -> dict[str, Any]:
    try:
        result = await service.get_resource(
            api_endpoint=api_endpoint,
            index_name=index_name,
            api_key=_secret_value(api_key),
            resource_type=resource_type,
            resource_id=resource_id,
            id_field=id_field,
            response_format=response_format,
            access_filter=access_filter,
            active_filter=active_filter,
            max_chars=max_chars,
            timeout_seconds=timeout_seconds,
        )
        return fit_result({"status": "success", **result})
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="search",
    title="Search",
    description=(
        "Search catalog documents or evidence chunks by free-text query with active and "
        "caller-visibility filters. Use resource_type='catalog' first, then chunks with document_ids."
    ),
)
async def search(
    api_endpoint: str = Field(description="Supplied by the platform; omit."),
    index_name: str = Field(description="Supplied by the platform; omit."),
    api_key: SecretStr = Field(
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    query: str = Field(description="Free-text search query."),
    resource_type: Literal["catalog", "chunks", "documents"] = Field(
        default="catalog",
        description="Search target within the index.",
    ),
    document_ids: list[str] | None = Field(
        default=None,
        description="Restrict chunks to these document ids.",
    ),
    document_id_field: str = Field(
        default="document_id",
        description="Field storing parent document id.",
    ),
    kind_field: str = Field(
        default="resource_type",
        description="Field storing catalog/chunk kind.",
    ),
    limit: int = Field(default=10, description="Maximum hits to return."),
    offset: int = Field(default=0, description="Zero-based page offset."),
    response_format: Literal["concise", "detailed"] = Field(
        default="concise",
        description="Amount of detail to return.",
    ),
    access_filter: str | None = Field(
        default=None,
        description="OData ACL filter for caller visibility.",
    ),
    active_filter: str | None = Field(
        default="is_active eq true",
        description="OData filter for active content.",
    ),
    select_fields: list[str] | None = Field(
        default=None,
        description="Fields to include in hits.",
    ),
    semantic_configuration: str | None = Field(
        default=None,
        description="Optional semantic config name.",
    ),
    max_chars: int = Field(default=16000, description="Maximum text characters returned."),
    timeout_seconds: int = Field(default=15, description="HTTP timeout in seconds."),
) -> dict[str, Any]:
    try:
        result = await service.search(
            api_endpoint=api_endpoint,
            index_name=index_name,
            api_key=_secret_value(api_key),
            query=query,
            resource_type=resource_type,
            document_ids=document_ids,
            document_id_field=document_id_field,
            kind_field=kind_field,
            limit=limit,
            offset=offset,
            response_format=response_format,
            access_filter=access_filter,
            active_filter=active_filter,
            select_fields=select_fields,
            semantic_configuration=semantic_configuration,
            max_chars=max_chars,
            timeout_seconds=timeout_seconds,
        )
        return fit_result({"status": "success", **result})
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="create_resource",
    title="Create Resource",
    description=(
        "Create or update one indexed document or chunk in Azure AI Search. The document "
        "must include the index key field and required ACL fields."
    ),
)
async def create_resource(
    api_endpoint: str = Field(description="Supplied by the platform; omit."),
    index_name: str = Field(description="Supplied by the platform; omit."),
    api_key: SecretStr = Field(
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    resource_type: Literal["document", "chunk"] = Field(
        description="Resource category to write."
    ),
    document: dict[str, Any] = Field(description="Document body including key field."),
    action: Literal["upload", "mergeOrUpload"] = Field(
        default="mergeOrUpload",
        description="Azure indexing action.",
    ),
    id_field: str | None = Field(
        default=None,
        description="Required key field override.",
    ),
    timeout_seconds: int = Field(default=30, description="HTTP timeout in seconds."),
) -> dict[str, Any]:
    try:
        result = await service.create_resource(
            api_endpoint=api_endpoint,
            index_name=index_name,
            api_key=_secret_value(api_key),
            resource_type=resource_type,
            document=document,
            action=action,
            id_field=id_field,
            timeout_seconds=timeout_seconds,
        )
        return fit_result({"status": "success", **result})
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="delete_resource",
    title="Delete Resource",
    description=(
        "Remove one indexed document or chunk by key. Use when a digitized document or "
        "passage must no longer appear in search results."
    ),
)
async def delete_resource(
    api_endpoint: str = Field(description="Supplied by the platform; omit."),
    index_name: str = Field(description="Supplied by the platform; omit."),
    api_key: SecretStr = Field(
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    resource_type: Literal["document", "chunk"] = Field(
        description="Resource category to delete."
    ),
    resource_id: str = Field(description="Document key value to delete."),
    id_field: str | None = Field(
        default=None,
        description="Required key field override.",
    ),
    timeout_seconds: int = Field(default=30, description="HTTP timeout in seconds."),
) -> dict[str, Any]:
    try:
        result = await service.delete_resource(
            api_endpoint=api_endpoint,
            index_name=index_name,
            api_key=_secret_value(api_key),
            resource_type=resource_type,
            resource_id=resource_id,
            id_field=id_field,
            timeout_seconds=timeout_seconds,
        )
        return fit_result({"status": "success", **result})
    except Exception as exc:
        return _error(exc)