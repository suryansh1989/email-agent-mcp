"""FastMCP tool adapters for the RFI ingest server."""

from __future__ import annotations

from typing import Any, Literal

from fastmcp import FastMCP
from pydantic import Field, SecretStr

from src.config import settings
from src.result_budget import fit_result
from src.service import RfiIngestService

mcp = FastMCP("rfi-ingest-v1")
service = RfiIngestService()

ResponseFormat = Literal["concise", "detailed"]

_SECRET_SCHEMA = {"format": "password", "ui_type": "password"}


def _success(payload: dict[str, Any]) -> dict[str, Any]:
    envelope: dict[str, Any] = {"status": "success"}
    envelope.update(payload)
    return fit_result(envelope)


def _error(exc: Exception) -> dict[str, Any]:
    message = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    if not message:
        message = "Operation failed; check the datasource parameters and try again."
    if message[-1:] not in {".", "!", "?"}:
        message = f"{message}."
    return fit_result({"status": "failed", "message": message})


@mcp.tool(
    name="test_connection",
    title="Test Connection",
    description=(
        "Checks the embeddings endpoint and Azure AI Search index are reachable and compatible. "
        "Use before writes to verify credentials, index existence, and 3072-dimensional vector configuration."
    ),
)
async def test_connection(
    search_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    embedding_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    embedding_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    search_index_name: str = Field(
        "rfi-articles", description="Supplied by the platform; omit."
    ),
    search_api_version: str = Field(
        "2024-07-01", description="Supplied by the platform; omit."
    ),
    embedding_api_version: str = Field(
        "2024-06-01", description="Supplied by the platform; omit."
    ),
    embedding_auth_header: str = Field(
        "Ocp-Apim-Subscription-Key",
        description="Supplied by the platform; omit.",
    ),
    timeout_seconds: int = Field(30, description="Request timeout in seconds."),
) -> dict[str, Any]:
    try:
        result = await service.test_connection(
            search_endpoint=search_endpoint,
            embedding_endpoint=embedding_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            embedding_api_version=embedding_api_version,
            embedding_auth_header=embedding_auth_header,
            search_api_key=search_api_key.get_secret_value(),
            embedding_api_key=embedding_api_key.get_secret_value(),
            timeout_seconds=timeout_seconds,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="list_resources",
    title="List Resources",
    description=(
        "Lists Azure AI Search resources from the RFI index by resource type. "
        "Use to inspect catalog or chunk row metadata with small paged keyword-index results."
    ),
)
async def list_resources(
    search_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    resource_type: str = Field(..., description="Resource type to list."),
    search_index_name: str = Field(
        "rfi-articles", description="Supplied by the platform; omit."
    ),
    search_api_version: str = Field(
        "2024-07-01", description="Supplied by the platform; omit."
    ),
    include_inactive: bool = Field(False, description="Include inactive rows."),
    offset: int = Field(0, description="Zero-based result offset."),
    limit: int = Field(50, description="Maximum rows to return."),
    response_format: ResponseFormat = Field(
        "concise", description="Response detail level."
    ),
    timeout_seconds: int = Field(30, description="Request timeout in seconds."),
) -> dict[str, Any]:
    try:
        result = await service.list_resources(
            search_endpoint=search_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            search_api_key=search_api_key.get_secret_value(),
            resource_type=resource_type,
            include_inactive=include_inactive,
            offset=offset,
            limit=limit,
            response_format=response_format,
            timeout_seconds=timeout_seconds,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="get_resource",
    title="Get Resource",
    description=(
        "Fetches one Azure AI Search resource by id from the RFI index. "
        "Use to inspect metadata for a known catalog or chunk row without returning embeddings."
    ),
)
async def get_resource(
    search_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    resource_id: str = Field(..., description="Azure Search document key."),
    search_index_name: str = Field(
        "rfi-articles", description="Supplied by the platform; omit."
    ),
    search_api_version: str = Field(
        "2024-07-01", description="Supplied by the platform; omit."
    ),
    include_inactive: bool = Field(False, description="Allow inactive row lookup."),
    response_format: ResponseFormat = Field(
        "concise", description="Response detail level."
    ),
    max_chars: int = Field(4000, description="Maximum text characters returned."),
    timeout_seconds: int = Field(30, description="Request timeout in seconds."),
) -> dict[str, Any]:
    try:
        result = await service.get_resource(
            search_endpoint=search_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            search_api_key=search_api_key.get_secret_value(),
            resource_id=resource_id,
            include_inactive=include_inactive,
            response_format=response_format,
            max_chars=max_chars,
            timeout_seconds=timeout_seconds,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="search",
    title="Search",
    description=(
        "Searches RFI index resources using Azure AI Search keyword search only. "
        "Use to find catalog rows or related metadata, not for answer retrieval or vector search."
    ),
)
async def search(
    search_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    query: str = Field(..., description="Free-text search query."),
    search_index_name: str = Field(
        "rfi-articles", description="Supplied by the platform; omit."
    ),
    search_api_version: str = Field(
        "2024-07-01", description="Supplied by the platform; omit."
    ),
    resource_type: str | None = Field(None, description="Optional resource type filter."),
    include_inactive: bool = Field(False, description="Include inactive rows."),
    offset: int = Field(0, description="Zero-based result offset."),
    limit: int = Field(20, description="Maximum rows to return."),
    response_format: ResponseFormat = Field(
        "concise", description="Response detail level."
    ),
    timeout_seconds: int = Field(30, description="Request timeout in seconds."),
) -> dict[str, Any]:
    try:
        result = await service.search(
            search_endpoint=search_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            search_api_key=search_api_key.get_secret_value(),
            query=query,
            resource_type=resource_type,
            include_inactive=include_inactive,
            offset=offset,
            limit=limit,
            response_format=response_format,
            timeout_seconds=timeout_seconds,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="create_resource",
    title="Create Resource",
    description=(
        "Creates one RFI catalog row with embedded metadata in Azure AI Search. "
        "Use for first-time catalog ingestion when the document row should not already exist."
    ),
)
async def create_resource(
    search_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    embedding_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    embedding_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    document_id: str = Field(..., description="Azure Search key-safe document id."),
    document_name: str = Field(..., description="Human-readable document name."),
    description: str = Field(..., description="Catalog description for the document."),
    topics: list[str] = Field(..., description="Topic strings covered by the document."),
    questions_it_answers: list[str] = Field(
        ..., description="Question strings the document answers."
    ),
    does_not_cover: list[str] = Field(
        ..., description="Known exclusions or non-covered topics."
    ),
    access_groups: list[str] = Field(
        ..., description="Access group names allowed to use the row."
    ),
    sharepoint_url: str = Field(..., description="Source SharePoint document URL."),
    last_modified: str = Field(..., description="Source last-modified timestamp."),
    search_index_name: str = Field(
        "rfi-articles", description="Supplied by the platform; omit."
    ),
    search_api_version: str = Field(
        "2024-07-01", description="Supplied by the platform; omit."
    ),
    embedding_api_version: str = Field(
        "2024-06-01", description="Supplied by the platform; omit."
    ),
    embedding_auth_header: str = Field(
        "Ocp-Apim-Subscription-Key",
        description="Supplied by the platform; omit.",
    ),
    doc_type: str | None = Field(None, description="Optional document type."),
    department: str | None = Field(None, description="Optional owning department."),
    authority: str | None = Field(None, description="Optional document authority."),
    timeout_seconds: int = Field(30, description="Request timeout in seconds."),
) -> dict[str, Any]:
    try:
        result = await service.create_resource(
            search_endpoint=search_endpoint,
            embedding_endpoint=embedding_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            embedding_api_version=embedding_api_version,
            embedding_auth_header=embedding_auth_header,
            search_api_key=search_api_key.get_secret_value(),
            embedding_api_key=embedding_api_key.get_secret_value(),
            document_id=document_id,
            document_name=document_name,
            description=description,
            topics=topics,
            questions_it_answers=questions_it_answers,
            does_not_cover=does_not_cover,
            access_groups=access_groups,
            sharepoint_url=sharepoint_url,
            last_modified=last_modified,
            doc_type=doc_type,
            department=department,
            authority=authority,
            timeout_seconds=timeout_seconds,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="upsert_resource",
    title="Upsert Resource",
    description=(
        "Creates or updates one RFI catalog row with embedded metadata in Azure AI Search. "
        "Use when catalog metadata may already exist and should be replaced safely."
    ),
)
async def upsert_resource(
    search_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    embedding_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    embedding_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    document_id: str = Field(..., description="Azure Search key-safe document id."),
    document_name: str = Field(..., description="Human-readable document name."),
    description: str = Field(..., description="Catalog description for the document."),
    topics: list[str] = Field(..., description="Topic strings covered by the document."),
    questions_it_answers: list[str] = Field(
        ..., description="Question strings the document answers."
    ),
    does_not_cover: list[str] = Field(
        ..., description="Known exclusions or non-covered topics."
    ),
    access_groups: list[str] = Field(
        ..., description="Access group names allowed to use the row."
    ),
    sharepoint_url: str = Field(..., description="Source SharePoint document URL."),
    last_modified: str = Field(..., description="Source last-modified timestamp."),
    search_index_name: str = Field(
        "rfi-articles", description="Supplied by the platform; omit."
    ),
    search_api_version: str = Field(
        "2024-07-01", description="Supplied by the platform; omit."
    ),
    embedding_api_version: str = Field(
        "2024-06-01", description="Supplied by the platform; omit."
    ),
    embedding_auth_header: str = Field(
        "Ocp-Apim-Subscription-Key",
        description="Supplied by the platform; omit.",
    ),
    doc_type: str | None = Field(None, description="Optional document type."),
    department: str | None = Field(None, description="Optional owning department."),
    authority: str | None = Field(None, description="Optional document authority."),
    timeout_seconds: int = Field(30, description="Request timeout in seconds."),
) -> dict[str, Any]:
    try:
        result = await service.upsert_resource(
            search_endpoint=search_endpoint,
            embedding_endpoint=embedding_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            embedding_api_version=embedding_api_version,
            embedding_auth_header=embedding_auth_header,
            search_api_key=search_api_key.get_secret_value(),
            embedding_api_key=embedding_api_key.get_secret_value(),
            document_id=document_id,
            document_name=document_name,
            description=description,
            topics=topics,
            questions_it_answers=questions_it_answers,
            does_not_cover=does_not_cover,
            access_groups=access_groups,
            sharepoint_url=sharepoint_url,
            last_modified=last_modified,
            doc_type=doc_type,
            department=department,
            authority=authority,
            timeout_seconds=timeout_seconds,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="deactivate_document",
    title="Deactivate Document",
    description=(
        "Marks Azure AI Search rows for a document inactive without deleting them. "
        "Use to remove a document from active RFI retrieval while preserving index rows."
    ),
)
async def deactivate_document(
    search_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    document_id: str = Field(..., description="Document id whose rows are deactivated."),
    search_index_name: str = Field(
        "rfi-articles", description="Supplied by the platform; omit."
    ),
    search_api_version: str = Field(
        "2024-07-01", description="Supplied by the platform; omit."
    ),
    timeout_seconds: int = Field(30, description="Request timeout in seconds."),
) -> dict[str, Any]:
    try:
        result = await service.deactivate_document(
            search_endpoint=search_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            search_api_key=search_api_key.get_secret_value(),
            document_id=document_id,
            timeout_seconds=timeout_seconds,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="delete_document",
    title="Delete Document",
    description=(
        "Deletes Azure AI Search rows for one document from the RFI index. "
        "Use only when rows should be permanently removed rather than marked inactive."
    ),
)
async def delete_document(
    search_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    document_id: str = Field(..., description="Document id whose rows are deleted."),
    search_index_name: str = Field(
        "rfi-articles", description="Supplied by the platform; omit."
    ),
    search_api_version: str = Field(
        "2024-07-01", description="Supplied by the platform; omit."
    ),
    timeout_seconds: int = Field(30, description="Request timeout in seconds."),
) -> dict[str, Any]:
    try:
        result = await service.delete_document(
            search_endpoint=search_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            search_api_key=search_api_key.get_secret_value(),
            document_id=document_id,
            timeout_seconds=timeout_seconds,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


if __name__ == "__main__":
    settings.require()
    mcp.run(transport="http", host=settings.host, port=settings.port)