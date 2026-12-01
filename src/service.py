"""Datasource logic for the RFI ingest MCP server.

All datasource connection details arrive as method arguments on every call.
This module never reads process configuration or environment variables.
"""

from __future__ import annotations

import asyncio
from email.utils import parsedate_to_datetime
from typing import Any, Literal, Mapping, Sequence
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.result_budget import compact, fit_result, html_to_text, tabular, truncate_text

ResponseFormat = Literal["concise", "detailed"]


class DatasourceConfig(BaseModel):
    """Per-call datasource configuration."""

    model_config = ConfigDict(extra="forbid")

    search_endpoint: str = Field(min_length=1)
    search_index_name: str = Field(default="rfi-articles", min_length=1)
    search_api_version: str = Field(default="2024-07-01", min_length=1)
    search_api_key: str = Field(min_length=1)
    embedding_endpoint: str | None = None
    embedding_api_version: str = Field(default="2024-06-01", min_length=1)
    embedding_auth_header: str = Field(
        default="Ocp-Apim-Subscription-Key", min_length=1
    )
    embedding_api_key: str | None = None
    timeout_seconds: int = Field(default=30, ge=1, le=300)

    @field_validator("search_endpoint", "embedding_endpoint")
    @classmethod
    def _validate_endpoint(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        parsed = urlsplit(stripped)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("Endpoint must be an absolute http or https URL.")
        return stripped.rstrip("/")

    @field_validator("search_index_name", "search_api_version", "embedding_api_version")
    @classmethod
    def _strip_required_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Required datasource text values cannot be empty.")
        return stripped

    @field_validator("embedding_auth_header")
    @classmethod
    def _validate_header_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped or any(char in stripped for char in "\r\n:"):
            raise ValueError("Embedding auth header must be a valid header name.")
        return stripped


class RfiIngestService:
    """Service layer for Azure AI Search RFI catalog ingestion."""

    VECTOR_DIMENSIONS = 3072
    MAX_PAGE_SIZE = 50
    MAX_TEXT_CHARS = 16000
    MAX_EMBEDDING_TEXT_CHARS = 16000
    MAX_MUTATION_ROWS = 1000
    MAX_BATCH_SIZE = 100
    RETRYABLE_STATUS_CODES = {429, 503, 504}

    CONCISE_COLUMNS = [
        "id",
        "document_id",
        "document_name",
        "resource_type",
        "is_active",
        "last_modified",
    ]
    DETAILED_COLUMNS = [
        "id",
        "document_id",
        "document_name",
        "resource_type",
        "is_active",
        "last_modified",
        "description",
        "topics",
        "questions_it_answers",
        "does_not_cover",
        "doc_type",
        "department",
        "authority",
        "access_groups",
        "sharepoint_url",
    ]
    SEARCH_CONCISE_COLUMNS = [
        "score",
        "id",
        "document_id",
        "document_name",
        "resource_type",
        "is_active",
    ]
    SEARCH_DETAILED_COLUMNS = [
        "score",
        "id",
        "document_id",
        "document_name",
        "resource_type",
        "is_active",
        "last_modified",
        "description",
        "topics",
        "questions_it_answers",
        "does_not_cover",
        "doc_type",
        "department",
        "authority",
        "access_groups",
        "sharepoint_url",
    ]

    async def test_connection(
        self,
        *,
        search_endpoint: str,
        embedding_endpoint: str,
        search_api_key: str,
        embedding_api_key: str,
        search_index_name: str = "rfi-articles",
        search_api_version: str = "2024-07-01",
        embedding_api_version: str = "2024-06-01",
        embedding_auth_header: str = "Ocp-Apim-Subscription-Key",
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Check embeddings and Azure AI Search index compatibility."""
        cfg = self._config(
            search_endpoint=search_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            search_api_key=search_api_key,
            embedding_endpoint=embedding_endpoint,
            embedding_api_version=embedding_api_version,
            embedding_auth_header=embedding_auth_header,
            embedding_api_key=embedding_api_key,
            timeout_seconds=timeout_seconds,
        )

        async with self._client(cfg) as client:
            embedding = await self._embed_text(client, cfg, "connection test")
            embedding_dimensions = len(embedding)
            if embedding_dimensions != self.VECTOR_DIMENSIONS:
                raise ValueError(
                    "Embeddings returned the wrong vector size; configure a 3072-dimensional embedding deployment."
                )

            index_definition = await self._request_json(
                client,
                "GET",
                self._search_url(
                    cfg, f"/indexes/{quote(cfg.search_index_name, safe='')}"
                ),
                headers=self._search_headers(cfg),
                params={"api-version": cfg.search_api_version},
                expected_statuses={200},
                service_name="Azure AI Search",
            )

        vector_dimensions = self._embedding_field_dimensions(index_definition)
        if vector_dimensions != self.VECTOR_DIMENSIONS:
            raise ValueError(
                "Azure AI Search index has the wrong embedding dimensions; update the embedding field to 3072 dimensions."
            )

        return compact(
            {
                "overall": "passed",
                "services": {
                    "embeddings": {
                        "passed": True,
                        "embedding_dimensions": embedding_dimensions,
                        "message": "Embeddings endpoint returned a compatible vector.",
                    },
                    "search": {
                        "passed": True,
                        "index_name": cfg.search_index_name,
                        "embedding_field_dimensions": vector_dimensions,
                        "message": "Azure AI Search index is reachable and compatible.",
                    },
                },
            }
        )

    async def list_resources(
        self,
        *,
        search_endpoint: str,
        search_api_key: str,
        resource_type: str,
        search_index_name: str = "rfi-articles",
        search_api_version: str = "2024-07-01",
        include_inactive: bool = False,
        offset: int = 0,
        limit: int = 50,
        response_format: ResponseFormat = "concise",
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """List resources by resource type from the Azure AI Search index."""
        cfg = self._config(
            search_endpoint=search_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            search_api_key=search_api_key,
            timeout_seconds=timeout_seconds,
        )
        if not resource_type.strip():
            raise ValueError("List resources failed; provide a non-empty resource_type.")

        offset = self._clamp_offset(offset)
        limit = self._clamp_limit(limit)
        columns = self._columns_for_response(response_format)

        filter_clauses = [f"resource_type eq {self._odata_string(resource_type)}"]
        if not include_inactive:
            filter_clauses.append("is_active eq true")

        payload = {
            "search": "*",
            "count": True,
            "skip": offset,
            "top": limit,
            "select": ",".join(columns),
            "filter": " and ".join(filter_clauses),
        }

        async with self._client(cfg) as client:
            data = await self._search_documents(client, cfg, payload)

        rows = [
            self._shape_row(row, response_format=response_format)
            for row in data.get("value", [])
            if isinstance(row, Mapping)
        ]
        total = data.get("@odata.count")
        next_offset = self._next_offset(offset, len(rows), total, limit)

        return compact(
            {
                "resources": tabular(rows, columns=columns),
                "offset": offset,
                "limit": limit,
                "total": total,
                "next_offset": next_offset,
                "truncated": next_offset is not None,
            }
        )

    async def get_resource(
        self,
        *,
        search_endpoint: str,
        search_api_key: str,
        resource_id: str,
        search_index_name: str = "rfi-articles",
        search_api_version: str = "2024-07-01",
        include_inactive: bool = False,
        response_format: ResponseFormat = "concise",
        max_chars: int = 4000,
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Fetch a single resource by Azure Search document key."""
        cfg = self._config(
            search_endpoint=search_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            search_api_key=search_api_key,
            timeout_seconds=timeout_seconds,
        )
        if not resource_id.strip():
            raise ValueError("Resource lookup failed; provide a non-empty resource_id.")

        max_chars = self._clamp_text_chars(max_chars)
        columns = self._columns_for_response(response_format)
        filter_clauses = [f"id eq {self._odata_string(resource_id)}"]
        if not include_inactive:
            filter_clauses.append("is_active eq true")

        payload = {
            "search": "*",
            "count": True,
            "top": 1,
            "select": ",".join(columns),
            "filter": " and ".join(filter_clauses),
        }

        async with self._client(cfg) as client:
            data = await self._search_documents(client, cfg, payload)

        rows = data.get("value", [])
        if not rows:
            raise LookupError(
                "Resource lookup returned no rows; verify resource_id or allow inactive rows."
            )
        first = rows[0]
        if not isinstance(first, Mapping):
            raise LookupError("Resource lookup returned an invalid row; check the index schema.")

        resource = self._shape_row(
            first, response_format=response_format, max_chars=max_chars
        )
        return compact({"resource": resource, "truncated": False})

    async def search(
        self,
        *,
        search_endpoint: str,
        search_api_key: str,
        query: str,
        search_index_name: str = "rfi-articles",
        search_api_version: str = "2024-07-01",
        resource_type: str | None = None,
        include_inactive: bool = False,
        offset: int = 0,
        limit: int = 20,
        response_format: ResponseFormat = "concise",
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Keyword-search RFI index metadata without vector search."""
        cfg = self._config(
            search_endpoint=search_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            search_api_key=search_api_key,
            timeout_seconds=timeout_seconds,
        )
        if not query.strip():
            raise ValueError("Search failed; provide a non-empty query.")

        offset = self._clamp_offset(offset)
        limit = self._clamp_limit(limit)
        columns = self._search_columns_for_response(response_format)

        filter_clauses: list[str] = []
        if resource_type and resource_type.strip():
            filter_clauses.append(
                f"resource_type eq {self._odata_string(resource_type)}"
            )
        if not include_inactive:
            filter_clauses.append("is_active eq true")

        payload: dict[str, Any] = {
            "search": query,
            "count": True,
            "skip": offset,
            "top": limit,
            "select": ",".join(column for column in columns if column != "score"),
        }
        if filter_clauses:
            payload["filter"] = " and ".join(filter_clauses)

        async with self._client(cfg) as client:
            data = await self._search_documents(client, cfg, payload)

        rows = [
            self._shape_row(row, response_format=response_format, include_score=True)
            for row in data.get("value", [])
            if isinstance(row, Mapping)
        ]
        total = data.get("@odata.count")
        next_offset = self._next_offset(offset, len(rows), total, limit)

        return compact(
            {
                "matches": tabular(rows, columns=columns),
                "offset": offset,
                "limit": limit,
                "total": total,
                "next_offset": next_offset,
                "truncated": next_offset is not None,
            }
        )

    async def embed_text(
        self,
        *,
        embedding_endpoint: str,
        embedding_api_version: str,
        embedding_auth_header: str,
        embedding_api_key: str,
        text: str,
        max_text_chars: int,
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Embed text and return safe vector metadata only."""
        if not text.strip():
            raise ValueError("Embedding failed; provide non-empty text.")

        cfg = self._config(
            search_endpoint="https://placeholder.invalid",
            search_api_key="placeholder",
            embedding_endpoint=embedding_endpoint,
            embedding_api_version=embedding_api_version,
            embedding_auth_header=embedding_auth_header,
            embedding_api_key=embedding_api_key,
            timeout_seconds=timeout_seconds,
        )
        max_text_chars = self._clamp_embedding_text_chars(max_text_chars)
        input_text = truncate_text(text, max_text_chars=max_text_chars)

        async with self._client(cfg) as client:
            embedding = await self._embed_text(client, cfg, input_text)

        return compact(
            {
                "dimension_count": len(embedding),
                "first_values": embedding[:5],
                "input_truncated": len(input_text) < len(text),
            }
        )

    async def create_resource(
        self,
        *,
        search_endpoint: str,
        embedding_endpoint: str,
        search_api_key: str,
        embedding_api_key: str,
        document_id: str,
        document_name: str,
        description: str,
        topics: Sequence[str],
        questions_it_answers: Sequence[str],
        does_not_cover: Sequence[str],
        access_groups: Sequence[str],
        sharepoint_url: str,
        last_modified: str,
        search_index_name: str = "rfi-articles",
        search_api_version: str = "2024-07-01",
        embedding_api_version: str = "2024-06-01",
        embedding_auth_header: str = "Ocp-Apim-Subscription-Key",
        doc_type: str | None = None,
        department: str | None = None,
        authority: str | None = None,
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Create a catalog resource row with an embedding."""
        cfg = self._config(
            search_endpoint=search_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            search_api_key=search_api_key,
            embedding_endpoint=embedding_endpoint,
            embedding_api_version=embedding_api_version,
            embedding_auth_header=embedding_auth_header,
            embedding_api_key=embedding_api_key,
            timeout_seconds=timeout_seconds,
        )
        self._validate_document_id(document_id)

        async with self._client(cfg) as client:
            existing = await self._search_by_id(
                client=client,
                cfg=cfg,
                document_id=document_id,
                select="id",
                top=1,
            )
            if existing:
                raise ValueError("Resource already exists – use upsert_catalog_row.")

            row = await self._build_catalog_row(
                client=client,
                cfg=cfg,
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
                action="upload",
            )
            result = await self._index_documents(client, cfg, [row])

        return compact(
            {
                "document_id": document_id,
                "resource_id": document_id,
                "action": "created",
                "rows_changed": self._changed_count(result, default=1),
                "embedding_dimensions": len(row.get("embedding", [])),
            }
        )

    async def upsert_resource(
        self,
        *,
        search_endpoint: str,
        embedding_endpoint: str,
        search_api_key: str,
        embedding_api_key: str,
        document_id: str,
        document_name: str,
        description: str,
        topics: Sequence[str],
        questions_it_answers: Sequence[str],
        does_not_cover: Sequence[str],
        access_groups: Sequence[str],
        sharepoint_url: str,
        last_modified: str,
        search_index_name: str = "rfi-articles",
        search_api_version: str = "2024-07-01",
        embedding_api_version: str = "2024-06-01",
        embedding_auth_header: str = "Ocp-Apim-Subscription-Key",
        doc_type: str | None = None,
        department: str | None = None,
        authority: str | None = None,
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Create or replace a catalog resource row with an embedding."""
        cfg = self._config(
            search_endpoint=search_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            search_api_key=search_api_key,
            embedding_endpoint=embedding_endpoint,
            embedding_api_version=embedding_api_version,
            embedding_auth_header=embedding_auth_header,
            embedding_api_key=embedding_api_key,
            timeout_seconds=timeout_seconds,
        )
        self._validate_document_id(document_id)

        async with self._client(cfg) as client:
            row = await self._build_catalog_row(
                client=client,
                cfg=cfg,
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
                action="mergeOrUpload",
            )
            result = await self._index_documents(client, cfg, [row])

        return compact(
            {
                "document_id": document_id,
                "resource_id": document_id,
                "action": "upserted",
                "rows_changed": self._changed_count(result, default=1),
                "embedding_dimensions": len(row.get("embedding", [])),
            }
        )

    async def upsert_catalog_row(
        self,
        *,
        search_endpoint: str,
        embedding_endpoint: str,
        search_api_key: str,
        embedding_api_key: str,
        document_id: str,
        document_name: str,
        description: str,
        topics: Sequence[str],
        questions_it_answers: Sequence[str],
        does_not_cover: Sequence[str],
        access_groups: Sequence[str],
        sharepoint_url: str,
        last_modified: str,
        search_index_name: str = "rfi-articles",
        search_api_version: str = "2024-07-01",
        embedding_api_version: str = "2024-06-01",
        embedding_auth_header: str = "Ocp-Apim-Subscription-Key",
        doc_type: str | None = None,
        department: str | None = None,
        authority: str | None = None,
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Create or update one catalog row; compatibility wrapper for the tool."""
        return await self.upsert_resource(
            search_endpoint=search_endpoint,
            embedding_endpoint=embedding_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            embedding_api_version=embedding_api_version,
            embedding_auth_header=embedding_auth_header,
            search_api_key=search_api_key,
            embedding_api_key=embedding_api_key,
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

    async def delete_document_rows(
        self,
        *,
        search_endpoint: str,
        search_api_key: str,
        document_id: str,
        search_index_name: str = "rfi-articles",
        search_api_version: str = "2024-07-01",
        hard_delete: bool = False,
        batch_size: int = 100,
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Delete or deactivate all index rows for a document id."""
        if hard_delete:
            result = await self.delete_resource(
                search_endpoint=search_endpoint,
                search_api_key=search_api_key,
                document_id=document_id,
                search_index_name=search_index_name,
                search_api_version=search_api_version,
                batch_size=batch_size,
                timeout_seconds=timeout_seconds,
            )
            return compact(
                {
                    "document_id": document_id,
                    "rows_found": result.get("rows_found", 0),
                    "rows_changed": result.get("rows_changed", 0),
                    "mode": "deleted",
                }
            )

        result = await self.deactivate_resource(
            search_endpoint=search_endpoint,
            search_api_key=search_api_key,
            document_id=document_id,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            batch_size=batch_size,
            timeout_seconds=timeout_seconds,
        )
        return compact(
            {
                "document_id": document_id,
                "rows_found": result.get("rows_found", 0),
                "rows_changed": result.get("rows_changed", 0),
                "mode": "deactivated",
            }
        )

    async def delete_resource(
        self,
        *,
        search_endpoint: str,
        search_api_key: str,
        document_id: str,
        search_index_name: str = "rfi-articles",
        search_api_version: str = "2024-07-01",
        batch_size: int = 100,
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Hard-delete rows for a document id."""
        cfg = self._config(
            search_endpoint=search_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            search_api_key=search_api_key,
            timeout_seconds=timeout_seconds,
        )
        self._validate_document_id(document_id)
        batch_size = self._clamp_batch_size(batch_size)

        rows_found = 0
        rows_changed = 0
        async with self._client(cfg) as client:
            while rows_changed < self.MAX_MUTATION_ROWS:
                ids = await self._document_ids_for_mutation(
                    client=client,
                    cfg=cfg,
                    document_id=document_id,
                    batch_size=batch_size,
                    active_only=False,
                )
                if not ids:
                    break
                rows_found += len(ids)
                documents = [{"@search.action": "delete", "id": row_id} for row_id in ids]
                result = await self._index_documents(client, cfg, documents)
                rows_changed += self._changed_count(result, default=len(ids))
                if len(ids) < batch_size:
                    break

        return compact(
            {
                "document_id": document_id,
                "rows_found": rows_found,
                "rows_changed": rows_changed,
                "mode": "deleted",
                "truncated": rows_changed >= self.MAX_MUTATION_ROWS,
            }
        )

    async def deactivate_resource(
        self,
        *,
        search_endpoint: str,
        search_api_key: str,
        document_id: str,
        search_index_name: str = "rfi-articles",
        search_api_version: str = "2024-07-01",
        batch_size: int = 100,
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Mark active rows for a document id inactive."""
        cfg = self._config(
            search_endpoint=search_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            search_api_key=search_api_key,
            timeout_seconds=timeout_seconds,
        )
        self._validate_document_id(document_id)
        batch_size = self._clamp_batch_size(batch_size)

        rows_found = 0
        rows_changed = 0
        async with self._client(cfg) as client:
            while rows_changed < self.MAX_MUTATION_ROWS:
                ids = await self._document_ids_for_mutation(
                    client=client,
                    cfg=cfg,
                    document_id=document_id,
                    batch_size=batch_size,
                    active_only=True,
                )
                if not ids:
                    break
                rows_found += len(ids)
                documents = [
                    {"@search.action": "merge", "id": row_id, "is_active": False}
                    for row_id in ids
                ]
                result = await self._index_documents(client, cfg, documents)
                rows_changed += self._changed_count(result, default=len(ids))
                if len(ids) < batch_size:
                    break

        return compact(
            {
                "document_id": document_id,
                "rows_found": rows_found,
                "rows_changed": rows_changed,
                "mode": "deactivated",
                "truncated": rows_changed >= self.MAX_MUTATION_ROWS,
            }
        )

    def _config(self, **kwargs: Any) -> DatasourceConfig:
        try:
            return DatasourceConfig(**kwargs)
        except ValueError as exc:
            raise ValueError(
                "Datasource configuration is invalid; check endpoint URLs, API versions, and credentials."
            ) from exc

    def _client(self, cfg: DatasourceConfig) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=httpx.Timeout(float(cfg.timeout_seconds)))

    def _search_url(self, cfg: DatasourceConfig, path: str) -> str:
        base = cfg.search_endpoint.rstrip("/")
        normalized_path = path if path.startswith("/") else f"/{path}"
        return f"{base}{normalized_path}"

    def _embedding_url(self, cfg: DatasourceConfig) -> str:
        if not cfg.embedding_endpoint:
            raise ValueError("Embedding failed; provide the embeddings endpoint.")
        parsed = urlsplit(cfg.embedding_endpoint)
        query_items = parse_qsl(parsed.query, keep_blank_values=True)
        if not any(key.lower() == "api-version" for key, _ in query_items):
            query_items.append(("api-version", cfg.embedding_api_version))
        return urlunsplit(
            (
                parsed.scheme,
                parsed.netloc,
                parsed.path,
                urlencode(query_items),
                parsed.fragment,
            )
        )

    def _search_headers(self, cfg: DatasourceConfig) -> dict[str, str]:
        return {"api-key": cfg.search_api_key, "Content-Type": "application/json"}

    def _embedding_headers(self, cfg: DatasourceConfig) -> dict[str, str]:
        if not cfg.embedding_api_key:
            raise ValueError("Embedding failed; provide the embeddings API key.")
        return {
            cfg.embedding_auth_header: cfg.embedding_api_key,
            "Content-Type": "application/json",
        }

    async def _request_json(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str],
        expected_statuses: set[int],
        service_name: str,
        json: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        attempts = 4
        for attempt in range(attempts):
            try:
                response = await client.request(
                    method,
                    url,
                    headers=dict(headers),
                    json=dict(json) if json is not None else None,
                    params=dict(params) if params is not None else None,
                )
            except httpx.TimeoutException as exc:
                raise TimeoutError(
                    f"{service_name} request timed out; increase timeout_seconds or check network access."
                ) from exc
            except httpx.RequestError as exc:
                raise ConnectionError(
                    f"{service_name} request failed; verify the endpoint and network access."
                ) from exc

            if response.status_code in expected_statuses:
                if not response.content:
                    return {}
                try:
                    parsed = response.json()
                except ValueError as exc:
                    raise ValueError(
                        f"{service_name} returned invalid JSON; check the endpoint configuration."
                    ) from exc
                if isinstance(parsed, dict):
                    return parsed
                raise ValueError(
                    f"{service_name} returned an unexpected JSON shape; check the endpoint configuration."
                )

            if (
                response.status_code in self.RETRYABLE_STATUS_CODES
                and attempt < attempts - 1
            ):
                await asyncio.sleep(self._retry_delay_seconds(response, attempt))
                continue

            self._raise_http_error(service_name, response)

        raise RuntimeError(
            f"{service_name} request failed; retry later or check service availability."
        )

    def _raise_http_error(self, service_name: str, response: httpx.Response) -> None:
        status = response.status_code
        if status in {401, 403}:
            raise PermissionError(
                f"{service_name} rejected the credentials; update the API key."
            )
        if status == 404:
            raise LookupError(
                f"{service_name} resource was not found; verify the endpoint, index name, and API version."
            )
        if status == 400:
            raise ValueError(
                f"{service_name} rejected the request; verify parameters and index schema."
            )
        if status in self.RETRYABLE_STATUS_CODES:
            raise RuntimeError(
                f"{service_name} is temporarily unavailable; retry later or reduce request rate."
            )
        raise RuntimeError(
            f"{service_name} request failed with status {status}; verify datasource configuration."
        )

    def _retry_delay_seconds(self, response: httpx.Response, attempt: int) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(0.0, min(float(retry_after), 10.0))
            except ValueError:
                try:
                    parsed = parsedate_to_datetime(retry_after)
                    delay = (parsed.timestamp() - parsed.now(parsed.tzinfo).timestamp())
                    return max(0.0, min(delay, 10.0))
                except (TypeError, ValueError, OverflowError):
                    pass
        return min(0.5 * (2**attempt), 4.0)

    async def _embed_text(
        self, client: httpx.AsyncClient, cfg: DatasourceConfig, text: str
    ) -> list[float]:
        payload = {"input": text}
        data = await self._request_json(
            client,
            "POST",
            self._embedding_url(cfg),
            headers=self._embedding_headers(cfg),
            json=payload,
            expected_statuses={200},
            service_name="Embeddings endpoint",
        )
        try:
            embedding = data["data"][0]["embedding"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(
                "Embeddings endpoint returned no embedding; verify the embedding deployment."
            ) from exc
        if not isinstance(embedding, list) or not all(
            isinstance(value, int | float) for value in embedding
        ):
            raise ValueError(
                "Embeddings endpoint returned an invalid vector; verify the embedding deployment."
            )
        return [float(value) for value in embedding]

    async def _search_documents(
        self,
        client: httpx.AsyncClient,
        cfg: DatasourceConfig,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        return await self._request_json(
            client,
            "POST",
            self._search_url(
                cfg,
                f"/indexes/{quote(cfg.search_index_name, safe='')}/docs/search",
            ),
            headers=self._search_headers(cfg),
            params={"api-version": cfg.search_api_version},
            json=payload,
            expected_statuses={200},
            service_name="Azure AI Search",
        )

    async def _index_documents(
        self,
        client: httpx.AsyncClient,
        cfg: DatasourceConfig,
        documents: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        if not documents:
            return {"value": []}
        return await self._request_json(
            client,
            "POST",
            self._search_url(
                cfg,
                f"/indexes/{quote(cfg.search_index_name, safe='')}/docs/index",
            ),
            headers=self._search_headers(cfg),
            params={"api-version": cfg.search_api_version},
            json={"value": list(documents)},
            expected_statuses={200, 201, 204},
            service_name="Azure AI Search",
        )

    async def _search_by_id(
        self,
        *,
        client: httpx.AsyncClient,
        cfg: DatasourceConfig,
        document_id: str,
        select: str,
        top: int,
    ) -> list[Mapping[str, Any]]:
        data = await self._search_documents(
            client,
            cfg,
            {
                "search": "*",
                "top": top,
                "select": select,
                "filter": f"id eq {self._odata_string(document_id)}",
            },
        )
        return [row for row in data.get("value", []) if isinstance(row, Mapping)]

    async def _document_ids_for_mutation(
        self,
        *,
        client: httpx.AsyncClient,
        cfg: DatasourceConfig,
        document_id: str,
        batch_size: int,
        active_only: bool,
    ) -> list[str]:
        filter_clauses = [f"document_id eq {self._odata_string(document_id)}"]
        if active_only:
            filter_clauses.append("is_active eq true")
        data = await self._search_documents(
            client,
            cfg,
            {
                "search": "*",
                "top": batch_size,
                "select": "id",
                "filter": " and ".join(filter_clauses),
            },
        )
        ids: list[str] = []
        for row in data.get("value", []):
            if isinstance(row, Mapping) and isinstance(row.get("id"), str):
                ids.append(row["id"])
        return ids

    async def _build_catalog_row(
        self,
        *,
        client: httpx.AsyncClient,
        cfg: DatasourceConfig,
        document_id: str,
        document_name: str,
        description: str,
        topics: Sequence[str],
        questions_it_answers: Sequence[str],
        does_not_cover: Sequence[str],
        access_groups: Sequence[str],
        sharepoint_url: str,
        last_modified: str,
        doc_type: str | None,
        department: str | None,
        authority: str | None,
        action: str,
    ) -> dict[str, Any]:
        self._validate_catalog_inputs(
            document_id=document_id,
            document_name=document_name,
            description=description,
            topics=topics,
            questions_it_answers=questions_it_answers,
            does_not_cover=does_not_cover,
            access_groups=access_groups,
            sharepoint_url=sharepoint_url,
            last_modified=last_modified,
        )
        embedding_input = self._embedding_input(
            document_name=document_name,
            description=description,
            topics=topics,
            questions_it_answers=questions_it_answers,
        )
        embedding = await self._embed_text(client, cfg, embedding_input)
        if len(embedding) != self.VECTOR_DIMENSIONS:
            raise ValueError(
                "Embeddings returned the wrong vector size; configure a 3072-dimensional embedding deployment."
            )

        return compact(
            {
                "@search.action": action,
                "id": document_id,
                "document_id": document_id,
                "document_name": document_name.strip(),
                "resource_type": "catalog",
                "is_active": True,
                "description": description.strip(),
                "topics": self._clean_sequence(topics),
                "questions_it_answers": self._clean_sequence(questions_it_answers),
                "does_not_cover": self._clean_sequence(does_not_cover),
                "access_groups": self._clean_sequence(access_groups),
                "sharepoint_url": sharepoint_url.strip(),
                "last_modified": last_modified.strip(),
                "doc_type": doc_type.strip() if isinstance(doc_type, str) else None,
                "department": department.strip() if isinstance(department, str) else None,
                "authority": authority.strip() if isinstance(authority, str) else None,
                "embedding": embedding,
            }
        )

    def _embedding_input(
        self,
        *,
        document_name: str,
        description: str,
        topics: Sequence[str],
        questions_it_answers: Sequence[str],
    ) -> str:
        parts = [
            f"Document name: {document_name.strip()}",
            f"Description: {description.strip()}",
        ]
        clean_topics = self._clean_sequence(topics)
        if clean_topics:
            parts.append(f"Topics: {'; '.join(clean_topics)}")
        clean_questions = self._clean_sequence(questions_it_answers)
        if clean_questions:
            parts.append(f"Questions it answers: {'; '.join(clean_questions)}")
        return truncate_text("\n".join(parts), max_chars=self.MAX_EMBEDDING_TEXT_CHARS)

    def _embedding_field_dimensions(self, index_definition: Mapping[str, Any]) -> int:
        fields = index_definition.get("fields", [])
        if not isinstance(fields, list):
            raise ValueError(
                "Azure AI Search index definition is invalid; check the index schema."
            )
        for field in fields:
            if not isinstance(field, Mapping) or field.get("name") != "embedding":
                continue
            dimensions = field.get("dimensions", field.get("vectorSearchDimensions"))
            if isinstance(dimensions, int):
                return dimensions
            try:
                return int(dimensions)
            except (TypeError, ValueError):
                break
        raise ValueError(
            "Azure AI Search index has no compatible embedding field; add a 3072-dimensional embedding field."
        )

    def _shape_row(
        self,
        row: Mapping[str, Any],
        *,
        response_format: ResponseFormat,
        include_score: bool = False,
        max_chars: int = 4000,
    ) -> dict[str, Any]:
        columns = (
            self._search_columns_for_response(response_format)
            if include_score
            else self._columns_for_response(response_format)
        )
        shaped: dict[str, Any] = {}
        for column in columns:
            if column == "score":
                shaped[column] = row.get("@search.score", row.get("score"))
                continue
            if column == "embedding":
                continue
            value = row.get(column)
            if isinstance(value, str):
                value = truncate_text(html_to_text(value), max_chars=max_chars)
            shaped[column] = value
        return compact(shaped)

    def _columns_for_response(self, response_format: ResponseFormat) -> list[str]:
        if response_format == "concise":
            return list(self.CONCISE_COLUMNS)
        if response_format == "detailed":
            return list(self.DETAILED_COLUMNS)
        raise ValueError("Invalid response_format; use concise or detailed.")

    def _search_columns_for_response(self, response_format: ResponseFormat) -> list[str]:
        if response_format == "concise":
            return list(self.SEARCH_CONCISE_COLUMNS)
        if response_format == "detailed":
            return list(self.SEARCH_DETAILED_COLUMNS)
        raise ValueError("Invalid response_format; use concise or detailed.")

    def _validate_catalog_inputs(
        self,
        *,
        document_id: str,
        document_name: str,
        description: str,
        topics: Sequence[str],
        questions_it_answers: Sequence[str],
        does_not_cover: Sequence[str],
        access_groups: Sequence[str],
        sharepoint_url: str,
        last_modified: str,
    ) -> None:
        self._validate_document_id(document_id)
        required_text = {
            "document_name": document_name,
            "description": description,
            "sharepoint_url": sharepoint_url,
            "last_modified": last_modified,
        }
        for name, value in required_text.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Create resource failed; provide a non-empty {name}.")
        required_lists = {
            "topics": topics,
            "questions_it_answers": questions_it_answers,
            "does_not_cover": does_not_cover,
            "access_groups": access_groups,
        }
        for name, value in required_lists.items():
            if not self._clean_sequence(value):
                raise ValueError(f"Create resource failed; provide at least one {name} value.")

    def _validate_document_id(self, document_id: str) -> None:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("Document operation failed; provide a non-empty document_id.")
        if any(char in document_id for char in "\r\n"):
            raise ValueError("Document operation failed; provide a key-safe document_id.")

    def _clean_sequence(self, values: Sequence[str]) -> list[str]:
        cleaned: list[str] = []
        for value in values:
            if isinstance(value, str) and value.strip():
                cleaned.append(value.strip())
        return cleaned

    def _odata_string(self, value: str) -> str:
        return "'" + value.replace("'", "''") + "'"

    def _clamp_offset(self, offset: int) -> int:
        try:
            parsed = int(offset)
        except (TypeError, ValueError) as exc:
            raise ValueError("Paging failed; offset must be a nonnegative integer.") from exc
        return max(0, parsed)

    def _clamp_limit(self, limit: int) -> int:
        try:
            parsed = int(limit)
        except (TypeError, ValueError) as exc:
            raise ValueError("Paging failed; limit must be a positive integer.") from exc
        return max(1, min(parsed, self.MAX_PAGE_SIZE))

    def _clamp_batch_size(self, batch_size: int) -> int:
        try:
            parsed = int(batch_size)
        except (TypeError, ValueError) as exc:
            raise ValueError("Mutation failed; batch_size must be a positive integer.") from exc
        return max(1, min(parsed, self.MAX_BATCH_SIZE))

    def _clamp_text_chars(self, max_chars: int) -> int:
        try:
            parsed = int(max_chars)
        except (TypeError, ValueError) as exc:
            raise ValueError("Read failed; max_chars must be a positive integer.") from exc
        return max(100, min(parsed, self.MAX_TEXT_CHARS))

    def _clamp_embedding_text_chars(self, max_text_chars: int) -> int:
        try:
            parsed = int(max_text_chars)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Embedding failed; max_text_chars must be a positive integer."
            ) from exc
        return max(100, min(parsed, self.MAX_EMBEDDING_TEXT_CHARS))

    def _next_offset(
        self, offset: int, row_count: int, total: Any, limit: int
    ) -> int | None:
        if isinstance(total, int):
            next_offset = offset + row_count
            return next_offset if next_offset < total else None
        if row_count >= limit:
            return offset + row_count
        return None

    def _changed_count(self, result: Mapping[str, Any], *, default: int) -> int:
        values = result.get("value")
        if not isinstance(values, list):
            return default
        changed = 0
        for item in values:
            if not isinstance(item, Mapping):
                continue
            if item.get("succeeded", True):
                changed += 1
        return changed

    def _fit_debug_result(self, envelope: dict[str, Any]) -> dict[str, Any]:
        """Keep imported fit_result available for parity with scaffolded helpers."""
        return fit_result(envelope)