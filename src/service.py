"""Datasource logic for the RFI ingest MCP server.

All datasource connection details arrive as method arguments on every call.
This module never reads process configuration or environment variables.
"""

from __future__ import annotations

import asyncio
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
        parsed = urlsplit(value.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("Endpoint must be an absolute http or https URL.")
        return value.strip().rstrip("/")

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
    MAX_MUTATION_ROWS = 1000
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
                self._search_url(cfg, f"/indexes/{quote(cfg.search_index_name, safe='')}"),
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

        resource = self._shape_row(
            rows[0], response_format=response_format, max_chars=max_chars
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
        if resource_type:
            filter_clauses.append(f"resource_type eq {self._odata_string(resource_type)}")
        if not include_inactive:
            filter_clauses.append("is_active eq true")

        payload: dict[str, Any] = {
            "search": query,
            "count": True,
            "skip": offset,
            "top": limit,
            "select": ",".join([c for c in columns if c != "score"]),
        }
        if filter_clauses:
            payload["filter"] = " and ".join(filter_clauses)

        async with self._client(cfg) as client:
            data = await self._search_documents(client, cfg, payload)

        rows = [
            self._shape_row(row, response_format=response_format, include_score=True)
            for row in data.get("value", [])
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
        return await self._write_catalog_resource(
            action="upload",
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
        return await self._write_catalog_resource(
            action="mergeOrUpload",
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

    async def deactivate_resource(
        self,
        *,
        search_endpoint: str,
        search_api_key: str,
        search_index_name: str = "rfi-articles",
        search_api_version: str = "2024-07-01",
        resource_id: str | None = None,
        document_id: str | None = None,
        resource_type: str | None = None,
        max_rows: int = 1000,
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Mark one resource or a bounded set of document rows inactive."""
        cfg = self._config(
            search_endpoint=search_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            search_api_key=search_api_key,
            timeout_seconds=timeout_seconds,
        )
        ids = await self._find_target_ids(
            cfg=cfg,
            resource_id=resource_id,
            document_id=document_id,
            resource_type=resource_type,
            include_inactive=True,
            max_rows=max_rows,
        )
        actions = [
            {"@search.action": "merge", "id": row_id, "is_active": False}
            for row_id in ids
        ]

        async with self._client(cfg) as client:
            result = await self._index_documents(client, cfg, actions)

        return compact(
            {
                "operation": "deactivate",
                "matched": len(ids),
                "updated": result["succeeded"],
                "resource_ids": ids[: self.MAX_PAGE_SIZE],
                "truncated": len(ids) > self.MAX_PAGE_SIZE,
            }
        )

    async def delete_resource(
        self,
        *,
        search_endpoint: str,
        search_api_key: str,
        search_index_name: str = "rfi-articles",
        search_api_version: str = "2024-07-01",
        resource_id: str | None = None,
        document_id: str | None = None,
        resource_type: str | None = None,
        max_rows: int = 1000,
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Delete one resource or a bounded set of document rows."""
        cfg = self._config(
            search_endpoint=search_endpoint,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            search_api_key=search_api_key,
            timeout_seconds=timeout_seconds,
        )
        ids = await self._find_target_ids(
            cfg=cfg,
            resource_id=resource_id,
            document_id=document_id,
            resource_type=resource_type,
            include_inactive=True,
            max_rows=max_rows,
        )
        actions = [{"@search.action": "delete", "id": row_id} for row_id in ids]

        async with self._client(cfg) as client:
            result = await self._index_documents(client, cfg, actions)

        return compact(
            {
                "operation": "delete",
                "matched": len(ids),
                "deleted": result["succeeded"],
                "resource_ids": ids[: self.MAX_PAGE_SIZE],
                "truncated": len(ids) > self.MAX_PAGE_SIZE,
            }
        )

    async def deactivate_document(self, **kwargs: Any) -> dict[str, Any]:
        """Compatibility alias for document deactivation tools."""
        return await self.deactivate_resource(**kwargs)

    async def delete_document(self, **kwargs: Any) -> dict[str, Any]:
        """Compatibility alias for document deletion tools."""
        return await self.delete_resource(**kwargs)

    async def _write_catalog_resource(
        self,
        *,
        action: Literal["upload", "mergeOrUpload"],
        search_endpoint: str,
        embedding_endpoint: str,
        search_index_name: str,
        search_api_version: str,
        embedding_api_version: str,
        embedding_auth_header: str,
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
        doc_type: str | None,
        department: str | None,
        authority: str | None,
        timeout_seconds: int,
    ) -> dict[str, Any]:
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

        row_without_embedding = self._catalog_row(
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
        )
        embedding_input = self._embedding_input(row_without_embedding)

        async with self._client(cfg) as client:
            embedding = await self._embed_text(client, cfg, embedding_input)
            if len(embedding) != self.VECTOR_DIMENSIONS:
                raise ValueError(
                    "Embeddings returned the wrong vector size; configure a 3072-dimensional embedding deployment."
                )

            row = dict(row_without_embedding)
            row["@search.action"] = action
            row["embedding"] = embedding
            result = await self._index_documents(client, cfg, [row])

        safe_resource = self._shape_row(row_without_embedding, response_format="concise")
        return compact(
            {
                "document_id": document_id,
                "resource_id": row_without_embedding["id"],
                "action": action,
                "updated": result["succeeded"],
                "embedding_dimensions": len(embedding),
                "resource": safe_resource,
            }
        )

    async def _find_target_ids(
        self,
        *,
        cfg: DatasourceConfig,
        resource_id: str | None,
        document_id: str | None,
        resource_type: str | None,
        include_inactive: bool,
        max_rows: int,
    ) -> list[str]:
        target_filter: list[str] = []
        if resource_id and resource_id.strip():
            target_filter.append(f"id eq {self._odata_string(resource_id)}")
        elif document_id and document_id.strip():
            target_filter.append(f"document_id eq {self._odata_string(document_id)}")
        else:
            raise ValueError(
                "Mutation failed; provide either resource_id for one row or document_id for document rows."
            )

        if resource_type:
            target_filter.append(f"resource_type eq {self._odata_string(resource_type)}")
        if not include_inactive:
            target_filter.append("is_active eq true")

        max_rows = max(1, min(int(max_rows), self.MAX_MUTATION_ROWS))
        payload = {
            "search": "*",
            "count": True,
            "top": max_rows,
            "select": "id",
            "filter": " and ".join(target_filter),
        }

        async with self._client(cfg) as client:
            data = await self._search_documents(client, cfg, payload)

        rows = data.get("value", [])
        total = data.get("@odata.count", len(rows))
        if total > len(rows):
            raise ValueError(
                "Mutation matched more rows than max_rows; narrow the target or increase max_rows up to the hard limit."
            )

        ids = [str(row.get("id", "")).strip() for row in rows if row.get("id")]
        if not ids:
            raise LookupError(
                "Mutation matched no rows; verify the resource_id or document_id."
            )
        return ids

    def _config(self, **kwargs: Any) -> DatasourceConfig:
        normalized = {
            key: self._plain_secret(value)
            for key, value in kwargs.items()
            if value is not None
        }
        try:
            return DatasourceConfig(**normalized)
        except ValueError as exc:
            raise ValueError(
                "Datasource configuration is invalid; verify endpoints, versions, headers, and keys."
            ) from exc

    def _client(self, cfg: DatasourceConfig) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=httpx.Timeout(float(cfg.timeout_seconds)))

    async def _embed_text(
        self, client: httpx.AsyncClient, cfg: DatasourceConfig, text: str
    ) -> list[float]:
        if not cfg.embedding_endpoint or not cfg.embedding_api_key:
            raise ValueError(
                "Embedding request failed; provide the embedding endpoint and embedding API key."
            )

        data = await self._request_json(
            client,
            "POST",
            self._embedding_url(cfg),
            headers={
                cfg.embedding_auth_header: cfg.embedding_api_key,
                "Content-Type": "application/json",
            },
            json_body={"input": text},
            expected_statuses={200},
            service_name="Embeddings",
        )
        embedding = (
            data.get("data", [{}])[0].get("embedding")
            if isinstance(data.get("data"), list)
            else None
        )
        if not isinstance(embedding, list) or not all(
            isinstance(value, (int, float)) for value in embedding
        ):
            raise ValueError(
                "Embedding response was invalid; verify the embeddings endpoint returns data[0].embedding."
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
                cfg, f"/indexes/{quote(cfg.search_index_name, safe='')}/docs/search"
            ),
            headers={**self._search_headers(cfg), "Content-Type": "application/json"},
            params={"api-version": cfg.search_api_version},
            json_body=dict(payload),
            expected_statuses={200},
            service_name="Azure AI Search",
        )

    async def _index_documents(
        self,
        client: httpx.AsyncClient,
        cfg: DatasourceConfig,
        actions: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        if not actions:
            raise ValueError("Index update failed; no rows were provided.")

        result = await self._request_json(
            client,
            "POST",
            self._search_url(
                cfg, f"/indexes/{quote(cfg.search_index_name, safe='')}/docs/index"
            ),
            headers={**self._search_headers(cfg), "Content-Type": "application/json"},
            params={"api-version": cfg.search_api_version},
            json_body={"value": list(actions)},
            expected_statuses={200, 207},
            service_name="Azure AI Search",
        )

        values = result.get("value", [])
        failures = [
            item
            for item in values
            if item.get("succeeded") is False
            or int(item.get("statusCode", item.get("status", 200)) or 200) >= 400
        ]
        if failures:
            raise RuntimeError(
                "Azure Search index update failed; verify document keys and index schema fields."
            )
        return {"succeeded": len(values) if values else len(actions)}

    async def _request_json(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str],
        expected_statuses: set[int],
        service_name: str,
        params: Mapping[str, Any] | None = None,
        json_body: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        attempts = 4
        for attempt in range(attempts):
            try:
                response = await client.request(
                    method,
                    url,
                    headers=dict(headers),
                    params=dict(params or {}),
                    json=dict(json_body) if json_body is not None else None,
                )
            except httpx.TimeoutException as exc:
                raise TimeoutError(
                    f"{service_name} request timed out; increase timeout_seconds or verify network reachability."
                ) from exc
            except httpx.RequestError as exc:
                raise ConnectionError(
                    f"{service_name} was unreachable; verify the endpoint URL and network access."
                ) from exc

            if (
                response.status_code in self.RETRYABLE_STATUS_CODES
                and attempt < attempts - 1
            ):
                await asyncio.sleep(self._retry_delay(response, attempt))
                continue

            if response.status_code not in expected_statuses:
                self._raise_response_error(response, service_name)

            if response.status_code == 204 or not response.content:
                return {}
            try:
                parsed = response.json()
            except ValueError as exc:
                raise ValueError(
                    f"{service_name} returned invalid JSON; verify the endpoint and API version."
                ) from exc
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"{service_name} returned an unexpected response shape; verify the endpoint and API version."
                )
            return parsed

        raise RuntimeError(
            f"{service_name} stayed busy after retries; try again later or reduce request volume."
        )

    def _raise_response_error(
        self, response: httpx.Response, service_name: str
    ) -> None:
        status = response.status_code
        if status in {401, 403}:
            raise PermissionError(
                f"{service_name} rejected the request; verify the supplied API key has the required permissions."
            )
        if status == 404:
            raise LookupError(
                f"{service_name} resource was not found; verify the endpoint, index name, and API version."
            )
        if status == 400:
            raise ValueError(
                f"{service_name} rejected the request as invalid; verify parameters match the index schema."
            )
        if status in self.RETRYABLE_STATUS_CODES:
            raise RuntimeError(
                f"{service_name} is temporarily unavailable; retry later or reduce request volume."
            )
        raise RuntimeError(
            f"{service_name} request failed with HTTP {status}; verify datasource configuration and request parameters."
        )

    def _retry_delay(self, response: httpx.Response, attempt: int) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return min(float(retry_after), 30.0)
            except ValueError:
                pass
        return min(0.5 * (2**attempt), 8.0)

    def _search_headers(self, cfg: DatasourceConfig) -> dict[str, str]:
        return {"api-key": cfg.search_api_key}

    def _search_url(self, cfg: DatasourceConfig, path: str) -> str:
        return f"{cfg.search_endpoint}{path}"

    def _embedding_url(self, cfg: DatasourceConfig) -> str:
        if not cfg.embedding_endpoint:
            raise ValueError(
                "Embedding request failed; provide the embedding endpoint."
            )
        parsed = urlsplit(cfg.embedding_endpoint)
        query_pairs = parse_qsl(parsed.query, keep_blank_values=True)
        if not any(key == "api-version" for key, _ in query_pairs):
            query_pairs.append(("api-version", cfg.embedding_api_version))
        return urlunsplit(
            (
                parsed.scheme,
                parsed.netloc,
                parsed.path,
                urlencode(query_pairs),
                parsed.fragment,
            )
        )

    def _embedding_field_dimensions(self, index_definition: Mapping[str, Any]) -> int:
        fields = index_definition.get("fields", [])
        if not isinstance(fields, list):
            raise ValueError(
                "Azure Search index definition was invalid; verify the index schema."
            )
        for field in fields:
            if isinstance(field, dict) and field.get("name") == "embedding":
                dimensions = field.get("dimensions", field.get("vectorSearchDimensions"))
                if isinstance(dimensions, int):
                    return dimensions
        raise ValueError(
            "Azure Search index has no embedding field; add a 3072-dimensional embedding vector field."
        )

    def _catalog_row(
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
        doc_type: str | None,
        department: str | None,
        authority: str | None,
    ) -> dict[str, Any]:
        document_id = document_id.strip()
        document_name = document_name.strip()
        description_text = html_to_text(description).strip()
        if not document_id:
            raise ValueError("Create failed; provide a non-empty document_id.")
        if not document_name:
            raise ValueError("Create failed; provide a non-empty document_name.")
        if not description_text:
            raise ValueError("Create failed; provide a non-empty description.")

        row = {
            "id": document_id,
            "document_id": document_id,
            "document_name": document_name,
            "resource_type": "catalog",
            "is_active": True,
            "description": truncate_text(description_text, self.MAX_TEXT_CHARS),
            "topics": self._clean_string_list(topics, "topics"),
            "questions_it_answers": self._clean_string_list(
                questions_it_answers, "questions_it_answers"
            ),
            "does_not_cover": self._clean_string_list(does_not_cover, "does_not_cover"),
            "access_groups": self._clean_string_list(access_groups, "access_groups"),
            "sharepoint_url": sharepoint_url.strip(),
            "last_modified": last_modified.strip(),
            "doc_type": doc_type.strip() if isinstance(doc_type, str) else None,
            "department": department.strip() if isinstance(department, str) else None,
            "authority": authority.strip() if isinstance(authority, str) else None,
        }
        return compact(row)

    def _embedding_input(self, row: Mapping[str, Any]) -> str:
        parts = [
            f"Document: {row.get('document_name', '')}",
            f"Description: {row.get('description', '')}",
            f"Topics: {', '.join(row.get('topics', []) or [])}",
            "Questions it answers: "
            + "; ".join(row.get("questions_it_answers", []) or []),
            "Does not cover: " + "; ".join(row.get("does_not_cover", []) or []),
            f"Document type: {row.get('doc_type', '')}",
            f"Department: {row.get('department', '')}",
            f"Authority: {row.get('authority', '')}",
        ]
        return truncate_text("\n".join(part for part in parts if part), 12000)

    def _clean_string_list(self, values: Sequence[str], field_name: str) -> list[str]:
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            raise ValueError(f"Create failed; {field_name} must be a list of strings.")
        cleaned = [str(value).strip() for value in values if str(value).strip()]
        if not cleaned:
            raise ValueError(f"Create failed; {field_name} must not be empty.")
        return cleaned

    def _shape_row(
        self,
        row: Mapping[str, Any],
        *,
        response_format: ResponseFormat,
        max_chars: int = 4000,
        include_score: bool = False,
    ) -> dict[str, Any]:
        columns = self._columns_for_response(response_format)
        shaped: dict[str, Any] = {}

        if include_score:
            shaped["score"] = row.get("@search.score", row.get("score"))

        for column in columns:
            if column == "embedding" or column.startswith("@search."):
                continue
            value = row.get(column)
            if column == "description" and isinstance(value, str):
                value = truncate_text(html_to_text(value), max_chars)
            elif isinstance(value, str):
                value = truncate_text(value, max_chars)
            shaped[column] = value

        return compact(shaped)

    def _columns_for_response(self, response_format: ResponseFormat) -> list[str]:
        if response_format == "detailed":
            return list(self.DETAILED_COLUMNS)
        return list(self.CONCISE_COLUMNS)

    def _search_columns_for_response(self, response_format: ResponseFormat) -> list[str]:
        if response_format == "detailed":
            return list(self.SEARCH_DETAILED_COLUMNS)
        return list(self.SEARCH_CONCISE_COLUMNS)

    def _odata_string(self, value: str) -> str:
        return "'" + str(value).replace("'", "''") + "'"

    def _clamp_limit(self, limit: int) -> int:
        try:
            value = int(limit)
        except (TypeError, ValueError) as exc:
            raise ValueError("Paging failed; limit must be an integer.") from exc
        return max(1, min(value, self.MAX_PAGE_SIZE))

    def _clamp_offset(self, offset: int) -> int:
        try:
            value = int(offset)
        except (TypeError, ValueError) as exc:
            raise ValueError("Paging failed; offset must be an integer.") from exc
        return max(0, value)

    def _clamp_text_chars(self, max_chars: int) -> int:
        try:
            value = int(max_chars)
        except (TypeError, ValueError) as exc:
            raise ValueError("Read failed; max_chars must be an integer.") from exc
        return max(100, min(value, self.MAX_TEXT_CHARS))

    def _next_offset(
        self, offset: int, returned: int, total: Any, limit: int
    ) -> int | None:
        if isinstance(total, int):
            candidate = offset + returned
            return candidate if candidate < total else None
        return offset + returned if returned >= limit else None

    def _plain_secret(self, value: Any) -> Any:
        getter = getattr(value, "get_secret_value", None)
        if callable(getter):
            return getter()
        return value


service = RfiIngestService()

__all__ = ["DatasourceConfig", "RfiIngestService", "service"]