"""Datasource logic for the Azure AI Search MCP server."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

import httpx

from src.result_budget import compact, fit_result, html_to_text, tabular, truncate_text

API_VERSION = "2024-07-01"
HARD_LIMIT = 50
MAX_TEXT_CHARS = 16_000
CONCISE_TEXT_CHARS = 500
DETAILED_TEXT_CHARS = 4_000
RETRY_STATUSES = {429, 503}


class AzureSearchService:
    """Per-call Azure AI Search operations.

    The datasource connection is supplied on every method call. This class does
    not read datasource settings from the environment and does not cache clients
    or credentials across calls.
    """

    async def test_connection(
        self,
        *,
        api_endpoint: str,
        api_key: str,
        index_name: str | None = None,
        timeout_seconds: int = 15,
    ) -> dict[str, Any]:
        endpoint = self._normalize_endpoint(api_endpoint)
        timeout = self._validate_timeout(timeout_seconds)
        params = {"api-version": API_VERSION}

        async with httpx.AsyncClient(timeout=timeout) as client:
            clean_index = self._clean_optional(index_name)
            if clean_index:
                response = await self._send(
                    client,
                    "GET",
                    f"{endpoint}/indexes/{quote(clean_index, safe='')}",
                    api_key=api_key,
                    params=params,
                    allow_statuses={404},
                )
                if response.status_code == 404:
                    return {
                        "ok": False,
                        "target_type": "index",
                        "index_exists": False,
                        "message": "Azure AI Search is reachable but the configured index was not found; check index_name.",
                    }

                self._json_or_empty(response)
                return {
                    "ok": True,
                    "target_type": "index",
                    "index_exists": True,
                    "message": "Azure AI Search endpoint, API key, and index are reachable.",
                }

            data = await self._request_json(
                client,
                "GET",
                f"{endpoint}/indexes",
                api_key=api_key,
                params=params,
            )
            indexes = data.get("value", [])
            return {
                "ok": True,
                "target_type": "service",
                "index_exists": None,
                "index_count": len(indexes) if isinstance(indexes, list) else None,
                "message": "Azure AI Search endpoint and API key are reachable.",
            }

    async def list_resources(
        self,
        *,
        api_endpoint: str,
        api_key: str,
        resource_type: str,
        index_name: str | None = None,
        limit: int = 50,
        offset: int = 0,
        response_format: str = "concise",
        access_filter: str | None = None,
        active_filter: str | None = "is_active eq true",
        select_fields: list[str] | None = None,
        timeout_seconds: int = 15,
    ) -> dict[str, Any]:
        endpoint = self._normalize_endpoint(api_endpoint)
        timeout = self._validate_timeout(timeout_seconds)
        resource_type = self._require_choice(
            resource_type,
            {"indexes", "fields", "documents", "chunks"},
            "resource_type",
        )
        response_format = self._require_choice(
            response_format,
            {"concise", "detailed"},
            "response_format",
        )
        limit = self._clamp_limit(limit)
        offset = self._safe_offset(offset)

        async with httpx.AsyncClient(timeout=timeout) as client:
            if resource_type == "indexes":
                data = await self._request_json(
                    client,
                    "GET",
                    f"{endpoint}/indexes",
                    api_key=api_key,
                    params={"api-version": API_VERSION},
                )
                indexes = data.get("value", [])
                if not isinstance(indexes, list):
                    indexes = []

                rows = [
                    self._shape_index_row(item, response_format)
                    for item in indexes
                    if isinstance(item, Mapping)
                ]
                page, has_more = self._page_local(rows, limit, offset)
                table = tabular(
                    page,
                    columns=self._columns_for(
                        page,
                        ["name", "fields_count"] if response_format == "concise" else None,
                    ),
                )
                return compact(
                    {
                        "resource_type": resource_type,
                        **table,
                        "total": len(rows),
                        "next_offset": offset + limit if has_more else None,
                        "truncated": has_more,
                        "message": None
                        if page
                        else "No indexes were found; create an index or check service access.",
                    }
                )

            clean_index = self._clean_optional(index_name)
            if not clean_index:
                raise ValueError(
                    f"{resource_type} require index_name; supply the configured Azure Search index name."
                )

            index = await self._get_index(client, endpoint, api_key, clean_index)

            if resource_type == "fields":
                fields = self._flatten_fields(index.get("fields", []))
                rows = [self._shape_field_row(field, response_format) for field in fields]
                page, has_more = self._page_local(rows, limit, offset)
                table = tabular(
                    page,
                    columns=self._columns_for(
                        page,
                        ["path", "name", "type", "key", "searchable", "filterable"]
                        if response_format == "concise"
                        else None,
                    ),
                )
                return compact(
                    {
                        "resource_type": resource_type,
                        **table,
                        "total": len(rows),
                        "next_offset": offset + limit if has_more else None,
                        "truncated": has_more,
                        "message": None
                        if page
                        else "No fields were found; check the index definition.",
                    }
                )

            kind_value = "catalog" if resource_type == "documents" else "chunk"
            filters = self._combine_filters(
                active_filter,
                access_filter,
                self._field_eq("resource_type", kind_value),
            )
            data = await self._search_documents(
                client,
                endpoint,
                api_key,
                clean_index,
                search_text="*",
                limit=limit,
                offset=offset,
                filters=filters,
                select_fields=select_fields,
                count=True,
            )
            docs = self._response_docs(data)
            total = self._response_total(data)
            has_more = len(docs) > limit or (
                total is not None and offset + limit < total
            )
            docs = docs[:limit]
            rows = [
                self._shape_content_row(
                    doc,
                    response_format=response_format,
                    max_chars=DETAILED_TEXT_CHARS,
                )
                for doc in docs
            ]
            table = tabular(
                rows,
                columns=self._columns_for(
                    rows,
                    [
                        "id",
                        "title",
                        "document_name",
                        "section_title",
                        "page_number",
                        "sharepoint_url",
                        "document_id",
                        "resource_type",
                        "score",
                        "snippet",
                    ]
                    if response_format == "concise"
                    else None,
                ),
            )
            return compact(
                {
                    "resource_type": resource_type,
                    **table,
                    "total": total,
                    "next_offset": offset + limit if has_more else None,
                    "truncated": has_more,
                    "message": None
                    if rows
                    else "No visible content was found; adjust active_filter or access_filter.",
                }
            )

    async def get_resource(
        self,
        *,
        api_endpoint: str,
        api_key: str,
        resource_type: str,
        resource_id: str,
        index_name: str | None = None,
        id_field: str | None = None,
        response_format: str = "concise",
        access_filter: str | None = None,
        active_filter: str | None = "is_active eq true",
        max_chars: int = MAX_TEXT_CHARS,
        timeout_seconds: int = 15,
    ) -> dict[str, Any]:
        endpoint = self._normalize_endpoint(api_endpoint)
        timeout = self._validate_timeout(timeout_seconds)
        resource_type = self._require_choice(
            resource_type,
            {"index", "field", "document", "chunk"},
            "resource_type",
        )
        response_format = self._require_choice(
            response_format,
            {"concise", "detailed"},
            "response_format",
        )
        resource_id = self._require_text(resource_id, "resource_id")
        max_chars = self._clamp_text_chars(max_chars)

        async with httpx.AsyncClient(timeout=timeout) as client:
            if resource_type == "index":
                index = await self._get_index(client, endpoint, api_key, resource_id)
                resource = self._shape_index_resource(index, response_format)
                processed, truncated = self._process_for_output(
                    resource,
                    max_chars=max_chars,
                )
                return compact(
                    {
                        "resource_type": resource_type,
                        "resource": processed,
                        "truncated": truncated,
                    }
                )

            clean_index = self._clean_optional(index_name)
            if not clean_index:
                raise ValueError(
                    f"{resource_type} requires index_name; supply the configured Azure Search index name."
                )

            index = await self._get_index(client, endpoint, api_key, clean_index)

            if resource_type == "field":
                fields = self._flatten_fields(index.get("fields", []))
                match = next(
                    (
                        field
                        for field in fields
                        if resource_id == field.get("path")
                        or resource_id == field.get("name")
                    ),
                    None,
                )
                if match is None:
                    raise ValueError(
                        "Field was not found; check resource_id against the field name or path."
                    )
                resource = self._shape_field_resource(match, response_format)
                processed, truncated = self._process_for_output(
                    resource,
                    max_chars=max_chars,
                )
                return compact(
                    {
                        "resource_type": resource_type,
                        "resource": processed,
                        "truncated": truncated,
                    }
                )

            key_field = self._clean_optional(id_field) or self._find_key_field(index)
            kind_value = "catalog" if resource_type == "document" else "chunk"
            filters = self._combine_filters(
                self._field_eq(key_field, resource_id),
                active_filter,
                access_filter,
                self._field_eq("resource_type", kind_value),
            )
            data = await self._search_documents(
                client,
                endpoint,
                api_key,
                clean_index,
                search_text="*",
                limit=1,
                offset=0,
                filters=filters,
                select_fields=None,
                count=True,
            )
            docs = self._response_docs(data)
            if not docs:
                raise ValueError(
                    "Resource was not found or is not visible; check resource_id and access_filter."
                )

            if response_format == "concise":
                resource = self._shape_content_row(
                    docs[0],
                    response_format="concise",
                    max_chars=min(max_chars, CONCISE_TEXT_CHARS),
                )
            else:
                resource = self._shape_detailed_document(docs[0], max_chars=max_chars)
            processed, truncated = self._process_for_output(
                resource,
                max_chars=max_chars,
            )
            return compact(
                {
                    "resource_type": resource_type,
                    "resource": processed,
                    "truncated": truncated,
                }
            )

    async def search(
        self,
        *,
        api_endpoint: str,
        index_name: str,
        api_key: str,
        query: str,
        resource_type: str = "catalog",
        document_ids: list[str] | None = None,
        document_id_field: str = "document_id",
        kind_field: str = "resource_type",
        limit: int = 10,
        offset: int = 0,
        response_format: str = "concise",
        access_filter: str | None = None,
        active_filter: str | None = "is_active eq true",
        select_fields: list[str] | None = None,
        semantic_configuration: str | None = None,
        max_chars: int = MAX_TEXT_CHARS,
        timeout_seconds: int = 15,
    ) -> dict[str, Any]:
        endpoint = self._normalize_endpoint(api_endpoint)
        index_name = self._require_text(index_name, "index_name")
        query = self._require_text(query, "query")
        timeout = self._validate_timeout(timeout_seconds)
        resource_type = self._require_choice(
            resource_type,
            {"catalog", "chunks", "documents"},
            "resource_type",
        )
        response_format = self._require_choice(
            response_format,
            {"concise", "detailed"},
            "response_format",
        )
        limit = self._clamp_limit(limit)
        offset = self._safe_offset(offset)
        max_chars = self._clamp_text_chars(max_chars)

        kind_value = {"catalog": "catalog", "chunks": "chunk", "documents": "catalog"}[
            resource_type
        ]
        filters = self._combine_filters(
            active_filter,
            access_filter,
            self._field_eq(kind_field, kind_value)
            if self._clean_optional(kind_field)
            else None,
            self._document_ids_filter(document_id_field, document_ids),
        )

        async with httpx.AsyncClient(timeout=timeout) as client:
            data = await self._search_documents(
                client,
                endpoint,
                api_key,
                index_name,
                search_text=query,
                limit=limit,
                offset=offset,
                filters=filters,
                select_fields=select_fields,
                count=True,
                semantic_configuration=semantic_configuration,
            )

        docs = self._response_docs(data)
        total = self._response_total(data)
        has_more = len(docs) > limit or (total is not None and offset + limit < total)
        docs = docs[:limit]

        row_max_chars = CONCISE_TEXT_CHARS if response_format == "concise" else max_chars
        rows = [
            self._shape_content_row(
                doc,
                response_format=response_format,
                max_chars=row_max_chars,
            )
            for doc in docs
        ]
        table = tabular(
            rows,
            columns=self._columns_for(
                rows,
                [
                    "id",
                    "title",
                    "document_name",
                    "section_title",
                    "page_number",
                    "sharepoint_url",
                    "document_id",
                    "resource_type",
                    "score",
                    "snippet",
                ]
                if response_format == "concise"
                else None,
            ),
        )
        return compact(
            {
                "query": query,
                "resource_type": resource_type,
                **table,
                "total": total,
                "next_offset": offset + limit if has_more else None,
                "truncated": has_more,
                "message": None
                if rows
                else "No visible results were found; adjust the query, document_ids, or access_filter.",
            }
        )

    async def create_resource(
        self,
        *,
        api_endpoint: str,
        index_name: str,
        api_key: str,
        resource_type: str,
        document: dict[str, Any],
        action: str = "mergeOrUpload",
        id_field: str | None = None,
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        endpoint = self._normalize_endpoint(api_endpoint)
        index_name = self._require_text(index_name, "index_name")
        resource_type = self._require_choice(
            resource_type,
            {"document", "chunk"},
            "resource_type",
        )
        action = self._require_choice(action, {"upload", "mergeOrUpload"}, "action")
        timeout = self._validate_timeout(timeout_seconds)

        if not isinstance(document, dict) or not document:
            raise ValueError("Document must be a non-empty object including the key field.")
        if self._contains_secretish_key(document):
            raise ValueError(
                "Document contains credential-like fields; remove api keys, tokens, passwords, and secrets before indexing."
            )

        async with httpx.AsyncClient(timeout=timeout) as client:
            index = await self._get_index(client, endpoint, api_key, index_name)
            key_field = self._clean_optional(id_field) or self._find_key_field(index)
            if key_field not in document:
                raise ValueError(
                    f"Document is missing key field {key_field!r}; include it or supply id_field."
                )

            payload = {"value": [{"@search.action": action, **document}]}
            data = await self._request_json(
                client,
                "POST",
                f"{endpoint}/indexes/{quote(index_name, safe='')}/docs/index",
                api_key=api_key,
                params={"api-version": API_VERSION},
                json=payload,
            )

        results = data.get("value", [])
        if not isinstance(results, list):
            results = []
        failed = [item for item in results if not bool(item.get("succeeded"))]
        if failed:
            message = self._azure_item_error(failed[0])
            raise ValueError(
                f"Document indexing was rejected; change the document fields or action. {message}"
            )

        return compact(
            {
                "action": action,
                "resource_type": resource_type,
                "key": document.get(key_field),
                "succeeded": True,
                "result_count": len(results) if results else 1,
            }
        )

    async def delete_resource(
        self,
        *,
        api_endpoint: str,
        index_name: str,
        api_key: str,
        resource_type: str,
        resource_id: str,
        id_field: str | None = None,
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        endpoint = self._normalize_endpoint(api_endpoint)
        index_name = self._require_text(index_name, "index_name")
        resource_type = self._require_choice(
            resource_type,
            {"document", "chunk"},
            "resource_type",
        )
        resource_id = self._require_text(resource_id, "resource_id")
        timeout = self._validate_timeout(timeout_seconds)

        async with httpx.AsyncClient(timeout=timeout) as client:
            index = await self._get_index(client, endpoint, api_key, index_name)
            key_field = self._clean_optional(id_field) or self._find_key_field(index)
            payload = {
                "value": [
                    {
                        "@search.action": "delete",
                        key_field: resource_id,
                    }
                ]
            }
            data = await self._request_json(
                client,
                "POST",
                f"{endpoint}/indexes/{quote(index_name, safe='')}/docs/index",
                api_key=api_key,
                params={"api-version": API_VERSION},
                json=payload,
            )

        results = data.get("value", [])
        if not isinstance(results, list):
            results = []
        failed = [item for item in results if not bool(item.get("succeeded"))]
        if failed:
            message = self._azure_item_error(failed[0])
            raise ValueError(
                f"Document delete was rejected; check resource_id and id_field. {message}"
            )

        return compact(
            {
                "action": "delete",
                "resource_type": resource_type,
                "key": resource_id,
                "succeeded": True,
                "result_count": len(results) if results else 1,
            }
        )

    async def _get_index(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        api_key: str,
        index_name: str,
    ) -> dict[str, Any]:
        data = await self._request_json(
            client,
            "GET",
            f"{endpoint}/indexes/{quote(index_name, safe='')}",
            api_key=api_key,
            params={"api-version": API_VERSION},
        )
        if not isinstance(data, dict):
            raise ValueError("Index definition was not returned; check index_name.")
        return data

    async def _search_documents(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        api_key: str,
        index_name: str,
        *,
        search_text: str,
        limit: int,
        offset: int,
        filters: str | None = None,
        select_fields: list[str] | None = None,
        count: bool = True,
        semantic_configuration: str | None = None,
        vector_field: str = "embedding",
    ) -> dict[str, Any]:
        requested = self._clamp_limit(limit) + 1
        body: dict[str, Any] = {
            "search": search_text,
            "top": requested,
            "skip": self._safe_offset(offset),
            "count": count,
        }

        clean_filter = self._clean_optional(filters)
        if clean_filter:
            body["filter"] = clean_filter

        clean_select = self._clean_field_list(select_fields)
        if clean_select:
            body["select"] = ",".join(clean_select)

        clean_semantic = self._clean_optional(semantic_configuration)
        if clean_semantic and search_text.strip() != "*":
            body["queryType"] = "semantic"
            body["semanticConfiguration"] = clean_semantic

        if search_text.strip() != "*" and self._clean_optional(vector_field):
            body["vectorQueries"] = [
                {
                    "kind": "text",
                    "text": search_text,
                    "fields": vector_field.strip(),
                    "k": max(50, requested),
                }
            ]
            body["vectorFilterMode"] = "preFilter"

        return await self._request_json(
            client,
            "POST",
            f"{endpoint}/indexes/{quote(index_name, safe='')}/docs/search",
            api_key=api_key,
            params={"api-version": API_VERSION},
            json=body,
        )

    async def _request_json(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        *,
        api_key: str,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        response = await self._send(
            client,
            method,
            url,
            api_key=api_key,
            params=params,
            json=json,
        )
        data = self._json_or_empty(response)
        if not isinstance(data, dict):
            raise ValueError("Azure AI Search returned an unexpected response; retry the request or check the target resource.")
        return data

    async def _send(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        *,
        api_key: str,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        allow_statuses: set[int] | None = None,
    ) -> httpx.Response:
        if not api_key:
            raise ValueError("API key is empty; supply the Azure AI Search api_key.")
        allowed = allow_statuses or set()
        headers = {"api-key": api_key, "Content-Type": "application/json"}

        last_error: Exception | None = None
        for attempt in range(4):
            try:
                response = await client.request(
                    method,
                    url,
                    headers=headers,
                    params=params,
                    json=json,
                )
            except httpx.TimeoutException as exc:
                raise TimeoutError(
                    "Azure AI Search did not respond before timeout_seconds; increase timeout_seconds or check network access."
                ) from exc
            except httpx.RequestError as exc:
                raise ConnectionError(
                    "Azure AI Search was unreachable; check api_endpoint and network access."
                ) from exc

            if response.status_code in RETRY_STATUSES and attempt < 3:
                await asyncio.sleep(0.5 * (2**attempt))
                continue

            if 200 <= response.status_code < 300 or response.status_code in allowed:
                return response

            last_error = RuntimeError(self._http_error_message(response))
            break

        if last_error is not None:
            raise last_error
        raise RuntimeError("Azure AI Search request failed; retry the operation.")

    def _http_error_message(self, response: httpx.Response) -> str:
        details = self._extract_error_message(response)
        status = response.status_code
        if status in {401, 403}:
            return f"Azure AI Search rejected the credentials or permissions with HTTP {status}; check api_key and index access."
        if status == 404:
            return f"Azure AI Search returned HTTP 404; check api_endpoint, index_name, and resource ids."
        if status == 400:
            return f"Azure AI Search rejected the request with HTTP 400; check filters, select_fields, and query syntax. {details}"
        if status in RETRY_STATUSES:
            return f"Azure AI Search is throttling or unavailable with HTTP {status}; retry later or reduce request size."
        return f"Azure AI Search returned HTTP {status}; check datasource parameters and request options. {details}"

    def _extract_error_message(self, response: httpx.Response) -> str:
        try:
            data = response.json()
        except ValueError:
            text = response.text.strip()
            return truncate_text(text, 300) if text else ""

        if isinstance(data, Mapping):
            error = data.get("error")
            if isinstance(error, Mapping):
                message = error.get("message") or error.get("code")
                return str(message) if message else ""
            if isinstance(error, str):
                return error
            message = data.get("message")
            if isinstance(message, str):
                return message
        return ""

    def _json_or_empty(self, response: httpx.Response) -> dict[str, Any] | list[Any]:
        if response.status_code == 204 or not response.content:
            return {}
        try:
            data = response.json()
        except ValueError as exc:
            raise ValueError("Azure AI Search returned non-JSON data; check the endpoint and API version.") from exc
        if isinstance(data, (dict, list)):
            return data
        raise ValueError("Azure AI Search returned an unexpected JSON value; retry the request.")

    def _normalize_endpoint(self, api_endpoint: str) -> str:
        endpoint = self._require_text(api_endpoint, "api_endpoint")
        if not endpoint.startswith(("https://", "http://")):
            endpoint = f"https://{endpoint}"
        endpoint = endpoint.rstrip("/")
        marker = "/indexes"
        index_pos = endpoint.lower().find(marker)
        if index_pos != -1:
            endpoint = endpoint[:index_pos]
        return endpoint.rstrip("/")

    def _validate_timeout(self, timeout_seconds: int) -> float:
        try:
            timeout = float(timeout_seconds)
        except (TypeError, ValueError) as exc:
            raise ValueError("timeout_seconds must be a positive number.") from exc
        if timeout <= 0:
            raise ValueError("timeout_seconds must be greater than zero.")
        return min(timeout, 120.0)

    def _clamp_limit(self, limit: int) -> int:
        try:
            value = int(limit)
        except (TypeError, ValueError) as exc:
            raise ValueError("limit must be a positive integer.") from exc
        if value <= 0:
            raise ValueError("limit must be greater than zero.")
        return min(value, HARD_LIMIT)

    def _safe_offset(self, offset: int) -> int:
        try:
            value = int(offset)
        except (TypeError, ValueError) as exc:
            raise ValueError("offset must be a non-negative integer.") from exc
        if value < 0:
            raise ValueError("offset must be zero or greater.")
        return value

    def _clamp_text_chars(self, max_chars: int) -> int:
        try:
            value = int(max_chars)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_chars must be a positive integer.") from exc
        if value <= 0:
            raise ValueError("max_chars must be greater than zero.")
        return min(value, MAX_TEXT_CHARS)

    def _require_text(self, value: Any, name: str) -> str:
        if not isinstance(value, str):
            raise ValueError(f"{name} must be a non-empty string.")
        clean = value.strip()
        if not clean:
            raise ValueError(f"{name} must be a non-empty string.")
        return clean

    def _clean_optional(self, value: str | None) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            return None
        clean = value.strip()
        return clean or None

    def _require_choice(self, value: str, allowed: set[str], name: str) -> str:
        clean = self._require_text(value, name)
        if clean not in allowed:
            choices = ", ".join(sorted(allowed))
            raise ValueError(f"{name} must be one of: {choices}.")
        return clean

    def _clean_field_list(self, fields: list[str] | None) -> list[str]:
        if not fields:
            return []
        clean: list[str] = []
        for field in fields:
            if not isinstance(field, str):
                continue
            value = field.strip()
            if value and "," not in value:
                clean.append(value)
        return clean

    def _page_local(
        self,
        rows: list[dict[str, Any]],
        limit: int,
        offset: int,
    ) -> tuple[list[dict[str, Any]], bool]:
        page = rows[offset : offset + limit + 1]
        return page[:limit], len(page) > limit

    def _combine_filters(self, *parts: str | None) -> str | None:
        clean = [part.strip() for part in parts if isinstance(part, str) and part.strip()]
        if not clean:
            return None
        return " and ".join(f"({part})" for part in clean)

    def _field_eq(self, field: str, value: Any) -> str:
        clean_field = self._require_text(field, "field")
        if isinstance(value, bool):
            return f"{clean_field} eq {'true' if value else 'false'}"
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return f"{clean_field} eq {value}"
        return f"{clean_field} eq '{self._escape_odata_literal(str(value))}'"

    def _document_ids_filter(
        self,
        document_id_field: str,
        document_ids: list[str] | None,
    ) -> str | None:
        if not document_ids:
            return None
        field = self._require_text(document_id_field, "document_id_field")
        clauses = [
            self._field_eq(field, doc_id)
            for doc_id in document_ids
            if isinstance(doc_id, str) and doc_id.strip()
        ]
        if not clauses:
            return None
        return " or ".join(f"({clause})" for clause in clauses)

    def _escape_odata_literal(self, value: str) -> str:
        return value.replace("'", "''")

    def _response_docs(self, data: Mapping[str, Any]) -> list[dict[str, Any]]:
        value = data.get("value", [])
        if not isinstance(value, list):
            return []
        return [dict(item) for item in value if isinstance(item, Mapping)]

    def _response_total(self, data: Mapping[str, Any]) -> int | None:
        total = data.get("@odata.count")
        if isinstance(total, int):
            return total
        if isinstance(total, float):
            return int(total)
        return None

    def _shape_index_row(
        self,
        index: Mapping[str, Any],
        response_format: str,
    ) -> dict[str, Any]:
        fields = index.get("fields", [])
        row: dict[str, Any] = {
            "name": index.get("name"),
            "fields_count": len(fields) if isinstance(fields, list) else None,
        }
        if response_format == "detailed":
            row.update(
                {
                    "scoring_profiles_count": len(index.get("scoringProfiles", []) or []),
                    "semantic_configurations_count": len(
                        (index.get("semantic") or {}).get("configurations", []) or []
                    )
                    if isinstance(index.get("semantic"), Mapping)
                    else None,
                    "vector_search": bool(index.get("vectorSearch")),
                }
            )
        return compact(row)

    def _shape_index_resource(
        self,
        index: Mapping[str, Any],
        response_format: str,
    ) -> dict[str, Any]:
        if response_format == "concise":
            return compact(
                {
                    "name": index.get("name"),
                    "fields": [
                        {
                            "name": field.get("name"),
                            "type": field.get("type"),
                            "key": field.get("key"),
                            "searchable": field.get("searchable"),
                            "filterable": field.get("filterable"),
                        }
                        for field in index.get("fields", [])
                        if isinstance(field, Mapping)
                    ],
                }
            )
        return compact(dict(index))

    def _flatten_fields(
        self,
        fields: Any,
        *,
        prefix: str = "",
    ) -> list[dict[str, Any]]:
        if not isinstance(fields, list):
            return []

        flattened: list[dict[str, Any]] = []
        for field in fields:
            if not isinstance(field, Mapping):
                continue
            name = str(field.get("name") or "")
            path = f"{prefix}/{name}" if prefix and name else name
            row = dict(field)
            row["path"] = path
            flattened.append(row)

            nested = field.get("fields")
            if isinstance(nested, list):
                flattened.extend(self._flatten_fields(nested, prefix=path))
        return flattened

    def _shape_field_row(
        self,
        field: Mapping[str, Any],
        response_format: str,
    ) -> dict[str, Any]:
        row = {
            "path": field.get("path") or field.get("name"),
            "name": field.get("name"),
            "type": field.get("type"),
            "key": field.get("key"),
            "searchable": field.get("searchable"),
            "filterable": field.get("filterable"),
        }
        if response_format == "detailed":
            row.update(
                {
                    "sortable": field.get("sortable"),
                    "facetable": field.get("facetable"),
                    "retrievable": field.get("retrievable"),
                    "analyzer": field.get("analyzer"),
                    "search_analyzer": field.get("searchAnalyzer"),
                    "index_analyzer": field.get("indexAnalyzer"),
                    "dimensions": field.get("dimensions"),
                    "vector_search_profile": field.get("vectorSearchProfile"),
                }
            )
        return compact(row)

    def _shape_field_resource(
        self,
        field: Mapping[str, Any],
        response_format: str,
    ) -> dict[str, Any]:
        if response_format == "concise":
            return self._shape_field_row(field, response_format)
        return compact(dict(field))

    def _shape_content_row(
        self,
        doc: Mapping[str, Any],
        *,
        response_format: str,
        max_chars: int,
    ) -> dict[str, Any]:
        if response_format == "detailed":
            return self._shape_detailed_document(doc, max_chars=max_chars)

        snippet = self._first_text(
            doc,
            [
                "@search.highlights",
                "snippet",
                "summary",
                "description",
                "text",
                "content",
                "chunk",
                "tables",
            ],
        )
        title = self._first_value(
            doc,
            ["title", "document_name", "name", "section_title"],
        )

        row = {
            "id": self._first_value(
                doc,
                ["id", "key", "chunk_id", "resource_id", "document_key"],
            )
            or self._first_value(doc, ["document_id"]),
            "title": title,
            "document_name": doc.get("document_name"),
            "section_title": doc.get("section_title"),
            "page_number": doc.get("page_number"),
            "sharepoint_url": doc.get("sharepoint_url") or doc.get("url"),
            "document_id": doc.get("document_id"),
            "resource_type": doc.get("resource_type"),
            "score": doc.get("@search.score"),
            "reranker_score": doc.get("@search.rerankerScore"),
            "source": doc.get("source"),
            "url": doc.get("url"),
            "snippet": truncate_text(html_to_text(str(snippet)), max_chars)
            if snippet is not None
            else None,
        }
        return compact(row)

    def _shape_detailed_document(
        self,
        doc: Mapping[str, Any],
        *,
        max_chars: int,
    ) -> dict[str, Any]:
        shaped: dict[str, Any] = {}
        for key, value in doc.items():
            if self._is_credential_key(key):
                continue
            shaped[key] = self._shape_value(value, max_chars=max_chars)
        return compact(shaped)

    def _shape_value(self, value: Any, *, max_chars: int) -> Any:
        if isinstance(value, str):
            text = html_to_text(value) if "<" in value and ">" in value else value
            return truncate_text(text, max_chars)
        if isinstance(value, list):
            return [self._shape_value(item, max_chars=max_chars) for item in value]
        if isinstance(value, Mapping):
            return {
                str(key): self._shape_value(item, max_chars=max_chars)
                for key, item in value.items()
                if not self._is_credential_key(str(key))
            }
        return value

    def _first_value(self, doc: Mapping[str, Any], keys: list[str]) -> Any:
        for key in keys:
            value = doc.get(key)
            if value not in (None, "", [], {}):
                return value
        return None

    def _first_text(self, doc: Mapping[str, Any], keys: list[str]) -> str | None:
        for key in keys:
            value = doc.get(key)
            if value in (None, "", [], {}):
                continue
            if key == "@search.highlights" and isinstance(value, Mapping):
                fragments: list[str] = []
                for highlight_value in value.values():
                    if isinstance(highlight_value, list):
                        fragments.extend(str(item) for item in highlight_value[:3])
                    elif isinstance(highlight_value, str):
                        fragments.append(highlight_value)
                if fragments:
                    return " ".join(fragments)
            if isinstance(value, list):
                return " ".join(str(item) for item in value[:5])
            return str(value)
        return None

    def _columns_for(
        self,
        rows: list[dict[str, Any]],
        preferred: list[str] | None = None,
    ) -> list[str]:
        if preferred:
            columns = [
                column
                for column in preferred
                if any(isinstance(row, Mapping) and column in row for row in rows)
            ]
            for row in rows:
                for key in row:
                    if key not in columns:
                        columns.append(key)
            return columns

        columns: list[str] = []
        for row in rows:
            for key in row:
                if key not in columns:
                    columns.append(key)
        return columns

    def _find_key_field(self, index: Mapping[str, Any]) -> str:
        fields = index.get("fields", [])
        if isinstance(fields, list):
            for field in fields:
                if isinstance(field, Mapping) and field.get("key") is True:
                    name = field.get("name")
                    if isinstance(name, str) and name.strip():
                        return name.strip()
        raise ValueError(
            "Index key field was not found; supply id_field or check the index definition."
        )

    def _contains_secretish_key(self, value: Any) -> bool:
        if isinstance(value, Mapping):
            for key, item in value.items():
                if self._is_credential_key(str(key)):
                    return True
                if self._contains_secretish_key(item):
                    return True
        elif isinstance(value, list):
            return any(self._contains_secretish_key(item) for item in value)
        return False

    def _is_credential_key(self, key: str) -> bool:
        normalized = key.lower().replace("-", "_").replace(" ", "_")
        forbidden = ("api_key", "apikey", "password", "secret", "token", "credential")
        return any(part in normalized for part in forbidden)

    def _process_for_output(
        self,
        value: Any,
        *,
        max_chars: int,
    ) -> tuple[Any, bool]:
        truncated = False

        def process(item: Any) -> Any:
            nonlocal truncated
            if isinstance(item, str):
                text = html_to_text(item) if "<" in item and ">" in item else item
                shortened = truncate_text(text, max_chars)
                if shortened != text:
                    truncated = True
                return shortened
            if isinstance(item, list):
                return [process(child) for child in item]
            if isinstance(item, Mapping):
                return {
                    str(key): process(child)
                    for key, child in item.items()
                    if not self._is_credential_key(str(key))
                }
            return item

        return compact(process(value)), truncated

    def _azure_item_error(self, item: Mapping[str, Any]) -> str:
        message = (
            item.get("errorMessage")
            or item.get("message")
            or item.get("statusCode")
            or "Azure did not provide a per-document error."
        )
        return truncate_text(str(message), 300)


__all__ = ["AzureSearchService"]