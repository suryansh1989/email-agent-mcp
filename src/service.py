"""Datasource logic for the Azure AI Search MCP server."""

from __future__ import annotations

import json
from typing import Any, Mapping
from urllib.parse import quote

import httpx

from src.result_budget import compact, fit_result, html_to_text, tabular, truncate_text

API_VERSION = "2024-07-01"
HARD_LIMIT = 50
MAX_TEXT_CHARS = 16_000
CONCISE_TEXT_CHARS = 500
DETAILED_TEXT_CHARS = 2_000


class AzureSearchService:
    """Per-call Azure AI Search operations.

    This class does not read datasource settings from the environment and does
    not cache clients or credentials. Every public method opens and closes its
    own HTTP client for the supplied datasource parameters.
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
            if self._clean_optional(index_name):
                url = f"{endpoint}/indexes/{quote(index_name.strip(), safe='')}"
                response = await self._send(
                    client,
                    "GET",
                    url,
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

            url = f"{endpoint}/indexes"
            response = await self._send(client, "GET", url, api_key=api_key, params=params)
            data = self._json_or_empty(response)
            return {
                "ok": True,
                "target_type": "service",
                "index_exists": None,
                "index_count": len(data.get("value", [])) if isinstance(data.get("value"), list) else None,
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
        resource_type = self._require_choice(resource_type, {"indexes", "fields", "documents", "chunks"}, "resource_type")
        response_format = self._require_choice(response_format, {"concise", "detailed"}, "response_format")
        limit = self._clamp_limit(limit)
        offset = self._safe_offset(offset)

        async with httpx.AsyncClient(timeout=timeout) as client:
            if resource_type == "indexes":
                data = await self._request_json(client, "GET", f"{endpoint}/indexes", api_key=api_key)
                indexes = data.get("value", [])
                if not isinstance(indexes, list):
                    indexes = []
                rows = [self._shape_index_row(item, response_format) for item in indexes if isinstance(item, Mapping)]
                page, has_more = self._page_local(rows, limit, offset)
                columns = self._columns_for(page, ["name", "fields_count"] if response_format == "concise" else None)
                table = tabular(page, columns=columns)
                return compact(
                    {
                        "resource_type": resource_type,
                        **table,
                        "total": len(rows),
                        "next_offset": offset + limit if has_more else None,
                        "truncated": has_more,
                        "message": None if page else "No indexes were found; create an index or check service access.",
                    }
                )

            if not self._clean_optional(index_name):
                raise ValueError(f"{resource_type} require index_name; supply the configured Azure Search index name.")

            index = await self._get_index(client, endpoint, api_key, index_name.strip())

            if resource_type == "fields":
                fields = self._flatten_fields(index.get("fields", []))
                rows = [self._shape_field_row(field, response_format) for field in fields]
                page, has_more = self._page_local(rows, limit, offset)
                columns = self._columns_for(
                    page,
                    ["path", "name", "type", "key", "searchable", "filterable"]
                    if response_format == "concise"
                    else None,
                )
                table = tabular(page, columns=columns)
                return compact(
                    {
                        "resource_type": resource_type,
                        **table,
                        "total": len(rows),
                        "next_offset": offset + limit if has_more else None,
                        "truncated": has_more,
                        "message": None if page else "No fields were found; check the index definition.",
                    }
                )

            kind = "document" if resource_type == "documents" else "chunk"
            filters = self._combine_filters(
                active_filter,
                access_filter,
                self._field_eq("resource_type", kind),
            )
            data = await self._search_documents(
                client,
                endpoint,
                api_key,
                index_name.strip(),
                search_text="*",
                limit=limit,
                offset=offset,
                filters=filters,
                select_fields=select_fields,
                count=True,
            )
            docs = self._response_docs(data)
            total = self._response_total(data)
            has_more = len(docs) > limit or (total is not None and offset + limit < total)
            docs = docs[:limit]
            rows = [
                self._shape_content_row(doc, response_format=response_format, max_chars=DETAILED_TEXT_CHARS)
                for doc in docs
            ]
            columns = self._columns_for(
                rows,
                ["id", "title", "document_id", "resource_type", "source", "url", "snippet"]
                if response_format == "concise"
                else None,
            )
            table = tabular(rows, columns=columns)
            return compact(
                {
                    "resource_type": resource_type,
                    **table,
                    "total": total,
                    "next_offset": offset + limit if has_more else None,
                    "truncated": has_more,
                    "message": None if rows else "No visible content was found; adjust active_filter or access_filter.",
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
        resource_type = self._require_choice(resource_type, {"index", "field", "document", "chunk"}, "resource_type")
        response_format = self._require_choice(response_format, {"concise", "detailed"}, "response_format")
        resource_id = self._require_text(resource_id, "resource_id")
        max_chars = self._clamp_text_chars(max_chars)

        async with httpx.AsyncClient(timeout=timeout) as client:
            if resource_type == "index":
                target_index = resource_id
                index = await self._get_index(client, endpoint, api_key, target_index)
                resource = self._shape_index_resource(index, response_format)
                processed, truncated = self._process_for_output(resource, max_chars=max_chars)
                return compact({"resource_type": resource_type, "resource": processed, "truncated": truncated})

            if not self._clean_optional(index_name):
                raise ValueError(f"{resource_type} requires index_name; supply the configured Azure Search index name.")

            index = await self._get_index(client, endpoint, api_key, index_name.strip())

            if resource_type == "field":
                fields = self._flatten_fields(index.get("fields", []))
                match = next(
                    (
                        field
                        for field in fields
                        if resource_id == field.get("path") or resource_id == field.get("name")
                    ),
                    None,
                )
                if match is None:
                    raise ValueError("Field was not found; check resource_id against the field name or path.")
                resource = self._shape_field_resource(match, response_format)
                processed, truncated = self._process_for_output(resource, max_chars=max_chars)
                return compact({"resource_type": resource_type, "resource": processed, "truncated": truncated})

            key_field = self._clean_optional(id_field) or self._find_key_field(index)
            kind_filter = self._field_eq("resource_type", resource_type)
            filters = self._combine_filters(
                self._field_eq(key_field, resource_id),
                active_filter,
                access_filter,
                kind_filter,
            )
            data = await self._search_documents(
                client,
                endpoint,
                api_key,
                index_name.strip(),
                search_text="*",
                limit=1,
                offset=0,
                filters=filters,
                select_fields=None,
                count=True,
            )
            docs = self._response_docs(data)
            if not docs:
                raise ValueError("Resource was not found or is not visible; check resource_id and access_filter.")
            resource = (
                self._shape_content_row(docs[0], response_format="concise", max_chars=max_chars)
                if response_format == "concise"
                else self._shape_detailed_document(docs[0], max_chars=max_chars)
            )
            processed, truncated = self._process_for_output(resource, max_chars=max_chars)
            return compact({"resource_type": resource_type, "resource": processed, "truncated": truncated})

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
        resource_type = self._require_choice(resource_type, {"catalog", "chunks", "documents"}, "resource_type")
        response_format = self._require_choice(response_format, {"concise", "detailed"}, "response_format")
        limit = self._clamp_limit(limit)
        offset = self._safe_offset(offset)
        max_chars = self._clamp_text_chars(max_chars)

        kind_value = {"catalog": "catalog", "chunks": "chunk", "documents": "document"}[resource_type]
        document_filter = self._document_ids_filter(document_id_field, document_ids)
        filters = self._combine_filters(
            active_filter,
            access_filter,
            self._field_eq(kind_field, kind_value) if self._clean_optional(kind_field) else None,
            document_filter,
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
        rows = [
            self._shape_search_row(doc, response_format=response_format, max_chars=max_chars)
            for doc in docs
        ]
        columns = self._columns_for(
            rows,
            ["id", "title", "document_id", "source", "url", "score", "snippet"]
            if response_format == "concise"
            else None,
        )
        table = tabular(rows, columns=columns)
        return compact(
            {
                "query": query,
                "resource_type": resource_type,
                **table,
                "total": total,
                "next_offset": offset + limit if has_more else None,
                "truncated": has_more,
                "message": None if rows else "No matching resources were found; adjust the query or filters.",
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
        resource_type = self._require_choice(resource_type, {"document", "chunk"}, "resource_type")
        action = self._require_choice(action, {"upload", "mergeOrUpload"}, "action")
        timeout = self._validate_timeout(timeout_seconds)

        if not isinstance(document, dict) or not document:
            raise ValueError("Document must be a non-empty object; include the index key field and content fields.")
        if self._contains_forbidden_secret_key(document):
            raise ValueError("Document contains credential-like fields; remove secrets before indexing.")

        async with httpx.AsyncClient(timeout=timeout) as client:
            index = await self._get_index(client, endpoint, api_key, index_name)
            key_field = self._clean_optional(id_field) or self._find_key_field(index)
            if key_field not in document or document.get(key_field) in (None, ""):
                raise ValueError("Document is missing the index key field; include the key field or pass id_field.")
            key_value = str(document[key_field])
            payload_document = {**document, "@search.action": action}
            result = await self._index_documents(client, endpoint, api_key, index_name, [payload_document])

        items = result.get("value", [])
        if not isinstance(items, list):
            items = []
        self._raise_if_indexing_failed(items)
        return compact(
            {
                "action": action,
                "resource_type": resource_type,
                "key": key_value,
                "succeeded": True,
                "result_count": len(items),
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
        resource_type = self._require_choice(resource_type, {"document", "chunk"}, "resource_type")
        resource_id = self._require_text(resource_id, "resource_id")
        timeout = self._validate_timeout(timeout_seconds)

        async with httpx.AsyncClient(timeout=timeout) as client:
            index = await self._get_index(client, endpoint, api_key, index_name)
            key_field = self._clean_optional(id_field) or self._find_key_field(index)
            payload_document = {"@search.action": "delete", key_field: resource_id}
            result = await self._index_documents(client, endpoint, api_key, index_name, [payload_document])

        items = result.get("value", [])
        if not isinstance(items, list):
            items = []
        self._raise_if_indexing_failed(items)
        return compact(
            {
                "action": "delete",
                "resource_type": resource_type,
                "key": resource_id,
                "succeeded": True,
                "result_count": len(items),
            }
        )

    def _normalize_endpoint(self, api_endpoint: str) -> str:
        endpoint = self._require_text(api_endpoint, "api_endpoint").strip()
        if "://" not in endpoint:
            endpoint = f"https://{endpoint}"
        endpoint = endpoint.rstrip("/")
        while endpoint.lower().endswith("/indexes"):
            endpoint = endpoint[: -len("/indexes")].rstrip("/")
        return endpoint

    def _validate_timeout(self, timeout_seconds: int) -> httpx.Timeout:
        try:
            timeout = int(timeout_seconds)
        except (TypeError, ValueError) as exc:
            raise ValueError("timeout_seconds must be an integer; supply a positive HTTP timeout.") from exc
        if timeout <= 0:
            raise ValueError("timeout_seconds must be positive; supply a positive HTTP timeout.")
        return httpx.Timeout(timeout)

    def _clamp_limit(self, limit: int) -> int:
        try:
            parsed = int(limit)
        except (TypeError, ValueError) as exc:
            raise ValueError("limit must be an integer; supply a value between 1 and 50.") from exc
        if parsed <= 0:
            raise ValueError("limit must be positive; supply a value between 1 and 50.")
        return min(parsed, HARD_LIMIT)

    def _safe_offset(self, offset: int) -> int:
        try:
            parsed = int(offset)
        except (TypeError, ValueError) as exc:
            raise ValueError("offset must be an integer; supply a zero-based page offset.") from exc
        if parsed < 0:
            raise ValueError("offset must be non-negative; supply a zero-based page offset.")
        return parsed

    def _clamp_text_chars(self, max_chars: int) -> int:
        try:
            parsed = int(max_chars)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_chars must be an integer; supply a positive character limit.") from exc
        if parsed <= 0:
            raise ValueError("max_chars must be positive; supply a positive character limit.")
        return min(parsed, MAX_TEXT_CHARS)

    def _require_text(self, value: str | None, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} is required; supply a non-empty value.")
        return value.strip()

    def _clean_optional(self, value: str | None) -> str | None:
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    def _require_choice(self, value: str, allowed: set[str], name: str) -> str:
        if value not in allowed:
            allowed_values = ", ".join(sorted(allowed))
            raise ValueError(f"{name} is invalid; choose one of {allowed_values}.")
        return value

    async def _send(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        *,
        api_key: str,
        params: Mapping[str, Any] | None = None,
        json_body: Mapping[str, Any] | None = None,
        allow_statuses: set[int] | None = None,
    ) -> httpx.Response:
        headers = {"api-key": api_key, "Content-Type": "application/json"}
        request_params = {"api-version": API_VERSION}
        if params:
            request_params.update(params)

        try:
            response = await client.request(
                method,
                url,
                headers=headers,
                params=request_params,
                json=json_body,
            )
        except httpx.TimeoutException as exc:
            raise TimeoutError("Azure AI Search request timed out; increase timeout_seconds or check network access.") from exc
        except httpx.TransportError as exc:
            raise ConnectionError("Azure AI Search endpoint was unreachable; check the endpoint URL and network access.") from exc

        if allow_statuses and response.status_code in allow_statuses:
            return response
        if response.status_code >= 400:
            self._raise_response_error(response)
        return response

    async def _request_json(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        *,
        api_key: str,
        json_body: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        response = await self._send(client, method, url, api_key=api_key, json_body=json_body)
        return self._json_or_empty(response)

    def _json_or_empty(self, response: httpx.Response) -> dict[str, Any]:
        if not response.content:
            return {}
        try:
            data = response.json()
        except json.JSONDecodeError as exc:
            raise ValueError("Azure AI Search returned invalid JSON; retry or check service health.") from exc
        if not isinstance(data, dict):
            raise ValueError("Azure AI Search returned an unexpected response; retry or check service health.")
        return data

    def _raise_response_error(self, response: httpx.Response) -> None:
        status_code = response.status_code
        if status_code in {401, 403}:
            raise PermissionError("Azure AI Search rejected the API key; supply a valid key with access to the search service.")
        if status_code == 404:
            raise FileNotFoundError("Azure AI Search resource was not found; check the endpoint, index_name, and id values.")
        if status_code == 400:
            raise ValueError("Azure AI Search rejected the request; check filters, field names, and document shape.")
        if status_code in {408, 429}:
            raise RuntimeError("Azure AI Search throttled or timed out the request; retry with a smaller page or later.")
        if 500 <= status_code:
            raise RuntimeError("Azure AI Search service failed the request; retry later or check service health.")
        raise RuntimeError("Azure AI Search request failed; check the datasource configuration and request parameters.")

    async def _get_index(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        api_key: str,
        index_name: str,
    ) -> dict[str, Any]:
        url = f"{endpoint}/indexes/{quote(index_name, safe='')}"
        return await self._request_json(client, "GET", url, api_key=api_key)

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
        filters: str | None,
        select_fields: list[str] | None,
        count: bool,
        semantic_configuration: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "search": search_text,
            "top": min(limit + 1, HARD_LIMIT + 1),
            "skip": offset,
            "count": count,
        }
        if self._clean_optional(filters):
            body["filter"] = filters
        select = self._select_clause(select_fields)
        if select:
            body["select"] = select
        if self._clean_optional(semantic_configuration):
            body["queryType"] = "semantic"
            body["semanticConfiguration"] = semantic_configuration.strip()

        url = f"{endpoint}/indexes/{quote(index_name, safe='')}/docs/search"
        return await self._request_json(client, "POST", url, api_key=api_key, json_body=body)

    async def _index_documents(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        api_key: str,
        index_name: str,
        documents: list[dict[str, Any]],
    ) -> dict[str, Any]:
        url = f"{endpoint}/indexes/{quote(index_name, safe='')}/docs/index"
        return await self._request_json(client, "POST", url, api_key=api_key, json_body={"value": documents})

    def _select_clause(self, select_fields: list[str] | None) -> str | None:
        if not select_fields:
            return None
        fields = [field.strip() for field in select_fields if isinstance(field, str) and field.strip()]
        return ",".join(fields) if fields else None

    def _combine_filters(self, *filters: str | None) -> str | None:
        cleaned = [filter_text.strip() for filter_text in filters if isinstance(filter_text, str) and filter_text.strip()]
        if not cleaned:
            return None
        return " and ".join(f"({filter_text})" for filter_text in cleaned)

    def _field_eq(self, field_name: str, value: Any) -> str:
        field = self._require_text(field_name, "field_name")
        return f"{field} eq {self._odata_literal(value)}"

    def _odata_literal(self, value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
        escaped = str(value).replace("'", "''")
        return f"'{escaped}'"

    def _document_ids_filter(self, document_id_field: str, document_ids: list[str] | None) -> str | None:
        field = self._clean_optional(document_id_field)
        if not field or not document_ids:
            return None
        clauses = [
            self._field_eq(field, document_id)
            for document_id in document_ids
            if isinstance(document_id, str) and document_id.strip()
        ]
        if not clauses:
            return None
        return " or ".join(f"({clause})" for clause in clauses)

    def _response_docs(self, data: Mapping[str, Any]) -> list[dict[str, Any]]:
        value = data.get("value", [])
        if not isinstance(value, list):
            return []
        return [dict(item) for item in value if isinstance(item, Mapping)]

    def _response_total(self, data: Mapping[str, Any]) -> int | None:
        total = data.get("@odata.count")
        if isinstance(total, int):
            return total
        try:
            return int(total) if total is not None else None
        except (TypeError, ValueError):
            return None

    def _page_local(
        self,
        rows: list[dict[str, Any]],
        limit: int,
        offset: int,
    ) -> tuple[list[dict[str, Any]], bool]:
        page = rows[offset : offset + limit + 1]
        return page[:limit], len(page) > limit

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
            name = str(field.get("name", "")).strip()
            if not name:
                continue
            path = f"{prefix}/{name}" if prefix else name
            raw = dict(field)
            child_fields = raw.pop("fields", None)
            flattened.append({"path": path, "name": name, "definition": dict(field), **raw})
            flattened.extend(self._flatten_fields(child_fields, prefix=path))
        return flattened

    def _find_key_field(self, index: Mapping[str, Any]) -> str:
        fields = index.get("fields", [])
        if isinstance(fields, list):
            for field in fields:
                if isinstance(field, Mapping) and field.get("key") is True and isinstance(field.get("name"), str):
                    return field["name"]
        raise ValueError("Index key field was not found; pass id_field for this operation.")

    def _shape_index_row(self, item: Mapping[str, Any], response_format: str) -> dict[str, Any]:
        if response_format == "concise":
            fields = item.get("fields")
            return compact(
                {
                    "name": item.get("name"),
                    "fields_count": len(fields) if isinstance(fields, list) else None,
                }
            )
        return compact(
            {
                "name": item.get("name"),
                "fields_count": len(item.get("fields", [])) if isinstance(item.get("fields"), list) else None,
                "scoring_profiles_count": len(item.get("scoringProfiles", []))
                if isinstance(item.get("scoringProfiles"), list)
                else None,
                "semantic_configurations_count": len(
                    item.get("semantic", {}).get("configurations", [])
                )
                if isinstance(item.get("semantic"), Mapping)
                and isinstance(item.get("semantic", {}).get("configurations"), list)
                else None,
                "suggesters_count": len(item.get("suggesters", [])) if isinstance(item.get("suggesters"), list) else None,
            }
        )

    def _shape_index_resource(self, index: Mapping[str, Any], response_format: str) -> dict[str, Any]:
        if response_format == "concise":
            return self._shape_index_row(index, response_format)
        return compact(dict(index))

    def _shape_field_row(self, field: Mapping[str, Any], response_format: str) -> dict[str, Any]:
        base = {
            "path": field.get("path"),
            "name": field.get("name"),
            "type": field.get("type"),
            "key": field.get("key"),
            "searchable": field.get("searchable"),
            "filterable": field.get("filterable"),
        }
        if response_format == "concise":
            return compact(base)
        detailed = {
            **base,
            "sortable": field.get("sortable"),
            "facetable": field.get("facetable"),
            "retrievable": field.get("retrievable"),
            "analyzer": field.get("analyzer"),
            "search_analyzer": field.get("searchAnalyzer"),
            "index_analyzer": field.get("indexAnalyzer"),
            "synonym_maps": field.get("synonymMaps"),
        }
        return compact(detailed)

    def _shape_field_resource(self, field: Mapping[str, Any], response_format: str) -> dict[str, Any]:
        if response_format == "concise":
            return self._shape_field_row(field, response_format)
        definition = field.get("definition")
        return compact(definition if isinstance(definition, Mapping) else dict(field))

    def _shape_content_row(
        self,
        doc: Mapping[str, Any],
        *,
        response_format: str,
        max_chars: int,
    ) -> dict[str, Any]:
        if response_format == "detailed":
            return self._shape_detailed_document(doc, max_chars=max_chars)

        row = {
            "id": self._first_present(doc, ["id", "key", "chunk_id", "document_key", "article_id"]),
            "title": self._first_present(doc, ["title", "name", "document_title", "filename", "file_name"]),
            "document_id": self._first_present(doc, ["document_id", "parent_id", "article_id"]),
            "resource_type": doc.get("resource_type"),
            "source": self._first_present(doc, ["source", "source_name", "path", "filepath", "file_path"]),
            "url": self._first_present(doc, ["url", "source_url", "uri"]),
            "snippet": self._extract_snippet(doc, max_chars=min(max_chars, CONCISE_TEXT_CHARS)),
        }
        compacted = compact(row)
        if compacted:
            return compacted

        fallback: dict[str, Any] = {}
        for key, value in doc.items():
            if key.startswith("@search.") or self._is_large_vector_field(key, value):
                continue
            if isinstance(value, (str, int, float, bool)) and len(fallback) < 5:
                processed, _ = self._process_for_output(value, max_chars=CONCISE_TEXT_CHARS)
                fallback[key] = processed
        return compact(fallback)

    def _shape_search_row(
        self,
        doc: Mapping[str, Any],
        *,
        response_format: str,
        max_chars: int,
    ) -> dict[str, Any]:
        if response_format == "detailed":
            detailed = self._shape_detailed_document(doc, max_chars=max_chars)
            if "@search.score" in doc:
                detailed["score"] = doc.get("@search.score")
            return compact(detailed)

        row = self._shape_content_row(doc, response_format="concise", max_chars=max_chars)
        score = doc.get("@search.score")
        if score is not None:
            row["score"] = score
        return compact(row)

    def _shape_detailed_document(self, doc: Mapping[str, Any], *, max_chars: int) -> dict[str, Any]:
        shaped: dict[str, Any] = {}
        for key, value in doc.items():
            if key == "@search.highlights":
                shaped["highlights"] = value
                continue
            if self._is_large_vector_field(key, value):
                continue
            processed, _ = self._process_for_output(value, max_chars=max_chars)
            shaped[key] = processed
        return compact(shaped)

    def _first_present(self, doc: Mapping[str, Any], keys: list[str]) -> Any:
        for key in keys:
            value = doc.get(key)
            if value not in (None, "", [], {}):
                return value
        return None

    def _extract_snippet(self, doc: Mapping[str, Any], *, max_chars: int) -> str | None:
        highlights = doc.get("@search.highlights")
        if isinstance(highlights, Mapping):
            fragments: list[str] = []
            for value in highlights.values():
                if isinstance(value, list):
                    fragments.extend(str(item) for item in value[:2] if item)
                elif isinstance(value, str):
                    fragments.append(value)
            if fragments:
                processed, _ = self._process_for_output(" ".join(fragments), max_chars=max_chars)
                return str(processed) if processed is not None else None

        for key in ["snippet", "passage", "chunk", "content", "text", "body", "description", "summary"]:
            value = doc.get(key)
            if isinstance(value, str) and value.strip():
                processed, _ = self._process_for_output(value, max_chars=max_chars)
                return str(processed) if processed is not None else None
        return None

    def _process_for_output(self, value: Any, *, max_chars: int) -> tuple[Any, bool]:
        if isinstance(value, str):
            text = html_to_text(value) if self._looks_like_html(value) else value
            truncated = len(text) > max_chars
            return truncate_text(text, max_chars=max_chars), truncated
        if isinstance(value, list):
            output: list[Any] = []
            truncated = False
            for item in value:
                processed, item_truncated = self._process_for_output(item, max_chars=max_chars)
                output.append(processed)
                truncated = truncated or item_truncated
            return output, truncated
        if isinstance(value, Mapping):
            output_dict: dict[str, Any] = {}
            truncated = False
            for key, item in value.items():
                if self._is_large_vector_field(str(key), item):
                    continue
                processed, item_truncated = self._process_for_output(item, max_chars=max_chars)
                output_dict[str(key)] = processed
                truncated = truncated or item_truncated
            return compact(output_dict), truncated
        return value, False

    def _looks_like_html(self, value: str) -> bool:
        return "<" in value and ">" in value

    def _is_large_vector_field(self, key: str, value: Any) -> bool:
        key_lower = key.lower()
        if "vector" in key_lower or "embedding" in key_lower:
            return isinstance(value, list)
        if isinstance(value, list) and len(value) > 16 and all(isinstance(item, (int, float)) for item in value[:16]):
            return True
        return False

    def _columns_for(self, rows: list[dict[str, Any]], preferred: list[str] | None) -> list[str] | None:
        if preferred:
            seen = set(preferred)
            extras: list[str] = []
            for row in rows:
                for key in row.keys():
                    if key not in seen:
                        seen.add(key)
                        extras.append(key)
            return preferred + extras

        columns: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    columns.append(key)
        return columns or None

    def _contains_forbidden_secret_key(self, value: Any) -> bool:
        forbidden = {
            "apikey",
            "subscriptionkey",
            "ocpapimsubscriptionkey",
            "password",
            "secret",
            "clientsecret",
            "connectionstring",
        }
        if isinstance(value, Mapping):
            for key, item in value.items():
                normalized = "".join(char for char in str(key).lower() if char.isalnum())
                if normalized in forbidden:
                    return True
                if self._contains_forbidden_secret_key(item):
                    return True
        elif isinstance(value, list):
            return any(self._contains_forbidden_secret_key(item) for item in value)
        return False

    def _raise_if_indexing_failed(self, items: list[Any]) -> None:
        for item in items:
            if not isinstance(item, Mapping):
                continue
            succeeded = item.get("succeeded", item.get("status", True))
            if succeeded is False:
                message = item.get("errorMessage") or item.get("message") or "Azure rejected the document."
                message_text = truncate_text(str(message), max_chars=300)
                raise ValueError(f"Azure AI Search indexing failed; fix the document and retry: {message_text}")


service = AzureSearchService()

__all__ = ["AzureSearchService", "service"]