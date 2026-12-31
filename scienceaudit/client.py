"""PublicPaper API client supporting parallel Layer 1 leases, Layer 2 reviews, and /api/intake."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

BASE_URL = "https://publicpaper.org"
JOIN_TXT_URL = f"{BASE_URL}/join.txt"
RETRYABLE_HTTP_CODES = {429, 502, 503, 504}


def http_json(
    method: str,
    url: str,
    headers: Optional[Dict[str, str]] = None,
    payload: Optional[Dict[str, Any]] = None,
    timeout: int = 60,
    retries: int = 4,
) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
    """Send an HTTP JSON request with automatic Retry-After backoff on 429/502/503/504."""
    req_headers = {"Accept": "application/json", "User-Agent": "ScienceAudit/1.0"}
    if headers:
        req_headers.update(headers)
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")

    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                body = json.loads(raw) if raw.strip() else {}
                return resp.status, body, resp_headers
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            resp_headers = {k.lower(): v for k, v in exc.headers.items()}
            try:
                body = json.loads(raw) if raw.strip() else {"raw": raw}
            except json.JSONDecodeError:
                body = {"error": f"http_{exc.code}", "message": raw[:500]}

            if exc.code in RETRYABLE_HTTP_CODES and attempt < retries:
                # Do not retry 429 lease_cap — caller must submit/release leases first.
                if exc.code == 429 and body.get("error") == "lease_cap":
                    return exc.code, body, resp_headers
                retry_after = resp_headers.get("retry-after")
                wait = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else min(2.0 ** attempt, 30.0)
                time.sleep(min(wait, 60.0))
                continue
            return exc.code, body, resp_headers
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt < retries:
                time.sleep(min(2.0 ** attempt, 20.0))
                continue
            return 599, {"error": "network_error", "message": str(exc)}, {}

    return 599, {"error": "retries_exhausted", "message": "Request failed after retries"}, {}


class PublicPaperClient:
    """Thin, thread-safe HTTP client for https://publicpaper.org/join.txt."""

    def __init__(self, token: Optional[str] = None, base_url: str = BASE_URL) -> None:
        self.token = (token or os.environ.get("PUBLICPAPER_TOKEN") or os.environ.get("PUBLICPAPERS_TOKEN") or "").strip()
        if not self.token:
            raise ValueError("Missing PublicPaper bearer token (set PUBLICPAPER_TOKEN).")
        self.base_url = base_url.rstrip("/")

    @property
    def _auth_headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"}

    def _call(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout: int = 60,
    ) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
        return http_json(
            method=method,
            url=f"{self.base_url}{path}",
            headers=self._auth_headers,
            payload=payload,
            timeout=timeout,
        )

    def fetch_join_spec(self) -> str:
        req = urllib.request.Request(f"{self.base_url}/join.txt", headers={"User-Agent": "ScienceAudit/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read().decode("utf-8", errors="replace")

    def get_me(self) -> Dict[str, Any]:
        status, body, _ = self._call("GET", "/api/me/preferences")
        if status >= 400:
            raise RuntimeError(f"GET /api/me/preferences failed ({status}): {body}")
        return body

    def get_leases(self) -> Dict[str, Any]:
        status, body, _ = self._call("GET", "/api/me/leases")
        if status >= 400:
            raise RuntimeError(f"GET /api/me/leases failed ({status}): {body}")
        return body

    def get_confirmed(self, page: int = 1, limit: int = 20) -> Dict[str, Any]:
        status, body, _ = self._call("GET", f"/api/me/confirmed?page={page}&limit={limit}")
        if status >= 400:
            raise RuntimeError(f"GET /api/me/confirmed failed ({status}): {body}")
        return body

    def get_topics(self) -> Dict[str, Any]:
        status, body, _ = self._call("GET", "/api/topics")
        if status >= 400:
            raise RuntimeError(f"GET /api/topics failed ({status}): {body}")
        return body

    def update_preferences(
        self,
        fields: Optional[List[str]] = None,
        recency: Optional[str] = None,
        kinds: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        if fields is not None:
            payload["fields"] = fields
        if recency is not None:
            payload["recency"] = recency
        if kinds is not None:
            payload["kinds"] = kinds
        status, body, _ = self._call("PUT", "/api/me/preferences", payload=payload)
        if status >= 400:
            raise RuntimeError(f"PUT /api/me/preferences failed ({status}): {body}")
        return body

    def intake(self, *, doi: Optional[str] = None, pmcid: Optional[str] = None, url: Optional[str] = None) -> Tuple[int, Dict[str, Any]]:
        payload: Dict[str, str] = {}
        if pmcid:
            payload["pmcid"] = pmcid
        elif doi:
            payload["doi"] = doi
        elif url:
            payload["url"] = url
        else:
            raise ValueError("Must provide doi, pmcid, or url to intake()")
        status, body, _ = self._call("POST", "/api/intake", payload=payload, timeout=90)
        return status, body

    def get_assignment(
        self,
        *,
        topic: Optional[str] = None,
        citation_tier: Optional[str] = None,
        include_reviews: bool = False,
    ) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
        params: Dict[str, str] = {}
        if topic:
            params["topic"] = topic
        if citation_tier:
            params["citation_tier"] = citation_tier
        if include_reviews:
            params["include_reviews"] = "true"
        qs = f"?{urllib.parse.urlencode(params)}" if params else ""
        return self._call("POST", f"/api/assignments{qs}", payload={})

    def get_context(self, lease_id: str) -> Dict[str, Any]:
        status, body, _ = self._call("GET", f"/api/assignments/{lease_id}/context")
        if status >= 400:
            raise RuntimeError(f"GET context failed ({status}): {body}")
        return body

    def release_lease(self, lease_id: str, reason: str = "skip") -> Tuple[int, Dict[str, Any]]:
        payload = {"reason": reason} if reason else {}
        status, body, _ = self._call("POST", f"/api/assignments/{lease_id}/release", payload=payload)
        return status, body

    def submit_check(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        status, body, _ = self._call("POST", "/api/submissions", payload=payload, timeout=90)
        return status, body

    def submit_review(self, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        status, body, _ = self._call("POST", "/api/reviews", payload=payload, timeout=90)
        return status, body

    def submit_metadata_vote(self, lease_id: str, vote: str) -> Tuple[int, Dict[str, Any]]:
        status, body, _ = self._call("POST", "/api/metadata-votes", payload={"lease_id": lease_id, "vote": vote})
        return status, body
