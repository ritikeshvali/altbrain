"""Read a link-shared Google Doc as plain text."""
import re

import httpx


class GoogleDocFetcher:
    @staticmethod
    def extract_doc_id(url: str) -> str | None:
        m = re.match(r"https://docs\.google\.com/document/(?:u/\d+/)?d/([a-zA-Z0-9_-]{20,})", url.strip())
        return m.group(1) if m else None

    async def fetch_content(self, url: str) -> str:
        doc_id = self.extract_doc_id(url)
        if not doc_id:
            raise ValueError("not a Google Docs link")
        async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
            res = await client.get(f"https://docs.google.com/document/d/{doc_id}/export?format=txt")
        # A private doc redirects to a sign-in page, which is a 200 with HTML in it.
        if res.status_code != 200 or not res.headers.get("content-type", "").startswith("text/plain"):
            raise ValueError(f"doc is not readable (status {res.status_code})")
        return res.text.lstrip("\ufeff")
