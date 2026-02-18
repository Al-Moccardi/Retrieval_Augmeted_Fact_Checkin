from __future__ import annotations

"""Lightweight company web enrichment for ingest.

Goals:
- Given a case folder with case_metadata.json, find a handful of relevant public pages
  about the company (official website, reputable directories, news, etc.).
- Fetch pages politely and extract readable text.
- Persist extracted text under data/raw/<CASE>/web/ so it is automatically ingested.

Notes:
- This is intentionally conservative: limited number of pages, timeouts, optional
  robots.txt respect, and optional allow/block domain lists.
- You should ensure your use complies with each site's Terms of Service.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
import hashlib
import json
import re
import time
from urllib.parse import urlparse
from urllib import robotparser

import requests


@dataclass
class WebEnrichConfig:
    enable: bool = False
    max_pages: int = 6
    timeout_sec: int = 15
    respect_robots: bool = True
    user_agent: str = "NetwiceBot/0.1"
    allow_domains: Optional[List[str]] = None
    block_domains: Optional[List[str]] = None

    # SerpAPI configuration
    serpapi_api_key: str = ""
    serpapi_engine: str = "google"
    serpapi_gl: str = "it"
    serpapi_hl: str = "it"


def _read_case_metadata(raw_dir: Path) -> Dict[str, Any]:
    meta_path = raw_dir / "case_metadata.json"
    if not meta_path.exists():
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _normalize_domains(s: str) -> List[str]:
    if not s:
        return []
    return [d.strip().lower() for d in s.split(",") if d.strip()]


def _domain_allowed(domain: str, allow: List[str], block: List[str]) -> bool:
    d = domain.lower()
    if block and any(d == b or d.endswith("." + b) for b in block):
        return False
    if allow:
        return any(d == a or d.endswith("." + a) for a in allow)
    return True


def _can_fetch(url: str, ua: str, timeout: int = 10) -> bool:
    """Best-effort robots.txt check."""
    try:
        p = urlparse(url)
        robots_url = f"{p.scheme}://{p.netloc}/robots.txt"
        rp = robotparser.RobotFileParser()
        rp.set_url(robots_url)
        rp.read()
        return rp.can_fetch(ua, url)
    except Exception:
        # If robots cannot be fetched/parsed, default to allow (configurable at call-site).
        return True


def _extract_text_from_html(html: str) -> str:
    """Extract readable text from HTML.

    Uses BeautifulSoup if available; otherwise falls back to a regex-based strip.
    """
    try:
        from bs4 import BeautifulSoup  # type: ignore

        # Prefer lxml parser when available (faster + more tolerant).
        try:
            import lxml  # noqa: F401
            parser = "lxml"
        except Exception:
            parser = "html.parser"

        soup = BeautifulSoup(html, parser)
        # remove non-content tags
        for tag in soup(["script", "style", "noscript", "svg", "canvas", "footer", "nav"]):
            tag.decompose()
        # prefer main/article if present
        main = soup.find("main") or soup.find("article") or soup.body or soup
        text = main.get_text("\n", strip=True)
    except Exception:
        text = re.sub(r"<[^>]+>", "\n", html)

    # de-noise
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _fetch_url(url: str, ua: str, timeout_sec: int) -> str:
    headers = {
        "User-Agent": ua,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    r = requests.get(url, headers=headers, timeout=timeout_sec, allow_redirects=True)
    r.raise_for_status()
    # Basic size guard (2MB)
    if len(r.content) > 2_000_000:
        return r.text[:200_000]
    return r.text


def _search_urls_serpapi(query: str, max_results: int, cfg: WebEnrichConfig) -> List[str]:
    """Ricerca web tramite SerpAPI e ritorna una lista di URL.

    Motivo: maggiore stabilità rispetto allo scraping dei motori di ricerca.
    """
    if not cfg.serpapi_api_key:
        raise RuntimeError("SERPAPI_API_KEY non configurata (necessaria per WEB_ENRICH_ENABLE=true).")

    params = {
        "engine": cfg.serpapi_engine or "google",
        "q": query,
        "api_key": cfg.serpapi_api_key,
        "gl": cfg.serpapi_gl or "it",
        "hl": cfg.serpapi_hl or "it",
        "num": min(max_results, 10),
    }
    r = requests.get("https://serpapi.com/search.json", params=params, timeout=30)
    r.raise_for_status()
    data = r.json() or {}
    urls: List[str] = []
    for item in (data.get("organic_results") or []):
        link = (item or {}).get("link")
        if link and link not in urls:
            urls.append(link)
        if len(urls) >= max_results:
            break
    return urls


def enrich_case_from_web(case_id: str, raw_dir: Path, cfg: WebEnrichConfig) -> Dict[str, Any]:
    """Fetch a small set of public pages and store extracted text under raw_dir/web."""

    if not cfg.enable:
        return {"enabled": False, "fetched": 0, "saved": 0}

    meta = _read_case_metadata(raw_dir)
    company = (meta.get("company") or "").strip()
    country = (meta.get("hq_country") or "").strip()
    reg = (meta.get("registration_number") or "").strip()

    if not company:
        return {
            "enabled": True,
            "fetched": 0,
            "saved": 0,
            "warning": "case_metadata.json non contiene il campo 'company'",
        }

    allow = cfg.allow_domains or []
    block = cfg.block_domains or []

    # Query in italiano (più utile per dati di registro/istituzionali e news locali)
    q_bits = [f'"{company}"']
    if reg:
        q_bits.append(reg)
    if country:
        q_bits.append(country)
    # Hint semantici per arricchire l'OSINT aziendale
    q_bits.append("sede legale")
    q_bits.append("registro imprese")
    query = " ".join(q_bits)

    urls = _search_urls_serpapi(query, max_results=max(cfg.max_pages * 2, 10), cfg=cfg)

    web_dir = raw_dir / "web"
    web_dir.mkdir(parents=True, exist_ok=True)

    fetched = 0
    saved = 0
    kept_urls: List[str] = []
    errors: List[Dict[str, str]] = []

    for url in urls:
        if saved >= cfg.max_pages:
            break
        try:
            p = urlparse(url)
            if p.scheme not in ("http", "https"):
                continue
            if not _domain_allowed(p.netloc, allow, block):
                continue
            if cfg.respect_robots and not _can_fetch(url, cfg.user_agent):
                continue

            html = _fetch_url(url, ua=cfg.user_agent, timeout_sec=cfg.timeout_sec)
            fetched += 1
            text = _extract_text_from_html(html)
            # Keep only non-trivial pages
            if len(text) < 800:
                continue

            h = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
            fname = f"web_{h}.txt"
            out_path = web_dir / fname
            header = f"URL: {url}\nRetrievedAt: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n\n"
            out_path.write_text(header + text, encoding="utf-8")
            saved += 1
            kept_urls.append(url)
        except Exception as e:
            errors.append({"url": url, "error": str(e)[:250]})
            continue

    # Persist an index for transparency/debug
    index = {
        "case_id": case_id,
        "query": query,
        "saved": saved,
        "fetched": fetched,
        "urls": kept_urls,
        "errors": errors[:10],
    }
    (web_dir / "web_index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")

    return {"enabled": True, "query": query, "fetched": fetched, "saved": saved, "web_dir": str(web_dir)}
