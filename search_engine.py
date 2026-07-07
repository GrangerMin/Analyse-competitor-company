"""
SearchEngine — dual-engine search with auto-fallback.
  Primary : Google via curl_cffi (full intitle:/inurl:/intext: dork support).
  Fallback: DuckDuckGo via ddgs (strips Google-specific operators when adapting queries).
"""

import logging
import random
import re
import time
from urllib.parse import urlparse, unquote, urlencode

from curl_cffi import requests
from bs4 import BeautifulSoup

from config import (
    SEARCH_REGION,
    MAX_SEARCH_RESULTS,
    CURL_CFFI_IMPERSONATE,
    BACKOFF_BASE,
    BACKOFF_MAX,
    BACKOFF_MULTIPLIER,
    GOOGLE_RESULTS_PER_PAGE,
    GOOGLE_MAX_PAGES,
    GOOGLE_DELAY_BETWEEN_PAGES,
    GOOGLE_DELAY_BETWEEN_DORKS,
    _REGION_MAP,
    _CAPTCHA_INDICATORS,
    USER_AGENTS,
    is_blacklisted,
    extract_domain,
)

logger = logging.getLogger(__name__)

_GOOGLE_SEARCH_URL = "https://www.google.com/search"

# ---- DDG fallback availability ----
_DDG_AVAILABLE = False
try:
    from duckduckgo_search import DDGS
    _DDG_AVAILABLE = True
except ImportError:
    try:
        from ddgs import DDGS
        _DDG_AVAILABLE = True
    except ImportError:
        logger.info("DuckDuckGo library (ddgs) not installed; DDG fallback disabled.")


# =============================================================================
#  Google Engine
# =============================================================================

def _region_params(region: str) -> tuple[str, str]:
    return _REGION_MAP.get(region, ("us", "en"))


def _sleep_with_backoff(attempt: int, label: str = ""):
    delay = min(BACKOFF_BASE * (BACKOFF_MULTIPLIER ** attempt), BACKOFF_MAX)
    logger.warning("Rate limited%s. Backing off for %.1fs (attempt %d)...", label, delay, attempt + 1)
    time.sleep(delay)


def _detect_captcha(html: str) -> bool:
    lower = html[:2000].lower()
    for indicator in _CAPTCHA_INDICATORS:
        if indicator in lower:
            return True
    return False


def _parse_google_results(html: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    raw_urls: list[str] = []

    # Strategy 1: Links with /url?q=REAL_URL
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.startswith("/url?") or href.startswith("/search?"):
            parsed = urlparse("https://google.com" + href)
            q = urlparse.parse_qs(parsed.query).get("q")
            if q and q[0]:
                raw_urls.append(q[0])

    # Strategy 2: Direct external links
    if not raw_urls:
        for a in soup.find_all("a", href=True, jsname=True):
            href = a["href"]
            if href.startswith("http") and "google" not in href:
                raw_urls.append(href)
        if not raw_urls:
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if href.startswith("http") and "google." not in urlparse(href).netloc:
                    raw_urls.append(href)

    seen = set()
    clean_urls = []
    _noise = {
        "youtube.com", "accounts.google.", "support.google.", "policies.google.",
        "play.google.", "maps.google.", "news.google.", "mail.google.",
        "calendar.google.", "drive.google.", "docs.google.",
    }
    for url in raw_urls:
        url = unquote(url).strip().rstrip("/")
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            continue
        if not parsed.netloc:
            continue
        clean = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
        if clean in seen:
            continue
        if any(noise in parsed.netloc.lower() for noise in _noise):
            continue
        seen.add(clean)
        clean_urls.append(clean)

    return clean_urls


def _google_search_page(dork: str, gl: str, hl: str, start: int, num: int) -> list[str]:
    """Fetch one Google SERP page. Raises RuntimeError on CAPTCHA."""
    params = {
        "q": dork, "num": num, "start": start,
        "hl": hl, "gl": gl, "filter": "0", "pws": "0",
    }
    full_url = _GOOGLE_SEARCH_URL + "?" + urlencode(params, safe="\"':()")
    headers = {
        "User-Agent": random.choice(USER_AGENTS),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": f"{hl},en;q=0.9",
        "DNT": "1", "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document", "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
    }
    try:
        resp = requests.get(full_url, headers=headers, timeout=20,
                            impersonate=CURL_CFFI_IMPERSONATE, allow_redirects=True)
    except Exception as e:
        logger.debug("Google request error: %s", e)
        return []

    # Check for CAPTCHA / bot-detection page (even on 4xx/5xx responses)
    if resp.status_code >= 400:
        if _detect_captcha(resp.text):
            raise RuntimeError(f"Google CAPTCHA (HTTP {resp.status_code})")
        logger.debug("Google HTTP %d (non-CAPTCHA)", resp.status_code)
        return []

    if _detect_captcha(resp.text):
        raise RuntimeError("Google CAPTCHA detected in response body")

    urls = _parse_google_results(resp.text)
    logger.debug("  Google page start=%d → %d URLs", start, len(urls))
    return urls


def _search_google(dorks: list[str], region: str, max_results: int,
                   seen_domains: set[str]) -> tuple[list[str], set[str], bool]:
    """Run all dorks through Google. Returns (all_urls, seen_domains, was_blocked)."""
    gl, hl = _region_params(region)
    num_per_page = GOOGLE_RESULTS_PER_PAGE
    all_urls: list[str] = []
    blocked = False

    logger.info("Primary engine: Google (gl=%s hl=%s impersonate=%s)", gl, hl, CURL_CFFI_IMPERSONATE)

    for idx, dork in enumerate(dorks, 1):
        logger.info("[Google %d/%d] %s", idx, len(dorks), dork[:120])
        urls_from_dork: list[str] = []

        for page in range(GOOGLE_MAX_PAGES):
            start = page * num_per_page
            if start >= max_results:
                break

            for attempt in range(3):
                try:
                    page_urls = _google_search_page(dork, gl, hl, start, num_per_page)
                    break
                except RuntimeError:
                    logger.warning("Google CAPTCHA on dork %d — switching to DDG fallback.", idx)
                    blocked = True
                    return all_urls, seen_domains, blocked
                except Exception:
                    time.sleep(2 * (attempt + 1))
            else:
                page_urls = []

            if not page_urls:
                if page == 0:
                    logger.info("  -> 0 Google results for this dork.")
                break

            urls_from_dork.extend(page_urls)
            if len(urls_from_dork) >= max_results:
                break

            time.sleep(random.uniform(*GOOGLE_DELAY_BETWEEN_PAGES))

        filtered = _filter_and_dedup(urls_from_dork, seen_domains)
        logger.info("  -> %d valid URLs (from %d raw)", len(filtered), len(urls_from_dork))
        all_urls.extend(filtered)

        if idx < len(dorks):
            time.sleep(random.uniform(*GOOGLE_DELAY_BETWEEN_DORKS))

    return all_urls, seen_domains, blocked


# =============================================================================
#  DuckDuckGo Fallback Engine
# =============================================================================

def _adapt_dork_for_ddg(dork: str) -> str:
    """
    Strip Google-specific operators and simplify for Bing/DDG:
      - Remove intitle:, inurl:, intext:, site:, AND operators.
      - Keep quoted phrases and -exclusions.
      - Truncate to avoid Bing's query-complexity limit (max ~6-8 terms).
    """
    adapted = re.sub(r'\bintitle:\s*', '', dork, flags=re.IGNORECASE)
    adapted = re.sub(r'\binurl:\s*', '', adapted, flags=re.IGNORECASE)
    adapted = re.sub(r'\bintext:\s*', '', adapted, flags=re.IGNORECASE)
    adapted = re.sub(r'\bsite:\S+\s*', '', adapted, flags=re.IGNORECASE)
    adapted = re.sub(r'\bAND\b', '', adapted, flags=re.IGNORECASE)
    adapted = re.sub(r'\bOR\b', '', adapted, flags=re.IGNORECASE)
    # Collapse extra whitespace
    adapted = re.sub(r'\s+', ' ', adapted).strip()
    # Truncate to ~120 chars to keep Bing happy
    if len(adapted) > 120:
        # Try to cut at a word boundary near 120
        cut = adapted.rfind(' ', 0, 120)
        adapted = adapted[:cut] if cut > 80 else adapted[:120]
    return adapted.strip()


def _search_ddg(dorks: list[str], region: str, max_results: int,
                seen_domains: set[str]) -> tuple[list[str], set[str]]:
    """Run dorks through DuckDuckGo (fallback)."""
    if not _DDG_AVAILABLE:
        logger.error("DDG library not available. Install duckduckgo-search or ddgs.")
        return [], seen_domains

    # duckduckgo-search v8.x has a pagination bug: max_results > 10 returns 0.
    # Cap at 10 per dork; 7 dorks × 10 = up to 70 unique domains after dedup.
    ddg_max = min(max_results, 10)
    all_urls: list[str] = []
    logger.info("Fallback engine: DuckDuckGo (region=%s, %d results/dork)", region, ddg_max)

    for idx, dork in enumerate(dorks, 1):
        adapted = _adapt_dork_for_ddg(dork)
        logger.info("[DDG %d/%d] %s", idx, len(dorks), adapted[:120])
        urls_from_dork: list[str] = []

        for attempt in range(3):
            try:
                with DDGS() as ddgs:
                    results = list(ddgs.text(keywords=adapted, region=region,
                                              max_results=ddg_max))
                for r in results:
                    href = r.get("href", "").strip()
                    if not href:
                        continue
                    parsed = urlparse(href)
                    if parsed.scheme not in ("http", "https"):
                        continue
                    clean = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
                    urls_from_dork.append(clean.rstrip("/"))
                break
            except Exception as e:
                logger.debug("DDG error (attempt %d): %s", attempt + 1, e)
                _sleep_with_backoff(attempt, " (DDG)")
        else:
            logger.warning("DDG: exhausted retries for dork %d", idx)

        filtered = _filter_and_dedup(urls_from_dork, seen_domains)
        logger.info("  -> %d valid URLs (from %d raw)", len(filtered), len(urls_from_dork))
        all_urls.extend(filtered)

        if idx < len(dorks):
            # Bing rate-limits aggressively; use long delays in production
            time.sleep(random.uniform(15.0, 25.0))

    return all_urls, seen_domains


# =============================================================================
#  Shared filtering
# =============================================================================

def _filter_and_dedup(urls: list[str], seen_domains: set[str]) -> list[str]:
    filtered = []
    for url in urls:
        if is_blacklisted(url):
            logger.debug("  [blacklisted] %s", url)
            continue
        domain = extract_domain(url)
        if domain in seen_domains:
            logger.debug("  [duplicate] %s", url)
            continue
        seen_domains.add(domain)
        filtered.append(url)
    return filtered


# =============================================================================
#  Main entry point
# =============================================================================

def search_dorks(
    dorks: list[str],
    region: str = None,
    max_results: int = None,
) -> list[str]:
    """
    Execute dork queries. Tries Google first; falls back to DDG on CAPTCHA.

    Args:
        dorks:     List of Google Dork strings.
        region:    Region code (e.g. 'us-en').
        max_results: Target max results per dork.

    Returns:
        Deduplicated list of valid company website URLs.
    """
    region = region or SEARCH_REGION
    max_results = max_results or MAX_SEARCH_RESULTS
    seen_domains: set[str] = set()

    # --- Google (primary) ---
    all_urls, seen_domains, blocked = _search_google(dorks, region, max_results, seen_domains)

    if blocked:
        logger.warning("Google blocked this IP. Falling back to DuckDuckGo for remaining dorks.")
        # Re-run all dorks through DDG (DDG will dedup internally via seen_domains)
        ddg_urls, seen_domains = _search_ddg(dorks, region, max_results, seen_domains)
        all_urls.extend(ddg_urls)

    logger.info("Total unique company URLs across %d dorks: %d", len(dorks), len(all_urls))
    return all_urls
