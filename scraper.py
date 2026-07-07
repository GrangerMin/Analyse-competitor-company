"""
WebScraper — fetches company websites with smart internal-link discovery for /about and /contact pages.
Uses curl_cffi (TLS fingerprint impersonation) + BeautifulSoup4 as primary engine;
Playwright as optional JS-rendering fallback.
"""

import logging
import re
import time
import random
from urllib.parse import urljoin, urlparse

from curl_cffi import requests
from curl_cffi.requests.errors import RequestsError
from bs4 import BeautifulSoup

from config import (
    build_headers,
    REQUEST_TIMEOUT,
    MAX_RETRIES,
    BASE_RETRY_DELAY,
    MIN_TEXT_LENGTH,
    _INTERNAL_PAGE_PATTERN,
    FALLBACK_PAGE_PATHS,
    LLM_MAX_WORDS,
    CURL_CFFI_IMPERSONATE,
)

logger = logging.getLogger(__name__)

PLAYWRIGHT_AVAILABLE = False
try:
    from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeout
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    logger.info("playwright not installed; JS-rendering fallback disabled.")


# ---- Low-level fetch helpers ----

def _http_get(url: str, timeout: int = None):
    """
    Fetch a URL with curl_cffi TLS impersonation, retries, and exponential backoff.
    Returns the Response object on success, or None after exhausting retries.
    """
    timeout = timeout or REQUEST_TIMEOUT
    last_exc = None

    for attempt in range(MAX_RETRIES):
        headers = build_headers(referer=url)
        try:
            resp = requests.get(
                url,
                headers=headers,
                timeout=timeout,
                allow_redirects=True,
                impersonate=CURL_CFFI_IMPERSONATE,
            )
            resp.raise_for_status()
            return resp
        except RequestsError as e:
            # curl_cffi wraps HTTP errors in RequestsError; try to extract status
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status is None and hasattr(e, "args") and e.args:
                try:
                    status = int(str(e.args[0])[:3])
                except (ValueError, IndexError):
                    pass
            if status == 429:
                delay = min(BASE_RETRY_DELAY * (3 ** attempt), 30)
                logger.debug("HTTP 429 on %s, sleeping %.1fs", url, delay)
                time.sleep(delay)
            elif status in (403, 404, 410, 451):
                logger.debug("HTTP %d on %s — skipping.", status, url)
                return None
            else:
                last_exc = e
                time.sleep(BASE_RETRY_DELAY * (attempt + 1))
        except Exception as e:
            last_exc = e
            time.sleep(BASE_RETRY_DELAY * (attempt + 1))
    else:
        logger.debug("Exhausted retries for %s: %s", url, last_exc)
        return None


def _fetch_with_playwright(url: str, timeout: int = None) -> str | None:
    """
    Fallback: fetch with headless Chromium (Playwright) for JS-heavy pages.
    Returns page source HTML or None.
    """
    if not PLAYWRIGHT_AVAILABLE:
        return None
    timeout_ms = (timeout or REQUEST_TIMEOUT) * 1000
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                user_agent=random.choice([
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
                ]),
                extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
            )
            page = context.new_page()
            page.goto(url, timeout=timeout_ms, wait_until="domcontentloaded")
            html = page.content()
            browser.close()
            return html
    except PlaywrightTimeout:
        logger.debug("Playwright timeout for %s", url)
        return None
    except Exception as e:
        logger.debug("Playwright fallback failed for %s: %s", url, e)
        return None


# ---- HTML → clean text ----

def _extract_clean_text(html: str) -> str:
    """Strip HTML tags, scripts, styles; return visible text."""
    soup = BeautifulSoup(html, "lxml")
    # Remove noisy elements
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "iframe", "form"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---- Internal link discovery ----

def _discover_internal_links(html: str, base_url: str) -> list[str]:
    """
    Extract <a> hrefs from the page that match about/contact/team patterns.
    Returns absolute URLs, limited to same domain, sorted by pattern-match priority.
    """
    soup = BeautifulSoup(html, "lxml")
    base_domain = urlparse(base_url).netloc.lower()
    candidates: list[tuple[int, str]] = []  # (priority, url)

    for tag in soup.find_all("a", href=True):
        href = tag["href"].strip()
        full = urljoin(base_url, href)
        parsed = urlparse(full)

        # Must be same domain
        if parsed.netloc.lower() != base_domain:
            continue
        # Skip anchors, javascript, non-http
        if parsed.scheme not in ("http", "https"):
            continue

        path = parsed.path.lower()
        link_text = tag.get_text(strip=True).lower()
        combined = f"{path} {link_text}"

        if _INTERNAL_PAGE_PATTERN.search(combined):
            # Higher priority for contact pages (emails/phones there)
            priority = 0
            if re.search(r"contact", combined, re.IGNORECASE):
                priority = 10
            elif re.search(r"about|team|company", combined, re.IGNORECASE):
                priority = 5
            candidates.append((priority, full))

    # Deduplicate, sort by priority desc
    seen = set()
    result = []
    for _, url in sorted(candidates, key=lambda x: -x[0]):
        if url not in seen:
            seen.add(url)
            result.append(url)

    if not result:
        # Fallback: try common relative paths
        for path in FALLBACK_PAGE_PATHS:
            result.append(urljoin(base_url, path))

    return list(dict.fromkeys(result))  # preserve order, dedup


# ---- Main scraper entry point ----

def scrape_company_site(homepage_url: str) -> dict:
    """
    Fully scrape a company website:
      1. Fetch homepage HTML.
      2. Discover internal /about and /contact links.
      3. Fetch discovered sub-pages up to a limit.
      4. Extract and concatenate clean text from all pages.

    Returns:
        {
            "url": str,
            "text": str,                # concatenated text of all scraped pages
            "pages_scraped": int,
            "errors": list[str]
        }
    """
    result = {
        "url": homepage_url,
        "text": "",
        "pages_scraped": 0,
        "errors": [],
    }
    scraped_urls: set[str] = set()
    all_texts: list[str] = []

    logger.info("Scraping: %s", homepage_url)

    # Step 1: Fetch homepage
    resp = _http_get(homepage_url)
    homepage_html = None

    if resp is None or resp.status_code != 200:
        # Try Playwright fallback
        logger.debug("Requests failed for %s, trying Playwright...", homepage_url)
        homepage_html = _fetch_with_playwright(homepage_url)
        if homepage_html is None:
            result["errors"].append(f"Failed to fetch {homepage_url}")
            return result
    else:
        homepage_html = resp.text

    scraped_urls.add(homepage_url)

    # Step 2: Extract homepage text
    hp_text = _extract_clean_text(homepage_html)
    all_texts.append(hp_text)

    # Step 3: Discover internal links
    sub_links = _discover_internal_links(homepage_html, homepage_url)
    logger.debug("Discovered %d internal sub-pages for %s", len(sub_links), homepage_url)

    # Step 4: Fetch sub-pages (limit to 4 to save time/tokens)
    MAX_SUB_PAGES = 4
    for sub_url in sub_links[:MAX_SUB_PAGES]:
        if sub_url in scraped_urls:
            continue
        scraped_urls.add(sub_url)
        time.sleep(random.uniform(1.0, 2.0))

        sub_resp = _http_get(sub_url)
        sub_html = None
        if sub_resp and sub_resp.status_code == 200:
            sub_html = sub_resp.text
        else:
            sub_html = _fetch_with_playwright(sub_url)

        if sub_html:
            sub_text = _extract_clean_text(sub_html)
            if len(sub_text) >= MIN_TEXT_LENGTH:
                all_texts.append(sub_text)
            else:
                logger.debug("Sub-page %s too short (%d chars), skipped.", sub_url, len(sub_text))

    full_text = "\n\n---\n\n".join(all_texts)

    result["text"] = full_text
    result["pages_scraped"] = len(scraped_urls)

    return result
