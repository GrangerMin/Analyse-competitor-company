"""
B2B Lead Mining & Information Scraping Tool — Global Configuration
"""

import os
import random
import re

# =============================================================================
# API Configuration (OpenAI / DeepSeek compatible)
# =============================================================================
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

# Set to "0" or "false" to disable response_format (required for DeepSeek & some providers)
_use_format = os.environ.get("OPENAI_USE_RESPONSE_FORMAT", "1").lower()
USE_RESPONSE_FORMAT = _use_format not in ("0", "false", "no")

# =============================================================================
# Search Engine Configuration (Google via curl_cffi)
# =============================================================================
SEARCH_REGION = os.environ.get("SEARCH_REGION", "us-en")   # e.g. us-en, uk-en, de-de
MAX_SEARCH_RESULTS = int(os.environ.get("MAX_SEARCH_RESULTS", "50"))
DORK_COUNT = int(os.environ.get("DORK_COUNT", "7"))
GOOGLE_RESULTS_PER_PAGE = int(os.environ.get("GOOGLE_RESULTS_PER_PAGE", "20"))
GOOGLE_MAX_PAGES = int(os.environ.get("GOOGLE_MAX_PAGES", "3"))  # 20*3 ≈ 60 results per dork
GOOGLE_DELAY_BETWEEN_PAGES = (2.0, 5.0)   # random range in seconds
GOOGLE_DELAY_BETWEEN_DORKS = (8.0, 15.0)  # random range in seconds

# Map DDG-style region codes to Google 'gl' (country) + 'hl' (language)
_REGION_MAP: dict[str, tuple[str, str]] = {
    "us-en": ("us", "en"),
    "uk-en": ("gb", "en"),
    "gb-en": ("gb", "en"),
    "de-de": ("de", "de"),
    "fr-fr": ("fr", "fr"),
    "es-es": ("es", "es"),
    "it-it": ("it", "it"),
    "nl-nl": ("nl", "nl"),
    "jp-jp": ("jp", "ja"),
    "cn-zh": ("cn", "zh-CN"),
    "br-pt": ("br", "pt"),
    "ca-en": ("ca", "en"),
    "au-en": ("au", "en"),
    "in-en": ("in", "en"),
    "se-sv": ("se", "sv"),
    "ch-de": ("ch", "de"),
    "at-de": ("at", "de"),
    "be-fr": ("be", "fr"),
    "pl-pl": ("pl", "pl"),
}

# CAPTCHA detection keywords in response body
_CAPTCHA_INDICATORS = [
    "unusual traffic", "automated requests", "captcha",
    "sorry/index", "Detecting automated queries",
    "not a robot", "recaptcha",
]

# =============================================================================
# Scraping Configuration
# =============================================================================
REQUEST_TIMEOUT = int(os.environ.get("REQUEST_TIMEOUT", "15"))
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "3"))
BASE_RETRY_DELAY = float(os.environ.get("BASE_RETRY_DELAY", "2.0"))
MIN_TEXT_LENGTH = int(os.environ.get("MIN_TEXT_LENGTH", "200"))       # skip pages with less text
LLM_MAX_WORDS = int(os.environ.get("LLM_MAX_WORDS", "2500"))           # words fed to LLM (not chars)

# ---- curl_cffi Configuration (TLS fingerprint impersonation) ----
CURL_CFFI_IMPERSONATE = os.environ.get("CURL_CFFI_IMPERSONATE", "chrome110")

# ---- Concurrency ----
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "8"))  # ThreadPoolExecutor workers

# =============================================================================
# Exponential Backoff for Rate Limiting (HTTP 429)
# =============================================================================
BACKOFF_BASE = int(os.environ.get("BACKOFF_BASE", "10"))   # 10s -> 30s -> 60s
BACKOFF_MAX = int(os.environ.get("BACKOFF_MAX", "60"))
BACKOFF_MULTIPLIER = 3

# =============================================================================
# Intent Scoring Threshold
# =============================================================================
MIN_RELEVANCE_SCORE = int(os.environ.get("MIN_RELEVANCE_SCORE", "6"))

# =============================================================================
# User-Agent Pool
# =============================================================================
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:125.0) Gecko/20100101 Firefox/125.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:125.0) Gecko/20100101 Firefox/125.0",
    "Mozilla/5.0 (X11; Linux x86_64; rv:125.0) Gecko/20100101 Firefox/125.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 Edg/124.0.0.0",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Mobile/15E148 Safari/604.1",
]

# =============================================================================
# Request Headers Template
# =============================================================================
def build_headers(referer: str = "") -> dict:
    ua = random.choice(USER_AGENTS)
    headers = {
        "User-Agent": ua,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "DNT": "1",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
        "Cache-Control": "max-age=0",
    }
    if referer:
        headers["Referer"] = referer
    return headers


# =============================================================================
# Domain Blacklist (B2B platforms + social media + aggregators)
# =============================================================================
DOMAIN_BLACKLIST = [
    # B2B Platforms
    "alibaba.com", "made-in-china.com", "aliexpress.com", "dhgate.com",
    "globalsources.com", "tradeindia.com", "indiamart.com", "ec21.com",
    "ecplaza.net", "wholesalecentral.com", "b2bmap.com", "exportersindia.com",
    "go4worldbusiness.com", "tradekey.com", "thomasnet.com", "kompass.com",
    # E-commerce Marketplaces
    "amazon.com", "amazon.co.uk", "amazon.de", "amazon.fr",
    "ebay.com", "ebay.co.uk", "ebay.de",
    "walmart.com", "etsy.com", "shopify.com",
    "wish.com", "newegg.com", "target.com", "bestbuy.com", "flipkart.com",
    # Social Media & Content
    "linkedin.com", "facebook.com", "twitter.com", "x.com",
    "instagram.com", "youtube.com", "pinterest.com", "tiktok.com",
    "reddit.com", "quora.com", "medium.com", "tumblr.com", "snapchat.com",
    "flickr.com", "vimeo.com", "dailymotion.com",
    # Directories & Aggregators
    "wikipedia.org", "yelp.com", "trustpilot.com", "glassdoor.com",
    "indeed.com", "crunchbase.com", "bloomberg.com", "reuters.com",
    "yellowpages.com", "manta.com", "hotfrog.com", "cylex.us.com",
]

# =============================================================================
# Internal Link Discovery Patterns (for finding about/contact pages)
# =============================================================================
_INTERNAL_PAGE_PATTERN = re.compile(
    r"(?i)(about[\-_]?(us|company|overview|profile|team)?|"
    r"contact[\-_]?(us)?|"
    r"get[\-_]?in[\-_]?touch|"
    r"our[\-_]?(team|story|company)|"
    r"who[\-_]?we[\-_]?are|"
    r"company[\-_]?(profile|overview|info|details))"
)

# Common relative paths to try as fallback when no links are found
FALLBACK_PAGE_PATHS = [
    "/about", "/about-us", "/aboutus",
    "/contact", "/contact-us", "/contactus",
    "/company/about", "/company/about-us",
    "/our-team", "/ourteam", "/team",
    "/who-we-are", "/company-profile",
]

# =============================================================================
# Email Extraction & Junk Filter
# =============================================================================
EMAIL_PATTERN = re.compile(
    r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
    re.IGNORECASE,
)

JUNK_EMAIL_PATTERNS = [
    re.compile(r"noreply@", re.IGNORECASE),
    re.compile(r"no[\-._]?reply@", re.IGNORECASE),
    re.compile(r"donotreply@", re.IGNORECASE),
    re.compile(r"sentry@", re.IGNORECASE),
    re.compile(r"webmaster@", re.IGNORECASE),
    re.compile(r"postmaster@", re.IGNORECASE),
    re.compile(r"abuse@", re.IGNORECASE),
    re.compile(r"security@", re.IGNORECASE),
    re.compile(r"privacy@", re.IGNORECASE),
    re.compile(r"hostmaster@", re.IGNORECASE),
    re.compile(r"^www@", re.IGNORECASE),
    re.compile(r"^root@", re.IGNORECASE),
    re.compile(r"^test@", re.IGNORECASE),
    re.compile(r"^example@", re.IGNORECASE),
    re.compile(r"notifications?@", re.IGNORECASE),
    re.compile(r"^devnull@", re.IGNORECASE),
    re.compile(r"^null@", re.IGNORECASE),
    re.compile(r"^admin@", re.IGNORECASE),
    re.compile(r"^hello@", re.IGNORECASE),
    # Generic support emails from SaaS platforms (intercept mails)
    re.compile(r"^support@(shopify|slack|stripe|paypal|hubspot|salesforce|zendesk|intercom)\.", re.IGNORECASE),
]

# =============================================================================
# High-Value Email Prefix Detection
# =============================================================================
_HIGH_VALUE_PREFIXES = [
    "purchasing", "purchase", "sourcing", "source",
    "supply", "supplychain", "supplier",
    "buyer", "buying",
    "ceo", "president", "director", "md",
    "procurement", "procure",
    "sales", "trade", "export", "import",
    "international", "global", "overseas",
    "info", "contact", "inquiry", "enquiry",
    "admin", "management", "office",
]
_HIGH_VALUE_PATTERN = re.compile(
    r"^(" + "|".join(_HIGH_VALUE_PREFIXES) + r")[\d._\-]*@",
    re.IGNORECASE,
)


def has_high_value_email(emails: list[str]) -> bool:
    """Return True if any email's local-part prefix matches high-value keywords."""
    for email in emails:
        local = email.split("@")[0] if "@" in email else email
        if _HIGH_VALUE_PATTERN.match(local):
            return True
    return False


def random_user_agent() -> str:
    return random.choice(USER_AGENTS)


def extract_domain(url: str) -> str:
    """Extract normalized domain from a URL (e.g. 'www.example.com' -> 'example.com')."""
    from urllib.parse import urlparse
    netloc = urlparse(url).netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    return netloc


def is_blacklisted(url: str) -> bool:
    """Return True if the URL's domain matches any blacklisted pattern."""
    domain = extract_domain(url)
    for blocked in DOMAIN_BLACKLIST:
        if domain == blocked or domain.endswith("." + blocked):
            return True
    return False


def is_junk_email(email: str) -> bool:
    """Return True if the email matches any junk pattern."""
    for pattern in JUNK_EMAIL_PATTERNS:
        if pattern.search(email):
            return True
    return False
