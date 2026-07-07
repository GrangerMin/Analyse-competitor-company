"""
ContactExtractor — extracts emails (regex + junk filter) and phone numbers (phonenumbers library).
"""

import logging
import re

import phonenumbers
from phonenumbers import PhoneNumberMatcher

from config import EMAIL_PATTERN, is_junk_email, has_high_value_email

logger = logging.getLogger(__name__)


def extract_emails(text: str) -> list[str]:
    """
    Extract all email addresses from text, filtering out known junk patterns.
    Returns a deduplicated, sorted list.
    """
    raw_emails = EMAIL_PATTERN.findall(text)
    seen = set()
    result = []
    for email in raw_emails:
        email_lower = email.lower()
        if email_lower in seen:
            continue
        if is_junk_email(email_lower):
            logger.debug("Junk email filtered: %s", email)
            continue
        seen.add(email_lower)
        result.append(email_lower)
    return sorted(result)


def extract_phones(text: str, default_region: str = "US") -> list[str]:
    """
    Use Google's phonenumbers library to find and validate international phone numbers.
    Returns deduplicated, formatted phone numbers (E.164 format).

    Args:
        text: Raw text from web page.
        default_region: ISO country code to use when parsing numbers without country code.
    """
    seen = set()
    result = []

    for match in PhoneNumberMatcher(text, default_region):
        try:
            num = phonenumbers.parse(match.raw_string, default_region)
            if phonenumbers.is_valid_number(num):
                formatted = phonenumbers.format_number(
                    num, phonenumbers.PhoneNumberFormat.E164
                )
                if formatted not in seen:
                    seen.add(formatted)
                    result.append(formatted)
        except phonenumbers.NumberParseException:
            continue

    # Also try a broader match with common international prefixes
    # (phonenumbers may miss some edge cases in unstructured text)
    if not result:
        result = _fallback_phone_regex(text, seen)

    return result


_PHONE_REGEX_FALLBACK = re.compile(
    r"(?:\+?\d{1,3}[\s.\-]?)?"
    r"(?:\(?\d{2,4}\)?[\s.\-]?)?"
    r"\d{2,4}[\s.\-]?\d{2,4}[\s.\-]?\d{2,4}",
)


def _fallback_phone_regex(text: str, already_seen: set[str]) -> list[str]:
    """
    Regex-based phone extraction as a fallback.
    Filters out very short matches (likely product codes).
    """
    result = []
    for match in _PHONE_REGEX_FALLBACK.finditer(text):
        raw = match.group(0).strip()
        # Skip if too short or looks like a product code (too many digits without spacing)
        digits_only = re.sub(r"\D", "", raw)
        if len(digits_only) < 7 or len(digits_only) > 15:
            continue
        if raw not in already_seen:
            already_seen.add(raw)
            result.append(raw)
    return result


def extract_contacts(scraped_text: str, default_region: str = "US") -> dict:
    """
    Convenience: extract both emails and phones from scraped text.

    Returns:
        {"emails": [...], "phones": [...], "has_high_value_contact": bool}
    """
    emails = extract_emails(scraped_text)
    phones = extract_phones(scraped_text, default_region=default_region)
    return {
        "emails": emails,
        "phones": phones,
        "has_high_value_contact": has_high_value_email(emails),
    }
