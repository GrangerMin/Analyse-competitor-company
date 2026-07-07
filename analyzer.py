"""
IntentAnalyzer — cleans scraped text and sends to LLM for import/sourcing intent scoring.
"""

import json
import logging
import re

from openai import OpenAI

from config import (
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
    LLM_MAX_WORDS,
    MIN_RELEVANCE_SCORE,
    USE_RESPONSE_FORMAT,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a B2B lead qualification expert. You will receive the scraped text content from a company website. Your task is to determine whether this company has import/sourcing/global procurement needs.

Look for evidence such as:
- Keywords: "distributor", "importer", "wholesale", "global sourcing", "authorized dealer", "supplier", "import", "export", "procurement", "supply chain", "overseas", "international trade", "cross-border"
- Mentions of serving multiple countries, cross-border logistics, foreign partnerships
- Job postings related to international trade or procurement
- Certifications for international trade (ISO, FDA for import/export)

Scoring guide:
- 1-3: No import/sourcing indications. Purely local business, service company, or irrelevant.
- 4-5: Weak signals. Mentions something international but not clearly procurement-related.
- 6-7: Moderate signals. Clearly mentions importing, distributing foreign products, or exporting.
- 8-10: Strong signals. The company's core business revolves around import/export, global sourcing, or international distribution.

Return ONLY a valid JSON object:
{"score": <int 1-10>, "intent_analysis": "<1-2 sentence summary in English>"}

Do not include any other text, markdown fences, or explanation."""


def _clean_text(text: str, max_words: int = None) -> str:
    """
    Clean and truncate raw web text before sending to LLM:
      1. Remove excessive whitespace.
      2. Remove fragments with fewer than 5 words (likely nav/footer cruft).
      3. Truncate by word count (prefer tiktoken if available, else simple word split)
         to preserve business information completeness.

    Args:
        text: Raw scraped text.
        max_words: Max words to retain. Falls back to config.LLM_MAX_WORDS.
    """
    max_words = max_words or LLM_MAX_WORDS

    # Normalize whitespace
    text = re.sub(r"[\t\r\n]+", " ", text)
    text = re.sub(r"\s{2,}", " ", text).strip()

    # Split into "sentences" (by period) and filter short fragments
    fragments = re.split(r"(?<=[.!?])\s+", text)
    filtered = [f for f in fragments if len(f.split()) >= 5]
    text = " ".join(filtered)

    if not text:
        return ""

    # Try tiktoken-based truncation (accurate for OpenAI models)
    tiktoken_ok = False
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        tokens = enc.encode(text)
        # Estimate words-per-token ratio from a sample; avg ~0.75 words/token for English
        # Use a generous multiplier: max_words * 1.4 tokens-per-word ≈ token budget
        token_budget = int(max_words * 1.4)
        if len(tokens) > token_budget:
            text = enc.decode(tokens[:token_budget])
            # Trim to nearest sentence boundary
            last_period = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
            if last_period > len(text) * 0.7:
                text = text[:last_period + 1]
        tiktoken_ok = True
    except ImportError:
        pass
    except Exception:
        pass

    # Fallback: simple word-based truncation
    if not tiktoken_ok:
        words = text.split()
        if len(words) > max_words:
            text = " ".join(words[:max_words])
            last_period = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
            if last_period > len(text) * 0.7:
                text = text[:last_period + 1]

    return text


def analyze_intent(
    company_url: str,
    scraped_text: str,
    model: str = None,
) -> dict | None:
    """
    Analyze a company's import/sourcing intent using LLM.

    Args:
        company_url: URL being analyzed (for logging).
        scraped_text: Concatenated clean text from the company website.
        model: Override the default LLM model.

    Returns:
        {"score": int, "intent_analysis": str} or None on failure.
    """
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY environment variable is not set.")

    cleaned = _clean_text(scraped_text)
    if not cleaned:
        logger.warning("No meaningful text after cleaning for %s", company_url)
        return {"score": 0, "intent_analysis": "No meaningful content found."}

    client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
    model = model or OPENAI_MODEL

    logger.info("Analyzing intent for %s (%d chars, ~%d words)", company_url, len(cleaned), len(cleaned.split()))

    kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": cleaned},
        ],
        "temperature": 0.3,
        "max_tokens": 500,
    }
    if USE_RESPONSE_FORMAT:
        kwargs["response_format"] = {"type": "json_object"}

    try:
        response = client.chat.completions.create(**kwargs)
    except Exception as e:
        if USE_RESPONSE_FORMAT:
            logger.warning("LLM call with response_format failed (%s). Retrying without it...", e)
            kwargs.pop("response_format", None)
            try:
                response = client.chat.completions.create(**kwargs)
            except Exception as e2:
                logger.error("LLM call failed for %s: %s", company_url, e2)
                return None
        else:
            logger.error("LLM call failed for %s: %s", company_url, e)
            return None

    raw = response.choices[0].message.content.strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", raw)
        if match:
            data = json.loads(match.group(0))
        else:
            logger.error("Failed to parse LLM response for %s: %s", company_url, raw[:200])
            return None

    score = data.get("score", 0)
    analysis = data.get("intent_analysis", "")

    # Validate score
    if not isinstance(score, (int, float)) or score < 1 or score > 10:
        logger.warning("Invalid score from LLM for %s: %s", company_url, score)
        score = 0

    return {"score": int(score), "intent_analysis": str(analysis)}
