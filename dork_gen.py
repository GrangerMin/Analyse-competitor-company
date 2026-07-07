"""
DorkGenerator — converts a user's customer profile into Google Dork queries via LLM.
"""

import json
import logging
from openai import OpenAI
from config import OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL, DORK_COUNT, USE_RESPONSE_FORMAT

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a Google Dork expert for B2B lead generation. Your task is to convert a customer profile description into {dork_count} distinct advanced Google Dork search queries.

Rules:
1. Use operators like intitle:, inurl:, intext:, site: (when relevant), OR, AND, quotes for exact phrases.
2. Target company websites (not B2B platforms like Alibaba, Amazon).
3. Focus on finding companies that are distributors, importers, wholesalers, dealers, or have international procurement needs.
4. Combine location keywords if the profile mentions a region or country.
5. Include contact-related keywords to surface pages with emails/phones (e.g. "contact us", "get in touch", "email", "tel:").
6. **CRITICAL**: EVERY dork MUST automatically append exclusion terms at the end to filter out noise:
   -alibaba -aliexpress -amazon -ebay -etsy -b2c -retail -walmart -shopify -linkedin -facebook -instagram -youtube
7. Each dork should be a single search string, suitable for a search engine.

Return ONLY a valid JSON object in this exact format:
{{"dorks": ["dork1", "dork2", ...]}}

Do not include any other text, markdown fences, or explanation."""


def generate_dorks(customer_profile: str, model: str = None, dork_count: int = None) -> list[str]:
    """
    Call LLM to generate Google Dorks from a customer profile.

    Args:
        customer_profile: Natural language description of the target customer.
        model: Override the default LLM model.
        dork_count: Override the number of dorks to generate.

    Returns:
        List of Google Dork strings.
    """
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY environment variable is not set. Please set it before running.")

    client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
    model = model or OPENAI_MODEL
    dork_count = dork_count or DORK_COUNT

    user_prompt = f"Customer Profile:\n{customer_profile}"

    logger.info("Generating %d Google Dorks for profile: '%s' ...", dork_count, customer_profile[:80])

    kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT.format(dork_count=dork_count)},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.8,
        "max_tokens": 2000,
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
                logger.error("LLM call failed during dork generation: %s", e2)
                raise
        else:
            logger.error("LLM call failed during dork generation: %s", e)
            raise

    raw = response.choices[0].message.content.strip()
    logger.debug("LLM raw response: %s", raw[:300])

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Attempt to extract JSON from markdown fences
        import re
        match = re.search(r"\{[\s\S]*\}", raw)
        if match:
            data = json.loads(match.group(0))
        else:
            raise ValueError(f"Failed to parse LLM response as JSON: {raw[:200]}")

    dorks = data.get("dorks", [])
    if not dorks:
        raise ValueError("LLM returned an empty dorks list.")

    logger.info("Successfully generated %d dorks.", len(dorks))
    for i, d in enumerate(dorks, 1):
        logger.info("  Dork %d: %s", i, d)

    return dorks
