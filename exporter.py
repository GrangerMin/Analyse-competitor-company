"""
DataExporter — exports qualified leads to CSV/XLSX with domain deduplication.
"""

import logging
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import extract_domain, MIN_RELEVANCE_SCORE

logger = logging.getLogger(__name__)

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "./outputs")

_COLUMNS = [
    "Company URL",
    "Relevance Score",
    "Import/Sourcing Intent Analysis",
    "Extracted Emails",
    "Extracted Phones",
    "High Value Contact",
]


def _serialize_list(lst: list) -> str:
    """Join list items with '; ' for CSV storage."""
    if not lst:
        return ""
    return "; ".join(str(x) for x in lst)


def deduplicate_leads(leads: list[dict]) -> list[dict]:
    """
    Remove duplicate leads by normalized domain. Keeps the entry with the higher score.
    """
    seen: dict[str, dict] = {}
    for lead in leads:
        url = lead.get("url", "")
        domain = extract_domain(url)
        if domain in seen:
            existing_score = seen[domain].get("score", 0)
            current_score = lead.get("score", 0)
            if current_score > existing_score:
                logger.debug("Replacing duplicate domain %s (score %s -> %s)", domain, existing_score, current_score)
                seen[domain] = lead
        else:
            seen[domain] = lead
    logger.info("Dedup: %d leads -> %d unique domains", len(leads), len(seen))
    return list(seen.values())


def export_to_csv(leads: list[dict], filename: str = None) -> str:
    """
    Export qualified leads to CSV.

    Args:
        leads: List of lead dicts with keys: url, score, intent_analysis, emails, phones.
        filename: Optional custom filename. Auto-generated if not provided.

    Returns:
        Path to the saved CSV file.
    """
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"b2b_leads_{timestamp}.csv"

    filepath = os.path.join(OUTPUT_DIR, filename)

    rows = []
    for lead in leads:
        rows.append({
            "Company URL": lead.get("url", ""),
            "Relevance Score": lead.get("score", 0),
            "Import/Sourcing Intent Analysis": lead.get("intent_analysis", ""),
            "Extracted Emails": _serialize_list(lead.get("emails", [])),
            "Extracted Phones": _serialize_list(lead.get("phones", [])),
            "High Value Contact": bool(lead.get("has_high_value_contact", False)),
        })

    df = pd.DataFrame(rows, columns=_COLUMNS)
    df.sort_values("Relevance Score", ascending=False, inplace=True)
    df.to_csv(filepath, index=False, encoding="utf-8-sig")

    logger.info("Exported %d leads to %s", len(rows), filepath)
    return filepath


def export_to_xlsx(leads: list[dict], filename: str = None) -> str:
    """
    Export qualified leads to XLSX.

    Args:
        leads: List of lead dicts.
        filename: Optional custom filename.

    Returns:
        Path to the saved XLSX file.
    """
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"b2b_leads_{timestamp}.xlsx"

    filepath = os.path.join(OUTPUT_DIR, filename)

    rows = []
    for lead in leads:
        rows.append({
            "Company URL": lead.get("url", ""),
            "Relevance Score": lead.get("score", 0),
            "Import/Sourcing Intent Analysis": lead.get("intent_analysis", ""),
            "Extracted Emails": _serialize_list(lead.get("emails", [])),
            "Extracted Phones": _serialize_list(lead.get("phones", [])),
            "High Value Contact": bool(lead.get("has_high_value_contact", False)),
        })

    df = pd.DataFrame(rows, columns=_COLUMNS)
    df.sort_values("Relevance Score", ascending=False, inplace=True)
    df.to_excel(filepath, index=False, engine="openpyxl")

    logger.info("Exported %d leads to %s", len(rows), filepath)
    return filepath
