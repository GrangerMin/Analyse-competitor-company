#!/usr/bin/env python3
"""
B2B Lead Mining & Information Scraping Tool — Main Pipeline Orchestrator

Usage:
    python main.py                              # interactive mode
    python main.py --profile "..."              # command-line mode
    python main.py --profile "..." --csv        # export CSV only
    python main.py --profile "..." --xlsx       # export XLSX only
    python main.py --profile "..." --format csv # same as --csv
"""

import argparse
import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from config import (
    SEARCH_REGION,
    MIN_RELEVANCE_SCORE,
    OPENAI_API_KEY,
    MAX_WORKERS,
)
from dork_gen import generate_dorks
from search_engine import search_dorks
from scraper import scrape_company_site
from analyzer import analyze_intent
from extractor import extract_contacts
from exporter import export_to_csv, export_to_xlsx, deduplicate_leads

# ---- Logging Setup ----
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
)
logger = logging.getLogger("b2b_miner")


# Fallback dorks for dry-run testing without an API key
# Google fully supports these operators: intitle:, inurl:, intext:, -, "", OR
_FALLBACK_DORKS = [
    'intitle:"optics manufacturer" OR intitle:"photonics" "CNC machining" "contact" -alibaba -aliexpress -amazon -ebay -linkedin',
    'intitle:"precision optics" OR intitle:"custom optics" "machined housings" "CNC" "about" -b2c -retail -etsy -walmart',
    'intext:"optical components" AND intext:"CNC machined" "contact us" -alibaba -aliexpress -amazon -shopify -facebook',
    'intitle:"photonics" manufacturing "custom housings" OR "precision machining" "contact" -linkedin -ebay -b2c',
    'inurl:about "optics" "machining" OR "CNC" manufacturer -alibaba -aliexpress -amazon -walmart',
    'intitle:"optical engineering" OR "optomechanical" CNC contact email -shopify -ebay -etsy',
    '"custom optics" "machined parts" OR "housings" email OR tel contact -alibaba -amazon -b2c -retail -linkedin',
]


def run_pipeline(
    customer_profile: str,
    search_region: str = None,
    output_format: str = "csv",
    dry_run: bool = False,
    workers: int = None,
) -> list[dict]:
    """
    Execute the full B2B lead mining pipeline.

    Returns:
        List of qualified lead dicts.
    """
    search_region = search_region or SEARCH_REGION
    workers = workers or MAX_WORKERS

    logger.info("=" * 60)
    logger.info("B2B Lead Mining Pipeline Started")
    logger.info("  Profile : %s", customer_profile)
    logger.info("  Region  : %s", search_region)
    logger.info("  Time    : %s", datetime.now().isoformat())
    logger.info("=" * 60)

    # ---- Step 1: Generate Dorks ----
    logger.info("\n>>> STEP 1: Generating Google Dorks ...")
    use_fallback = False
    if dry_run and not OPENAI_API_KEY:
        logger.warning("No OPENAI_API_KEY set — using built-in fallback dorks for dry-run test.")
        use_fallback = True
        dorks = _FALLBACK_DORKS
    else:
        try:
            dorks = generate_dorks(customer_profile)
        except Exception as e:
            if dry_run:
                logger.warning("Dork generation failed (%s). Using built-in fallback dorks for dry-run.", e)
                use_fallback = True
                dorks = _FALLBACK_DORKS
            else:
                logger.error("Dork generation failed: %s", e)
                return []

    if not dorks:
        logger.error("No dorks generated. Aborting.")
        return []

    # ---- Step 2: Search & Collect URLs ----
    logger.info("\n>>> STEP 2: Searching Google (DDG fallback) for target URLs ...")
    urls = search_dorks(dorks, region=search_region)
    if not urls:
        logger.warning("No URLs collected from search. Aborting.")
        return []
    logger.info("Collected %d unique company URLs.", len(urls))

    if dry_run:
        logger.info("Dry-run mode: stopping after URL collection.")
        for i, url in enumerate(urls[:20], 1):
            logger.info("  %d. %s", i, url)
        return []

    # ---- Step 3: Scrape each site & analyze intent (concurrent) ----
    logger.info("\n>>> STEP 3: Scraping & Analyzing each site (workers=%d) ...", workers)
    qualified_leads: list[dict] = []
    total = len(urls)
    lock = threading.Lock()
    completed = 0

    def process_site(url: str) -> dict | None:
        """Scrape + analyze a single site. Returns a lead dict or None."""
        # 3a. Scrape
        scraped = scrape_company_site(url)
        if not scraped.get("text"):
            logger.warning("[%s] No text extracted. Skipping.", url)
            return None

        # 3b. Analyze intent
        try:
            result = analyze_intent(url, scraped["text"])
        except Exception as e:
            logger.error("[%s] Intent analysis failed: %s", url, e)
            return None

        if result is None:
            logger.warning("[%s] LLM returned no result. Skipping.", url)
            return None

        score = result.get("score", 0)
        analysis = result.get("intent_analysis", "")

        logger.info("[%s] Score: %d/10  |  %s", url, score, analysis)

        if score < MIN_RELEVANCE_SCORE:
            logger.info("[%s] Score below threshold (%d). Discarded.", url, MIN_RELEVANCE_SCORE)
            return None

        # 3c. Extract contacts
        contacts = extract_contacts(scraped["text"])

        return {
            "url": url,
            "score": score,
            "intent_analysis": analysis,
            "emails": contacts.get("emails", []),
            "phones": contacts.get("phones", []),
            "has_high_value_contact": contacts.get("has_high_value_contact", False),
        }

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {executor.submit(process_site, url): url for url in urls}
        for future in as_completed(future_map):
            url = future_map[future]
            try:
                lead = future.result()
            except Exception as e:
                logger.error("[%s] Worker crashed: %s", url, e)
                continue

            with lock:
                completed += 1
                if lead:
                    qualified_leads.append(lead)
                    em_len = len(lead.get("emails", []))
                    ph_len = len(lead.get("phones", []))
                    hv = "HIGH-VALUE" if lead.get("has_high_value_contact") else ""
                    logger.info("[%d/%d] Qualified: %s | Score=%d | Emails=%d Phones=%d %s",
                                completed, total, url, lead["score"], em_len, ph_len, hv)

    # ---- Step 4: Global Dedup ----
    logger.info("\n>>> STEP 4: Deduplicating leads by domain ...")
    qualified_leads = deduplicate_leads(qualified_leads)

    # ---- Step 5: Export ----
    logger.info("\n>>> STEP 5: Exporting results ...")
    export_leads(qualified_leads, output_format)

    # ---- Summary ----
    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("  URLs collected     : %d", total)
    logger.info("  Qualified leads    : %d", len(qualified_leads))
    logger.info("=" * 60)

    return qualified_leads


def export_leads(leads: list[dict], fmt: str):
    """Export leads to the specified format(s)."""
    if not leads:
        logger.warning("No qualified leads to export.")
        return

    if fmt in ("csv", "both"):
        path = export_to_csv(leads)
        logger.info("  CSV  saved to: %s", path)
    if fmt in ("xlsx", "both"):
        path = export_to_xlsx(leads)
        logger.info("  XLSX saved to: %s", path)


def main():
    parser = argparse.ArgumentParser(
        description="B2B Lead Mining & Information Scraping Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py
  python main.py --profile "Medical device distributors in Germany with import needs"
  python main.py --profile "European food importers" --region de-de --format both
  python main.py --profile "..." --dry-run
        """,
    )
    parser.add_argument(
        "-p", "--profile",
        type=str,
        default=None,
        help="Customer profile description (e.g. 'Medical device distributors in Europe').",
    )
    parser.add_argument(
        "-r", "--region",
        type=str,
        default=SEARCH_REGION,
        help=f"DuckDuckGo search region (default: {SEARCH_REGION}).",
    )
    parser.add_argument(
        "-f", "--format",
        type=str,
        choices=["csv", "xlsx", "both"],
        default="csv",
        help="Output format (default: csv).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only generate dorks and collect URLs, skip scraping.",
    )
    parser.add_argument(
        "-w", "--workers",
        type=int,
        default=MAX_WORKERS,
        help=f"Number of concurrent scraping threads (default: {MAX_WORKERS}).",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Get profile
    profile = args.profile
    if not profile:
        if sys.stdin.isatty():
            print("\n" + "=" * 60)
            print("  B2B Lead Mining & Information Scraping Tool")
            print("=" * 60)
            profile = input("\nEnter customer profile:\n> ").strip()
        else:
            profile = sys.stdin.read().strip()

    if not profile:
        print("ERROR: No customer profile provided.", file=sys.stderr)
        sys.exit(1)

    # Validate API key
    if not OPENAI_API_KEY and not args.dry_run:
        print("ERROR: OPENAI_API_KEY environment variable is not set.", file=sys.stderr)
        print("  Set it with: export OPENAI_API_KEY=sk-...", file=sys.stderr)
        sys.exit(1)
    if not OPENAI_API_KEY and args.dry_run:
        print("NOTE: No API key set — dry-run will use built-in fallback dorks.", file=sys.stderr)

    run_pipeline(
        customer_profile=profile,
        search_region=args.region,
        output_format=args.format,
        dry_run=args.dry_run,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
