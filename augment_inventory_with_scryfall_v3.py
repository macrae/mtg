#!/usr/bin/env python3
"""
augment_inventory_with_scryfall_v3.py

v3 Improvements
---------------
- Progress bar with tqdm (falls back to simple prints if tqdm not installed)
- Structured logging (INFO by default; --verbose for DEBUG)
- Max retries and per-request timeout are configurable
- Exponential backoff with jitter on 403/429/5xx
- Optional offline enrichment from Scryfall bulk JSON (--bulk_json)
- Writes a missing_names report and a detailed run log if --logfile is provided
- Clear batch-by-batch progress messages

Usage (online first):
  python augment_inventory_with_scryfall_v3.py \
    --input rakdos_total_inventory_main_only.csv \
    --outprefix augmented_inventory

Offline fallback (download Scryfall "Default Cards" bulk JSON first):
  python augment_inventory_with_scryfall_v3.py \
    --input rakdos_total_inventory_main_only.csv \
    --outprefix augmented_inventory \
    --bulk_json /path/to/default-cards.json

Tip: Personalize the User-Agent string below with contact info.
"""

import argparse
import json
import logging
import random
import sys
import time
from typing import Dict, List, Any, Optional
import difflib

import requests
import pandas as pd

try:
    from tqdm import tqdm
    _TQDM = True
except Exception:
    _TQDM = False

SCRYFALL_COLLECTION_URL = "https://api.scryfall.com/cards/collection"
SCRYFALL_NAMED_URL = "https://api.scryfall.com/cards/named"

HEADERS = {
    "User-Agent": "RakdosDeckBuilder/1.1 (+https://example.com; contact: you@example.com)"
}

def setup_logging(verbose: bool, logfile: Optional[str]) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    handlers = [logging.StreamHandler(sys.stdout)]
    if logfile:
        handlers.append(logging.FileHandler(logfile, mode="w", encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        handlers=handlers
    )

def normalize_name(name: str) -> str:
    return (
        name.lower()
        .replace("—", "-")
        .replace(" - ", " - ")
        .replace(" // ", " // ")
        .strip()
    )

def backoff_sleep(attempt: int, base: float = 0.5, cap: float = 8.0) -> None:
    # Exponential backoff with jitter
    sleep_s = min((2 ** attempt) * base, cap) * (0.75 + random.random() * 0.5)
    logging.debug(f"Sleeping {sleep_s:.2f}s before retry (attempt {attempt})")
    time.sleep(sleep_s)

def should_retry(status: int) -> bool:
    return status in (403, 429, 500, 502, 503, 504)

def fetch_cards_batch(
    names: List[str],
    max_retries: int,
    request_timeout: float,
) -> List[Dict[str, Any]]:
    identifiers = [{"name": n} for n in names]
    payload = {"identifiers": identifiers}
    attempt = 0
    while True:
        try:
            logging.debug(f"POST /cards/collection for {len(names)} names")
            resp = requests.post(
                SCRYFALL_COLLECTION_URL,
                json=payload,
                headers=HEADERS,
                timeout=request_timeout
            )
            if should_retry(resp.status_code):
                attempt += 1
                logging.warning(f"/collection HTTP {resp.status_code}; retrying (attempt {attempt}/{max_retries})")
                if attempt > max_retries:
                    resp.raise_for_status()
                backoff_sleep(attempt)
                continue
            resp.raise_for_status()
            data = resp.json()
            cards = data.get("data", [])
            # Follow pagination if present
            while data.get("has_more"):
                next_page = data.get("next_page")
                if not next_page:
                    break
                logging.debug("GET next_page for /collection pagination")
                resp = requests.get(next_page, headers=HEADERS, timeout=request_timeout)
                if should_retry(resp.status_code):
                    attempt += 1
                    logging.warning(f"next_page HTTP {resp.status_code}; retrying (attempt {attempt}/{max_retries})")
                    if attempt > max_retries:
                        resp.raise_for_status()
                    backoff_sleep(attempt)
                    continue
                resp.raise_for_status()
                data = resp.json()
                cards.extend(data.get("data", []))
            return cards
        except requests.RequestException as e:
            attempt += 1
            logging.warning(f"/collection exception: {e} (attempt {attempt}/{max_retries})")
            if attempt > max_retries:
                raise
            backoff_sleep(attempt)

def fetch_card_named(
    name: str,
    max_retries: int,
    request_timeout: float,
) -> Dict[str, Any]:
    params = {"fuzzy": name}
    attempt = 0
    while True:
        try:
            logging.debug(f"GET /cards/named?fuzzy={name}")
            resp = requests.get(
                SCRYFALL_NAMED_URL,
                params=params,
                headers=HEADERS,
                timeout=request_timeout
            )
            if should_retry(resp.status_code):
                attempt += 1
                logging.warning(f"/named HTTP {resp.status_code} for '{name}'; retrying (attempt {attempt}/{max_retries})")
                if attempt > max_retries:
                    resp.raise_for_status()
                backoff_sleep(attempt)
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            attempt += 1
            logging.warning(f"/named exception for '{name}': {e} (attempt {attempt}/{max_retries})")
            if attempt > max_retries:
                raise
            backoff_sleep(attempt)

def flatten_card(card: Dict[str, Any]) -> Dict[str, Any]:
    flat = {}
    if "card_faces" in card and isinstance(card["card_faces"], list) and card["card_faces"]:
        faces = card["card_faces"]
        mana_cost_joined = " // ".join([f.get("mana_cost", "") for f in faces if isinstance(f, dict)])
        oracle_joined = " // ".join([f.get("oracle_text", "") for f in faces if isinstance(f, dict)])
        type_joined = " // ".join([f.get("type_line", "") for f in faces if isinstance(f, dict)])
        flat["mana_cost"] = mana_cost_joined or card.get("mana_cost", "")
        flat["oracle_text"] = oracle_joined or card.get("oracle_text", "")
        flat["type_line"] = type_joined or card.get("type_line", "")
        flat["power"] = ""
        flat["toughness"] = ""
    flat["name"] = card.get("name")
    flat.setdefault("mana_cost", card.get("mana_cost", ""))
    flat["cmc"] = card.get("cmc")
    flat.setdefault("type_line", card.get("type_line", ""))
    flat.setdefault("oracle_text", card.get("oracle_text", ""))
    flat["power"] = flat.get("power", card.get("power", ""))
    flat["toughness"] = flat.get("toughness", card.get("toughness", ""))
    flat["colors"] = ",".join(card.get("colors", []) or [])
    flat["color_identity"] = ",".join(card.get("color_identity", []) or [])
    flat["set"] = card.get("set")
    flat["set_name"] = card.get("set_name")
    flat["rarity"] = card.get("rarity")
    flat["collector_number"] = card.get("collector_number")
    flat["layout"] = card.get("layout")
    flat["released_at"] = card.get("released_at")
    prices = card.get("prices", {}) or {}
    flat["price_usd"] = prices.get("usd")
    flat["price_usd_foil"] = prices.get("usd_foil")
    flat["price_eur"] = prices.get("eur")
    flat["price_tix"] = prices.get("tix")
    legalities = card.get("legalities", {}) or {}
    flat["legalities"] = ",".join([f"{fmt}:{status}" for fmt, status in legalities.items()])
    image_uris = card.get("image_uris", {}) or {}
    flat["image_normal"] = image_uris.get("normal")
    return flat

def build_offline_index(cards: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    index = {}
    norm_index = {}
    for c in cards:
        nm = c.get("name")
        if not nm:
            continue
        index[nm] = c
        norm_index[normalize_name(nm)] = c
    return {"exact": index, "norm": norm_index}

def offline_lookup(name: str, idx: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    exact = idx["exact"].get(name)
    if exact:
        return exact
    n = normalize_name(name)
    cand = idx["norm"].get(n)
    if cand:
        return cand
    keys = list(idx["norm"].keys())
    matches = difflib.get_close_matches(n, keys, n=1, cutoff=0.85)
    if matches:
        return idx["norm"][matches[0]]
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV with at least 'card_name' column")
    ap.add_argument("--outprefix", default="augmented_inventory", help="Output file prefix (CSV/JSON)")
    ap.add_argument("--batch_size", type=int, default=60, help="Batch size for /cards/collection (<=75)")
    ap.add_argument("--batch_sleep", type=float, default=0.15, help="Sleep between batches (seconds)")
    ap.add_argument("--request_timeout", type=float, default=30.0, help="HTTP request timeout (seconds)")
    ap.add_argument("--max_retries", type=int, default=6, help="Max retries per HTTP call")
    ap.add_argument("--bulk_json", default=None, help="Path to local Scryfall bulk JSON for offline/backup")
    ap.add_argument("--verbose", action="store_true", help="Verbose (DEBUG) logging")
    ap.add_argument("--logfile", default=None, help="Optional logfile path to write detailed run logs")
    args = ap.parse_args()

    setup_logging(args.verbose, args.logfile)
    logging.info("Starting augmentation v3")

    try:
        df = pd.read_csv(args.input)
    except Exception as e:
        logging.error(f"Failed to read input CSV: {e}")
        sys.exit(1)

    if "card_name" not in df.columns:
        logging.error("Input CSV must have a 'card_name' column.")
        sys.exit(1)

    names = [str(n).strip() for n in df["card_name"].tolist() if pd.notna(n)]
    unique_names = sorted(set(names))
    logging.info(f"Unique names to enrich: {len(unique_names)}")

    offline_idx = None
    if args.bulk_json:
        try:
            with open(args.bulk_json, "r", encoding="utf-8") as f:
                bulk = json.load(f)
            cards = bulk.get("data", bulk if isinstance(bulk, list) else [])
            offline_idx = build_offline_index(cards)
            logging.info(f"Loaded offline index with {len(cards)} cards")
        except Exception as e:
            logging.warning(f"Could not load bulk JSON '{args.bulk_json}': {e}")

    augmented: Dict[str, Dict[str, Any]] = {}
    missing: List[str] = []

    total = len(unique_names)
    i = 0
    progress = tqdm(total=total, desc="Fetching Scryfall data", unit="cards") if _TQDM else None

    while i < total:
        chunk = unique_names[i:i + args.batch_size]
        logging.info(f"[Batch {i}-{i+len(chunk)}] Requesting {len(chunk)} names")
        try:
            cards = fetch_cards_batch(chunk, args.max_retries, args.request_timeout)
            logging.info(f"Retrieved {len(cards)} cards in batch")
            for c in cards:
                try:
                    augmented[c["name"]] = flatten_card(c)
                except Exception as e:
                    logging.warning(f"Failed to flatten '{c.get('name','?')}': {e}")
            # Find which names didn't come back
            returned_names = {c.get("name") for c in cards if "name" in c}
            for nm in chunk:
                if nm not in returned_names:
                    logging.debug(f"'{nm}' not in batch results; trying /named")
                    try:
                        c = fetch_card_named(nm, args.max_retries, args.request_timeout)
                        augmented[c["name"]] = flatten_card(c)
                        time.sleep(args.batch_sleep)
                    except Exception as e:
                        logging.warning(f"/named failed for '{nm}': {e}")
                        if offline_idx:
                            oc = offline_lookup(nm, offline_idx)
                            if oc:
                                augmented[oc["name"]] = flatten_card(oc)
                            else:
                                missing.append(nm)
                        else:
                            missing.append(nm)
        except Exception as e:
            logging.warning(f"Batch failed entirely: {e}. Falling back per-name/offline.")
            for nm in chunk:
                try:
                    c = fetch_card_named(nm, args.max_retries, args.request_timeout)
                    augmented[c["name"]] = flatten_card(c)
                    time.sleep(args.batch_sleep)
                except Exception as e2:
                    logging.warning(f"/named failed for '{nm}': {e2}")
                    if offline_idx:
                        oc = offline_lookup(nm, offline_idx)
                        if oc:
                            augmented[oc["name"]] = flatten_card(oc)
                        else:
                            missing.append(nm)
                    else:
                        missing.append(nm)

        if progress:
            progress.update(len(chunk))
        i += args.batch_size
        time.sleep(args.batch_sleep)

    if progress:
        progress.close()

    # Build output rows preserving original columns
    rows = []
    for _, row in df.iterrows():
        nm = str(row["card_name"]).strip()
        meta = augmented.get(nm)
        # fallback: if offline index available, try fuzzy name
        if meta is None and offline_idx is not None:
            oc = offline_lookup(nm, offline_idx)
            if oc:
                meta = flatten_card(oc)
        combined = {**row.to_dict(), **(meta or {})}
        rows.append(combined)

    out_df = pd.DataFrame(rows)

    out_csv = f"{args.outprefix}.csv"
    out_json = f"{args.outprefix}.json"
    try:
        out_df.to_csv(out_csv, index=False)
        out_df.to_json(out_json, orient="records", indent=2, force_ascii=False)
    except Exception as e:
        logging.error(f"Failed to write outputs: {e}")
        sys.exit(1)

    if missing:
        miss_path = f"{args.outprefix}_missing_names.txt"
        try:
            with open(miss_path, "w", encoding="utf-8") as f:
                for m in missing:
                    f.write(m + "\n")
            logging.info(f"{len(missing)} names missing. See {miss_path}")
        except Exception as e:
            logging.warning(f"Failed to write missing names file: {e}")

    logging.info(f"Wrote: {out_csv}")
    logging.info(f"Wrote: {out_json}")
    if missing:
        logging.info(f"Missing examples: {missing[:5]}")

if __name__ == "__main__":
    main()
