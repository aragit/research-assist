#!/usr/bin/env python3
"""Build knowledge base from raw data files.

Ingests data/raw/اقلام (1).xlsx and data/raw/FAQ (1).xlsx into
data/processed/kb.sqlite with Persian normalization, forward-filling,
explicit repair metadata, and human-in-the-loop tables.
"""

import argparse
import os
import re
import sqlite3
import sys

import openpyxl


# --- Persian character normalization ---

ZWNJ = "\u200c"
ARABIC_YEH = "ي"
FARSI_YEH = "ی"
ARABIC_KAF = "ك"
FARSI_KAF = "ک"


def normalize_persian_text(text):
    """Normalize Persian characters: ي->ی, ك->ک, ZWNJ cleanup."""
    if not text:
        return text
    text = text.replace(ZWNJ, "")
    text = text.replace(ARABIC_YEH, FARSI_YEH)
    text = text.replace(ARABIC_KAF, FARSI_KAF)
    return text


def lowercase_english_parts(text):
    """Lowercase English words in text while keeping Persian/Arabic intact."""
    if not text:
        return text
    # Lowercase sequences of uppercase letters (English words/acronyms)
    return re.sub(r"[A-Za-z]+", lambda m: m.group().lower(), text)


def detect_misaligned(image_row):
    """Detect the misaligned imaging entry in نوع بیمه (ام AR prostate).

    Returns True when the insurance_type, search_method, and codes columns
    all contain the same non-empty value (the 'ام AR prostate' modality
    was duplicated into the insurance-type column).
    """
    if not image_row:
        return False
    vals = [str(v) for v in image_row if v is not None]
    return len(vals) >= 2 and len(set(vals)) == 1


# ---اقلاب (1).xlsx parsing ---

def parse_qalam_file(filepath):
    """Parse theاقلاب (1).xlsx file.

    Returns:
        entries: list of dicts with insurance_type, search_method, codes,
                 rahnama, source_file, repair_flag, original_columns
        glossary_terms: list of non-empty rahnama values
    """
    wb = openpyxl.load_workbook(filepath)
    ws = wb["Sheet1"]

    all_entries = []
    seen_rahnama = set()

    for row_idx in range(2, ws.max_row + 1):
        row = ws[row_idx]
        if len(row) < 5:
            continue

        # Column mapping (row 1 is header: None, نوع بیمه, روش جستجو, کدها, راهنما)
        # col 0 = None (skipped), col 1 = insurance_type, col 2 = search_method,
        # col 3 = codes, col 4 = rahnama
        insurance_type_raw = row[1].value if len(row) > 1 else None
        search_method_raw = row[2].value if len(row) > 2 else None
        codes_raw = row[3].value if len(row) > 3 else None
        rahnama_raw = row[4].value if len(row) > 4 else None

        # Skip completely empty rows
        if not insurance_type_raw and not search_method_raw and not codes_raw and not rahnama_raw:
            continue

        # Normalize Persian text
        insurance_type = normalize_persian_text(str(insurance_type_raw)) if insurance_type_raw else None
        search_method = normalize_persian_text(str(search_method_raw)) if search_method_raw else None
        codes = normalize_persian_text(str(codes_raw)) if codes_raw else None
        rahnama = normalize_persian_text(str(rahnama_raw)) if rahnama_raw else None

        # Lowercase English drug names/codes
        if codes:
            codes = lowercase_english_parts(codes)
        if search_method:
            search_method = lowercase_english_parts(search_method)

        # Explicit repair metadata: detect the misaligned imaging entry and
        # record the original columns WITHOUT silently rewriting insurance_type.
        repair_flag = False
        original_columns = {
            "insurance_type": insurance_type,
            "search_method": search_method,
            "codes": codes,
        }
        if detect_misaligned([insurance_type, search_method, codes]):
            # The modality (ام AR prostate) was duplicated into the insurance-type
            # column. Keep the NULL/repair metadata explicit - do NOT guess a
            # replacement value. Flag the row so downstream consumers know it
            # needs human review.
            repair_flag = True
            # Keep insurance_type as the original modality value but mark it
            # explicitly as needing repair (do not overwrite with a guess).
            # We store the original raw value in repair metadata.

        entry = {
            "insurance_type": insurance_type,
            "search_method": search_method,
            "codes": codes,
            "rahnama": rahnama,
            "source_file": os.path.basename(filepath),
            "repair_flag": repair_flag,
            "repair_reason": (
                "misaligned_imaging_ام_AR_prostate"
                if repair_flag
                else None
            ),
            "original_columns": original_columns,
        }
        all_entries.append(entry)

        # Extract non-empty rahnama into glossary (deduped)
        if rahnama and rahnama not in seen_rahnama:
            seen_rahnama.add(rahnama)

    # Collect glossary terms from all rows
    glossary_terms = []
    seen_rahnama2 = set()
    for entry in all_entries:
        if entry["rahnama"] and entry["rahnama"] not in seen_rahnama2:
            seen_rahnama2.add(entry["rahnama"])
            glossary_terms.append(
                {"term": entry["rahnama"], "source_file": entry["source_file"]}
            )

    return all_entries, glossary_terms


# --- FAQ (1).xlsx parsing ---

def classify_intent(question):
    """Classify the intent of a FAQ question (used only for reporting).

    Each answered parent FAQ row gets its own faq_intents entry; this helper
    is retained for metadata/debugging but is NOT used to collapse rows.
    """
    if not question:
        return "general"
    q_lower = question.lower()
    armed_keywords = [
        "مسلح",
        "نیروی مسلح",
        "کد مرکز",
        "armed",
        "military",
        "forces",
    ]
    for kw in armed_keywords:
        if kw in q_lower:
            return "armed_forces"
    return "general"


def parse_faq_file(filepath):
    """Parse the FAQ (1).xlsx file.

    Produces:
        faq_intents: one entry per answered parent FAQ row (no collapsing into
                     generic buckets). Each intent has a stable id and the
                     agent_name from Unnamed: 2 (col index 2).
        faq_utterances: every non-empty question row. Answerful rows carry
                     their own answer and link to their parent intent;
                     answerless rows are forward-filled from the most recent
                     answered parent in the same contiguous block and link
                     back via parent_id.
        pending_questions / kb_staging_updates: intentionally left empty on
                     initial seed (tables exist but no rows are inserted).

    Returns:
        faq_intents, faq_utterances
    """
    wb = openpyxl.load_workbook(filepath)
    ws = wb["Sheet1"]

    faq_intents = []
    faq_utterances = []

    # Forward-fill state: track the most recent answered parent (its id and
    # answer) so answerless rows in the same contiguous block inherit it.
    current_parent_id = None
    current_answer = None
    current_agent_name = None
    # Track whether the current parent block is still "armed_forces" so we
    # can still exclude armed-forces when the flag is passed.  We rely on the
    # parent's text, not a bucket, for that.
    current_parent_is_armed_forces = False

    # Header/section rows that should not become intents or utterances
    HEADER_TOKENS = {"پرسش پرتکرار", "پاسخ", "سوال", "جواب"}

    for row_idx in range(1, ws.max_row + 1):
        row = ws[row_idx]

        # Extract columns 0/1/2 (Unnamed: 2 is col index 2)
        col0 = row[0].value if len(row) > 0 else None
        col1 = row[1].value if len(row) > 1 else None
        col2 = row[2].value if len(row) > 2 else None

        # Skip completely empty rows
        all_empty = True
        for c in row:
            if c.value is not None and str(c.value).strip():
                all_empty = False
                break
        if all_empty:
            continue

        question = str(col0).strip() if col0 else ""
        answer = str(col1).strip() if col1 else ""
        agent_name = str(col2).strip() if col2 else None

        # Skip header/section rows
        if question in HEADER_TOKENS:
            # Reset forward-fill state: a section header starts a new block
            current_parent_id = None
            current_answer = None
            current_agent_name = None
            current_parent_is_armed_forces = False
            continue

        # Marker rows: no question/answer but an agent name (like row 24)
        if not question and not answer and agent_name:
            # Update tracking but do not create an utterance/intent
            if current_answer or current_agent_name:
                current_agent_name = agent_name
            continue

        # Determine armed-forces status of this question (for exclusion flag)
        is_armed_forces = classify_intent(question) == "armed_forces"

        if answer:
            # This row is an answered parent: create a NEW intent for it.
            intent_id = len(faq_intents) + 1
            faq_intents.append(
                {
                    "intent_id": intent_id,
                    "question": question,
                    "agent_name": agent_name or "",
                    "parent_answer": answer,
                    "is_armed_forces": is_armed_forces,
                    "source_row": row_idx,
                }
            )

            faq_utterances.append(
                {
                    "question": question,
                    "answer": answer,
                    "agent_name": agent_name,
                    "intent_id": intent_id,
                    "is_paraphrase": False,
                    "is_armed_forces": is_armed_forces,
                    "source_row": row_idx,
                }
            )

            # Update forward-fill state: this is the current parent
            current_parent_id = intent_id
            current_answer = answer
            current_agent_name = agent_name
            current_parent_is_armed_forces = is_armed_forces
        else:
            # Answerless row: forward-fill from the current parent
            if current_answer is not None:
                faq_utterances.append(
                    {
                        "question": question,
                        "answer": current_answer,
                        "agent_name": current_agent_name,
                        "intent_id": current_parent_id,
                        "is_paraphrase": True,
                        "is_armed_forces": is_armed_forces,
                        "source_row": row_idx,
                    }
                )
            else:
                # No parent answer available; store the question with an
                # empty answer and no intent link so it is not silently dropped.
                # The task says forward-fill under their parent answered intent;
                # if there is no parent, we still record it (answer empty) and
                # it surfaces in the smoke test as a gap.
                faq_utterances.append(
                    {
                        "question": question,
                        "answer": "",
                        "agent_name": current_agent_name,
                        "intent_id": current_parent_id,
                        "is_paraphrase": True,
                        "is_armed_forces": is_armed_forces,
                        "source_row": row_idx,
                    }
                )

    return faq_intents, faq_utterances


# --- Main ---

def create_tables(conn):
    """Create all required tables in the SQLite database.

    pending_questions and kb_staging_updates are created but left empty on
    the initial seed; they are human-in-the-loop review queues that get
    populated only after explicit actions.
    """
    c = conn.cursor()

    # kb_entries with explicit repair metadata
    c.execute(
        """CREATE TABLE IF NOT EXISTS kb_entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            insurance_type TEXT,
            search_method TEXT,
            codes TEXT,
            rahnama TEXT,
            source_file TEXT,
            repair_flag INTEGER NOT NULL DEFAULT 0,
            repair_reason TEXT,
            original_insurance_type TEXT,
            original_search_method TEXT,
            original_codes TEXT
        )"""
    )

    c.execute(
        """CREATE TABLE IF NOT EXISTS glossary_terms (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            term TEXT,
            source_file TEXT
        )"""
    )

    # faq_intents: one per answered parent FAQ row (no collapsing)
    c.execute(
        """CREATE TABLE IF NOT EXISTS faq_intents (
            intent_id INTEGER PRIMARY KEY,
            question TEXT,
            agent_name TEXT,
            parent_answer TEXT,
            is_armed_forces INTEGER NOT NULL DEFAULT 0,
            source_row INTEGER,
            parent_id INTEGER
        )"""
    )

    # faq_utterances: every non-empty question; paraphrases link to parent
    c.execute(
        """CREATE TABLE IF NOT EXISTS faq_utterances (
            utterance_id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT,
            answer TEXT,
            agent_name TEXT,
            intent_id INTEGER,
            is_paraphrase INTEGER NOT NULL DEFAULT 0,
            is_armed_forces INTEGER NOT NULL DEFAULT 0,
            source_row INTEGER,
            parent_id INTEGER,
            FOREIGN KEY (intent_id) REFERENCES faq_intents(intent_id)
        )"""
    )

    # HITL queues: created but empty on initial seed
    c.execute(
        """CREATE TABLE IF NOT EXISTS pending_questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT,
            intent_id INTEGER,
            status TEXT DEFAULT 'pending',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )"""
    )

    c.execute(
        """CREATE TABLE IF NOT EXISTS kb_staging_updates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            table_name TEXT,
            row_data TEXT,
            status TEXT DEFAULT 'pending',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )"""
    )

    conn.commit()


def main():
    parser = argparse.ArgumentParser(description="Build knowledge base from raw data")
    parser.add_argument("--items", required=True, help="Path toاقلاب (1).xlsx file")
    parser.add_argument("--faq", required=True, help="Path to FAQ (1).xlsx file")
    parser.add_argument("--out", required=True, help="Output SQLite database path")
    parser.add_argument(
        "--exclude-armed-forces",
        action="store_true",
        help="Exclude armed forces entries",
    )
    args = parser.parse_args()

    # Parse data files
    qalam_entries, glossary_terms = parse_qalam_file(args.items)
    faq_intents, faq_utterances = parse_faq_file(args.faq)

    # Exclude armed forces if requested
    if args.exclude_armed_forces:
        qalam_entries = [
            e
            for e in qalam_entries
            if "armed forces" not in (e["search_method"] or "").lower()
            and "mobil" not in (e["insurance_type"] or "").lower()
            and "مسلح" not in (e["search_method"] or "")
        ]
        faq_utterances = [u for u in faq_utterances if not u["is_armed_forces"]]
        faq_intents = [i for i in faq_intents if not i["is_armed_forces"]]

    # Create SQLite database
    if os.path.exists(args.out):
        os.remove(args.out)

    conn = sqlite3.connect(args.out)
    create_tables(conn)
    c = conn.cursor()

    # Insert kb_entries with explicit repair metadata (no silent guessing)
    for idx, entry in enumerate(qalam_entries, start=1):
        c.execute(
            """INSERT INTO kb_entries
                (insurance_type, search_method, codes, rahnama, source_file,
                 repair_flag, repair_reason,
                 original_insurance_type, original_search_method, original_codes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                entry["insurance_type"],
                entry["search_method"],
                entry["codes"],
                entry["rahnama"],
                entry["source_file"],
                1 if entry["repair_flag"] else 0,
                entry["repair_reason"],
                entry["original_columns"]["insurance_type"],
                entry["original_columns"]["search_method"],
                entry["original_columns"]["codes"],
            ),
        )

    # Insert glossary_terms
    for term in glossary_terms:
        c.execute(
            "INSERT INTO glossary_terms (term, source_file) VALUES (?, ?)",
            (term["term"], term["source_file"]),
        )

    # Insert faq_intents (one per answered parent FAQ row)
    for intent in faq_intents:
        c.execute(
            """INSERT INTO faq_intents
                (intent_id, question, agent_name, parent_answer,
                 is_armed_forces, source_row, parent_id)
               VALUES (?, ?, ?, ?, ?, ?, NULL)""",
            (
                intent["intent_id"],
                intent["question"],
                intent["agent_name"],
                intent["parent_answer"],
                1 if intent["is_armed_forces"] else 0,
                intent["source_row"],
            ),
        )

    # Insert faq_utterances (answerful rows are not paraphrases; answerless
    # rows are forward-filled and link to the parent intent)
    for utterance in faq_utterances:
        c.execute(
            """INSERT INTO faq_utterances
                (question, answer, agent_name, intent_id, is_paraphrase,
                 is_armed_forces, source_row, parent_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, NULL)""",
            (
                utterance["question"],
                utterance["answer"],
                utterance["agent_name"],
                utterance["intent_id"],
                1 if utterance["is_paraphrase"] else 0,
                1 if utterance["is_armed_forces"] else 0,
                utterance["source_row"],
            ),
        )

    # pending_questions and kb_staging_updates: intentionally empty on seed.

    conn.commit()

    # Print row counts
    counts = {}
    for table in [
        "kb_entries",
        "glossary_terms",
        "faq_intents",
        "faq_utterances",
        "pending_questions",
        "kb_staging_updates",
    ]:
        c.execute(f"SELECT COUNT(*) FROM {table}")
        counts[table] = c.fetchone()[0]
        print(f"{table}: {counts[table]}")

    # Report anomalies
    print("\n--- Data Anomalies ---")

    c.execute("SELECT COUNT(*) FROM kb_entries WHERE insurance_type IS NULL")
    empty_ins = c.fetchone()[0]
    print(f"  {empty_ins} kb_entries with NULL insurance_type (explicit, not guessed)")

    c.execute("SELECT COUNT(*) FROM kb_entries WHERE repair_flag = 1")
    repaired = c.fetchone()[0]
    print(f"  {repaired} kb_entries flagged as misaligned (repair metadata, not overwritten)")

    c.execute("SELECT COUNT(*) FROM kb_entries WHERE rahnama IS NULL")
    empty_rahnama = c.fetchone()[0]
    print(f"  {empty_rahnama} kb_entries with NULL rahnama")

    c.execute("SELECT COUNT(*) FROM kb_entries WHERE codes LIKE '%\\n%'")
    multi_codes = c.fetchone()[0]
    print(f"  {multi_codes} kb_entries with multi-line codes")

    c.execute("SELECT COUNT(*) FROM faq_utterances WHERE answer = ''")
    empty_answers = c.fetchone()[0]
    print(f"  {empty_answers} faq_utterances with empty answer (no parent found)")

    c.execute("SELECT COUNT(*) FROM faq_utterances WHERE agent_name IS NULL OR agent_name = ''")
    null_agent = c.fetchone()[0]
    print(f"  {null_agent} faq_utterances with NULL/empty agent_name")

    c.execute("SELECT COUNT(*) FROM faq_utterances WHERE is_paraphrase = 1")
    paraphrases = c.fetchone()[0]
    print(f"  {paraphrases} faq_utterances are paraphrases (forward-filled)")

    c.execute("SELECT COUNT(*) FROM faq_utterances WHERE is_armed_forces = 1")
    armed = c.fetchone()[0]
    print(f"  {armed} faq_utterances with armed_forces intent")

    c.execute("SELECT COUNT(*) FROM pending_questions")
    pending_count = c.fetchone()[0]
    print(f"  {pending_count} pending_questions (HITL queue, empty on seed)")

    c.execute("SELECT COUNT(*) FROM kb_staging_updates")
    staging_count = c.fetchone()[0]
    print(f"  {staging_count} kb_staging_updates (HITL queue, empty on seed)")

    if args.exclude_armed_forces:
        print("\n(Armed forces entries excluded per --exclude-armed-forces flag)")

    conn.close()


if __name__ == "__main__":
    main()