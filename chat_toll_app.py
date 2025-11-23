import os
import re
from typing import Tuple, Dict, Any

import gradio as gr
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

# =========================================================
# 🔐 Environment & App Settings
# =========================================================

load_dotenv()

APP_NAME = os.getenv("APP_NAME", "NTTA CSV Agent Console")
DEBUG = os.getenv("DEBUG", "False") == "True"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# =========================================================
# 🧾 Header Normalization
# =========================================================

HEADER_ALIASES = {
    # Dates
    "dt": "Transaction Date/Time",
    "date": "Transaction Date/Time",
    "posted date": "Transaction Date/Time",
    "posted date/time": "Transaction Date/Time",
    "value date": "Transaction Date/Time",
    "transaction date": "Transaction Date/Time",
    "transaction date/time": "Transaction Date/Time",
    "transaction datetime": "Transaction Date/Time",

    # Units / IDs
    "dfv unit id": "DFW Unit ID",
    "dnw unit id": "DFW Unit ID",
    "dfw unit id": "DFW Unit ID",
    "dal unit id": "DAL Unit ID",
    "tolltag id": "TollTag ID",

    # Amounts and balances
    "amount": "Transaction Amount",
    "transaction amount": "Transaction Amount",
    "balance before": "Balance Before",
    "balance after": "Balance After",

    # Types and descriptors
    "transaction type": "Transaction Type",
    "transaction desc": "Transaction Description",
    "transaction description": "Transaction Description",

    # Other fields
    "plate": "Plate",
    "location": "Location",
    "city": "City",
    "state": "State",
    "zip": "Zip",
    "rate": "Rate",
    "unit": "Unit",
    "dn": "DN",
    "transaction id": "Transaction ID",
    "transaction cmt": "Transaction Cmt",
    "transaction comp": "Transaction Comp",
}


def normalize_headers(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column headers using HEADER_ALIASES and remove duplicates."""
    df.columns = [HEADER_ALIASES.get(str(c).strip().lower(), str(c).strip()) for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    return df


# =========================================================
# 📁 File Loading & Sanitizers
# =========================================================

def load_file(file_path: str) -> pd.DataFrame:
    """
    Load CSV or Excel file into a DataFrame with normalized headers.
    Returns an error DataFrame (single 'Error: ...' column) on failure.
    """
    if not file_path or not isinstance(file_path, str) or not os.path.exists(file_path):
        return pd.DataFrame(columns=["Error: File not found or not uploaded"])

    try:
        lower = file_path.lower()
        if lower.endswith(".csv"):
            df = pd.read_csv(file_path)
        elif lower.endswith((".xlsx", ".xls")):
            try:
                df = pd.read_excel(file_path)
            except ImportError:
                return pd.DataFrame(columns=["Error: 'openpyxl' not installed. Run: pip install openpyxl"])
        else:
            return pd.DataFrame(columns=["Error: Unsupported file type. Use .csv or .xlsx"])
    except Exception as e:
        return pd.DataFrame(columns=[f"Error loading file: {str(e)}"])

    return normalize_headers(df)


def sanitize_amounts(df: pd.DataFrame) -> pd.DataFrame:
    """Convert amount and balance columns to numeric."""
    if "Transaction Amount" in df.columns:
        df["Transaction Amount"] = pd.to_numeric(df["Transaction Amount"], errors="coerce").fillna(0.0)

    for col in ["Balance Before", "Balance After"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def sanitize_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert transaction date column to datetime."""
    if "Transaction Date/Time" in df.columns:
        df["Transaction Date/Time"] = pd.to_datetime(df["Transaction Date/Time"], errors="coerce")
    return df


def has_error_df(df: pd.DataFrame) -> bool:
    """Check if a DataFrame represents an error (single column starting with 'Error')."""
    return (df.shape[1] == 1) and (df.columns[0].startswith("Error"))


# =========================================================
# 🤖 Agent 1: Parse & Preview
# =========================================================

def parse_transactions(file_path: str) -> pd.DataFrame:
    """Just load and normalize the file, return DataFrame or error DataFrame."""
    return load_file(file_path)


# =========================================================
# 🤖 Agent 2: Calculate Totals by DFW Unit
# =========================================================

def calculate_totals(file_path: str) -> pd.DataFrame:
    """Group transactions by DFW Unit ID and sum absolute transaction amounts."""
    df = load_file(file_path)
    if df.empty or has_error_df(df):
        return pd.DataFrame(columns=["DFW Unit ID", "Abs Amount", "Note"]).assign(Note="No data")

    df = sanitize_amounts(df)

    if "Transaction Amount" not in df.columns:
        return pd.DataFrame(columns=["DFW Unit ID", "Abs Amount", "Note"]).assign(
            Note="Missing 'Transaction Amount'"
        )

    if "DFW Unit ID" not in df.columns:
        return pd.DataFrame(columns=["DFW Unit ID", "Abs Amount", "Note"]).assign(
            Note="Missing 'DFW Unit ID'"
        )

    df["Abs Amount"] = df["Transaction Amount"].abs()
    totals = df.groupby("DFW Unit ID", dropna=False)["Abs Amount"].sum().reset_index()
    return totals


# =========================================================
# 🤖 Agent 3: Deterministic Summary
# =========================================================

def generate_summary(file_path: str) -> str:
    """
    Produce a concise deterministic summary of the file:
    date range, total transactions, total amount, counts by type, top DFW Unit.
    """
    df = load_file(file_path)
    if df.empty or has_error_df(df):
        return "No transactions found or file not uploaded."

    df = sanitize_amounts(df)
    df = sanitize_dates(df)

    missing = []
    for col in ["Transaction Amount", "Transaction Date/Time"]:
        if col not in df.columns:
            missing.append(col)
        elif df[col].dropna().empty:
            missing.append(f"{col} (empty)")
    if missing:
        return f"Expected columns missing or empty: {', '.join(missing)}"

    df = df.dropna(subset=["Transaction Date/Time"])
    if df.empty:
        return "No valid transaction timestamps detected."

    start = df["Transaction Date/Time"].min().date()
    end = df["Transaction Date/Time"].max().date()
    total = float(df["Transaction Amount"].abs().sum())

    tx_col = "Transaction Type"
    tolls = (
        df[df.get(tx_col, pd.Series(dtype=str)).str.upper() == "TOLL"]
        if tx_col in df.columns
        else pd.DataFrame()
    )
    parking = (
        df[df.get(tx_col, pd.Series(dtype=str)).str.upper() == "PARKING"]
        if tx_col in df.columns
        else pd.DataFrame()
    )

    top_unit = "N/A"
    if "DFW Unit ID" in df.columns and not df["DFW Unit ID"].dropna().empty:
        try:
            top_unit = df["DFW Unit ID"].mode(dropna=True)[0]
        except Exception:
            top_unit = "N/A"

    lines = [
        f"Date range: {start} to {end}",
        f"Total transactions: {len(df)}",
        f"Total amount (absolute): ${total:.2f}",
        f"Tolls: {len(tolls)} | Parking: {len(parking)}",
        f"Top DFW Unit ID by frequency: {top_unit}",
    ]
    return "\n".join(lines)


# =========================================================
# 🤖 Agent 4: Structured Query (Filters)
# =========================================================

def query_transactions(
    file_path: str,
    start_date: str,
    end_date: str,
    plate: str,
    tx_type: str,
    unit_id: str,
    location_keyword: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Filter transactions by date range, plate, transaction type, unit, and location.
    Returns filtered DataFrame + numeric summary.
    """
    df = load_file(file_path)
    if df.empty or has_error_df(df):
        return pd.DataFrame(columns=["Note"]).assign(Note="No transactions parsed"), {
            "error": "No transactions parsed"
        }

    df = sanitize_amounts(df)
    df = sanitize_dates(df)

    missing = [c for c in ["Transaction Amount", "Transaction Date/Time"] if c not in df.columns]
    if missing:
        note = f"Expected columns missing: {', '.join(missing)}"
        return pd.DataFrame(columns=["Note"]).assign(Note=note), {"error": note}

    df = df.dropna(subset=["Transaction Date/Time"])

    # --- Date filters (by DATE only, ignoring time) ---
    date_series = df["Transaction Date/Time"].dt.date

    if start_date:
        try:
            start_d = pd.to_datetime(start_date).date()
            df = df[date_series >= start_d]
            date_series = df["Transaction Date/Time"].dt.date
        except Exception:
            pass

    if end_date:
        try:
            end_d = pd.to_datetime(end_date).date()
            df = df[date_series <= end_d]
            date_series = df["Transaction Date/Time"].dt.date
        except Exception:
            pass

    # Plate filter
    if plate and ("Plate" in df.columns):
        df = df[df["Plate"].str.contains(plate, case=False, na=False)]

    # Transaction type filter
    if tx_type and ("Transaction Type" in df.columns):
        df = df[df["Transaction Type"].str.upper() == tx_type.upper()]

    # Unit filter
    if unit_id and ("DFW Unit ID" in df.columns):
        df = df[df["DFW Unit ID"].astype(str) == str(unit_id)]

    # Location keyword filter
    if location_keyword and ("Location" in df.columns):
        df = df[df["Location"].str.contains(location_keyword, case=False, na=False)]

    if df.empty:
        return pd.DataFrame(columns=["Note"]).assign(Note="No matching transactions found"), {
            "Total Transactions": 0,
            "Total Amount": 0.0,
        }

    df["Abs Amount"] = df["Transaction Amount"].abs()
    summary = {
        "Total Transactions": int(len(df)),
        "Total Amount": float(df["Abs Amount"].sum()),
    }
    return df, summary


# =========================================================
# 🔍 Helper: Fuzzy Filtering for NL Questions
# =========================================================

def filter_transactions_for_question(df: pd.DataFrame, question: str) -> Tuple[pd.DataFrame, str]:
    """
    Use fuzzy rules to select a subset for a natural language question.
    Returns (filtered_df, human_details_string).
    """
    q = (question or "").strip()
    if not q:
        return pd.DataFrame(), "No question provided."

    q_lower = q.lower()
    filtered = df.copy()
    details = []

    # Fuzzy match unit ID by substring against known units
    if "DFW Unit ID" in df.columns:
        known_units = [str(u) for u in df["DFW Unit ID"].dropna().unique()]
        matched_unit = None

        for unit in known_units:
            if unit and unit.lower() in q_lower:
                matched_unit = unit
                break

        # Regex pattern: F + 1–4 digits
        if not matched_unit:
            regex_match = re.search(r"\bF\d{1,4}\b", q.upper())
            if regex_match:
                candidate = regex_match.group(0)
                if candidate in known_units:
                    matched_unit = candidate

        if matched_unit:
            filtered = filtered[filtered["DFW Unit ID"] == matched_unit]
            details.append(f"DFW Unit ID={matched_unit}")

    # Plate heuristic: ONLY if the question actually mentions "plate"
    if "plate" in q_lower and "Plate" in df.columns:
        plate_match = re.search(r"\b[A-Z0-9]{5,8}\b", q.upper())
        if plate_match:
            plate_candidate = plate_match.group(0)
            filtered = filtered[filtered["Plate"].str.contains(plate_candidate, case=False, na=False)]
            details.append(f"Plate~{plate_candidate}")

    # Transaction type inference
    if "Transaction Type" in df.columns:
        col = df["Transaction Type"].str.upper()
        if "toll" in q_lower:
            filtered = filtered[col == "TOLL"]
            details.append("Type=TOLL")
        elif "parking" in q_lower:
            filtered = filtered[col == "PARKING"]
            details.append("Type=PARKING")
        elif "withdrl" in q_lower or "withdraw" in q_lower:
            filtered = filtered[col == "WITHDRL"]
            details.append("Type=WITHDRL")

    return filtered, ", ".join(details) if details else ""


# =========================================================
# 🤖 Agent 5: Independent, Deterministic Q&A (+optional LLM text)
# =========================================================

def answer_question(file_path: str, question: str) -> str:
    """
    Agent 5:
    - Loads & sanitizes the file independently (no reliance on Agent 2).
    - Uses fuzzy rules to select matching transactions.
    - For ANY question involving totals/averages/counts, computes the answer
      deterministically in Python using absolute values.
    - Only uses the LLM (if configured) for *explanatory* questions that do NOT
      involve money calculations.
    """
    df = load_file(file_path)
    if df.empty or has_error_df(df):
        return "No transactions found or file not uploaded."

    df = sanitize_amounts(df)
    df = sanitize_dates(df)

    if "Transaction Amount" not in df.columns:
        return "This file does not contain a 'Transaction Amount' column."

    q = (question or "").strip()
    q_lower = q.lower()
    if not q:
        return (
            "Please ask a question. Examples:\n"
            "- Total for F200\n"
            "- Average parking amount for F350\n"
            "- List tolls for plate VTP7031 in November\n"
            "- Which DFW unit has the highest total amount?"
        )

    # Deterministic shortcuts (structure questions) -------------------------
    # Distinct DFW units
    if "dfw unit id" in q_lower and any(w in q_lower for w in ["what", "which", "list", "show", "see"]):
        if "DFW Unit ID" not in df.columns:
            return "This file has no 'DFW Unit ID' column."
        units = sorted({str(u) for u in df["DFW Unit ID"].dropna().unique()})
        if not units:
            return "There are no non-empty DFW Unit ID values in this file."
        return "Distinct DFW Unit IDs found: " + ", ".join(units)

    # Distinct plates
    if "plate" in q_lower and any(w in q_lower for w in ["what", "which", "list", "show", "see"]):
        if "Plate" not in df.columns:
            return "This file has no 'Plate' column."
        plates = sorted({str(p) for p in df["Plate"].dropna().unique()})
        if not plates:
            return "There are no non-empty plate values in this file."
        return "Distinct plates found: " + ", ".join(plates)

    # Filter for question
    filtered, details = filter_transactions_for_question(df, q)
    if filtered.empty:
        if details:
            return f"I couldn't find any matching transactions. Filters used: {details}"
        return "I couldn't find any matching transactions for your question."

    # Use absolute amounts for all money math (same convention as Agent 2)
    filtered = filtered.copy()
    filtered["Abs Amount"] = filtered["Transaction Amount"].abs()
    total_abs = float(filtered["Abs Amount"].sum())
    avg_abs = float(filtered["Abs Amount"].mean()) if len(filtered) > 0 else 0.0
    count = int(len(filtered))
    details_text = f" ({details})" if details else ""

    # Keywords that mean "numeric, deterministic answer only"
    money_words = ["total", "sum", "how much", "amount", "average", "avg", "mean", "count", "number of"]

    if any(w in q_lower for w in money_words):
        # Pure deterministic answer; no LLM at all
        if any(w in q_lower for w in ["average", "avg", "mean"]):
            return (
                f"Average absolute amount{details_text}: "
                f"${avg_abs:.2f} over {count} transaction(s)."
            )

        if "count" in q_lower or "number of" in q_lower:
            return f"Number of matching transactions{details_text}: {count}."

        # Default numeric: total
        return (
            f"Total absolute amount{details_text}: "
            f"${total_abs:.2f} over {count} transaction(s)."
        )

    # Listing-style queries (show rows)
    if any(w in q_lower for w in ["list", "show", "display"]):
        cols = [
            c for c in [
                "Transaction Date/Time",
                "DFW Unit ID",
                "Plate",
                "Transaction Type",
                "Transaction Amount",
                "Location",
            ]
            if c in filtered.columns
        ]
        preview = filtered[cols].head(50)  # cap for readability
        return (
            f"Showing up to 50 matching transactions{details_text}:\n\n"
            f"{preview.to_string(index=False)}"
        )

    # At this point: no explicit money words, not a simple list → optional LLM
    if client is None or not OPENAI_API_KEY:
        # Fallback: simple deterministic explanation
        return (
            f"I found {count} matching transactions{details_text} with a total absolute "
            f"amount of ${total_abs:.2f} (average ${avg_abs:.2f}). "
            "LLM is not configured, so I can only provide this numeric summary."
        )

    # LLM used ONLY for narrative / explanation, not for math
    system_message = (
        "You are a precise financial data analyst for toll transactions. "
        "You are given a user question, numeric statistics, and a CSV of matching transactions. "
        "The numeric stats (totals, averages, counts) are ALREADY CORRECT and must not be changed. "
        "Use them as-is and provide a short explanation or insight. Do not invent new numbers."
    )

    preview_csv = filtered.head(100).to_csv(index=False)

    user_message = (
        f"User question:\n{q}\n\n"
        f"Numeric stats for the matching rows (DO NOT CHANGE THESE):\n"
        f"- Number of matching transactions: {count}\n"
        f"- Total absolute amount: {total_abs:.2f}\n"
        f"- Average absolute amount: {avg_abs:.2f}\n"
        f"- Filters description: {details or 'no special filters'}\n\n"
        "Sample of matching rows (up to 100):\n"
        f"{preview_csv}\n\n"
        "Based on these stats and rows, explain or answer the question in 2–6 sentences, "
        "without changing any numeric values."
    )

    try:
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return (
            f"(LLM error: {e})\n\n"
            f"Fallback answer:\n"
            f"I found {count} matching transactions{details_text} with a total absolute "
            f"amount of ${total_abs:.2f} (average ${avg_abs:.2f})."
        )


# =========================================================
# 🖥️ Gradio UI
# =========================================================

with gr.Blocks(title=APP_NAME) as demo:
    gr.Markdown(f"# {APP_NAME}")
    gr.Markdown(
        "Upload an NTTA-style CSV or Excel file and use the agents below to explore, summarize, "
        "filter, and ask natural language questions about your transactions."
    )

    uploaded_file = gr.State()

    # File Upload
    with gr.Row():
        file_input = gr.File(label="Upload NTTA CSV or Excel", type="filepath")
        file_input.change(lambda f: f if f else "", inputs=file_input, outputs=uploaded_file)

    # Agent 1: Parse & Preview
    with gr.Tab("Agent 1: Parse Transactions"):
        parse_btn = gr.Button("Parse and Preview")
        df_output = gr.Dataframe(interactive=False, wrap=True)
        parse_btn.click(parse_transactions, inputs=uploaded_file, outputs=df_output)

    # Agent 2: Totals by DFW Unit
    with gr.Tab("Agent 2: Calculate Totals (DFW Unit)"):
        calc_btn = gr.Button("Calculate Totals")
        totals_output = gr.Dataframe(interactive=False, wrap=True)
        calc_btn.click(calculate_totals, inputs=uploaded_file, outputs=totals_output)

    # Agent 3: Deterministic Summary
    with gr.Tab("Agent 3: Generate Summary"):
        summary_btn = gr.Button("Generate Summary")
        summary_output = gr.Textbox(lines=8, label="Summary")
        summary_btn.click(generate_summary, inputs=uploaded_file, outputs=summary_output)

    # Agent 4: Structured Query
    with gr.Tab("Agent 4: Query Transactions (Filters)"):
        with gr.Row():
            start_date = gr.Textbox(label="Start Date (YYYY-MM-DD)", placeholder="Optional")
            end_date = gr.Textbox(label="End Date (YYYY-MM-DD)", placeholder="Optional")
        with gr.Row():
            plate = gr.Textbox(label="Plate (optional)")
            tx_type = gr.Dropdown(
                choices=["", "TOLL", "PARKING", "WITHDRL"],
                label="Transaction Type",
                value=""
            )
        with gr.Row():
            unit_id = gr.Textbox(label="DFW Unit ID (optional)")
            location_keyword = gr.Textbox(label="Location contains (optional)")
        query_btn = gr.Button("Run Query")
        query_results = gr.Dataframe(interactive=False, wrap=True, label="Matching Transactions")
        query_summary = gr.JSON(label="Summary (numeric)")
        query_btn.click(
            query_transactions,
            inputs=[uploaded_file, start_date, end_date, plate, tx_type, unit_id, location_keyword],
            outputs=[query_results, query_summary]
        )

    # Agent 5: Independent money-safe NLQ
    with gr.Tab("Agent 5: Ask a Question (LLM Agent)"):
        nlq_input = gr.Textbox(
            label="Ask anything about the transactions",
            lines=3,
            placeholder="Examples:\n- Total for F200\n- Average parking amount for F350\n- List tolls for plate VTP7031\n- Which unit seems most active?"
        )
        nlq_btn = gr.Button("Answer with LLM")
        nlq_output = gr.Textbox(label="Answer", lines=10)
        nlq_btn.click(answer_question, inputs=[uploaded_file, nlq_input], outputs=nlq_output)

if __name__ == "__main__":
    demo.launch(debug=DEBUG)
