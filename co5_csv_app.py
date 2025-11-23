import os
import re
import gradio as gr
import pandas as pd
from dotenv import load_dotenv

# --- Load environment variables ---
load_dotenv()
APP_NAME = os.getenv("APP_NAME", "NTTA CSV Agent Console")
DEBUG = os.getenv("DEBUG", "False") == "True"

# --- Header normalization ---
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
    # Strip whitespace and normalize via aliases
    df.columns = [HEADER_ALIASES.get(str(c).strip().lower(), str(c).strip()) for c in df.columns]
    # Remove duplicate columns if present
    df = df.loc[:, ~df.columns.duplicated()]
    return df

# --- File loader ---
def load_file(file_path: str) -> pd.DataFrame:
    if not file_path or not os.path.exists(file_path):
        return pd.DataFrame(columns=["Error: File not found or not uploaded"])
    try:
        if file_path.endswith(".csv"):
            df = pd.read_csv(file_path)
        elif file_path.endswith(".xlsx"):
            try:
                df = pd.read_excel(file_path)
            except ImportError:
                return pd.DataFrame(columns=["Error: 'openpyxl' not installed. Run: pip install openpyxl"])
        else:
            return pd.DataFrame(columns=["Error: Unsupported file type. Use .csv or .xlsx"])
    except Exception as e:
        return pd.DataFrame(columns=[f"Error loading file: {str(e)}"])
    return normalize_headers(df)

# --- Sanitizers ---
def sanitize_amounts(df: pd.DataFrame) -> pd.DataFrame:
    if "Transaction Amount" in df.columns:
        df["Transaction Amount"] = pd.to_numeric(df["Transaction Amount"], errors="coerce").fillna(0.0)
    for col in ["Balance Before", "Balance After"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def sanitize_dates(df: pd.DataFrame) -> pd.DataFrame:
    if "Transaction Date/Time" in df.columns:
        df["Transaction Date/Time"] = pd.to_datetime(df["Transaction Date/Time"], errors="coerce")
    return df

def has_error_df(df: pd.DataFrame) -> bool:
    return (df.shape[1] == 1) and (df.columns[0].startswith("Error"))

# --- Agent 1: Parse and Preview ---
def parse_transactions(file_path: str) -> pd.DataFrame:
    return load_file(file_path)

# --- Agent 2: Calculate Totals ---
def calculate_totals(file_path: str) -> pd.DataFrame:
    df = load_file(file_path)
    if df.empty or has_error_df(df):
        return pd.DataFrame(columns=["DFW Unit ID", "Abs Amount", "Note"]).assign(Note="No data")
    df = sanitize_amounts(df)
    if "Transaction Amount" not in df.columns:
        return pd.DataFrame(columns=["DFW Unit ID", "Abs Amount", "Note"]).assign(Note="Missing 'Transaction Amount'")
    if "DFW Unit ID" not in df.columns:
        return pd.DataFrame(columns=["DFW Unit ID", "Abs Amount", "Note"]).assign(Note="Missing 'DFW Unit ID'")
    df["Abs Amount"] = df["Transaction Amount"].abs()
    totals = df.groupby("DFW Unit ID", dropna=False)["Abs Amount"].sum().reset_index()
    return totals

# --- Agent 3: Generate Summary ---
def generate_summary(file_path: str) -> str:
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
    tolls = df[df.get("Transaction Type", pd.Series(dtype=str)) == "TOLL"]
    parking = df[df.get("Transaction Type", pd.Series(dtype=str)) == "PARKING"]

    top_unit = "N/A"
    if "DFW Unit ID" in df.columns and not df["DFW Unit ID"].dropna().empty:
        try:
            top_unit = df["DFW Unit ID"].mode(dropna=True)[0]
        except Exception:
            top_unit = "N/A"

    lines = [
        f"Date range: {start} to {end}",
        f"Total transactions: {len(df)}",
        f"Total amount: ${total:.2f}",
        f"Tolls: {len(tolls)} | Parking: {len(parking)}",
        f"Top DFW Unit ID: {top_unit}",
    ]
    return "\n".join(lines)

# --- Agent 4: Query Transactions ---
def query_transactions(file_path: str, start_date: str, end_date: str,
                       plate: str, tx_type: str, unit_id: str, location_keyword: str):
    df = load_file(file_path)
    if df.empty or has_error_df(df):
        return pd.DataFrame(columns=["Note"]), {"error": "No transactions parsed"}
    df = sanitize_amounts(df)
    df = sanitize_dates(df)

    missing = [c for c in ["Transaction Amount", "Transaction Date/Time"] if c not in df.columns]
    if missing:
        note = f"Expected columns missing: {', '.join(missing)}"
        return pd.DataFrame(columns=["Note"]).assign(Note=note), {"error": note}

    df = df.dropna(subset=["Transaction Date/Time"])

    # Filters optional
    if start_date:
        try:
            df = df[df["Transaction Date/Time"] >= pd.to_datetime(start_date)]
        except Exception:
            pass
    if end_date:
        try:
            df = df[df["Transaction Date/Time"] <= pd.to_datetime(end_date)]
        except Exception:
            pass
    if plate and ("Plate" in df.columns):
        df = df[df["Plate"].str.contains(plate, case=False, na=False)]
    if tx_type and ("Transaction Type" in df.columns):
        df = df[df["Transaction Type"] == tx_type]
    if unit_id and ("DFW Unit ID" in df.columns):
        df = df[df["DFW Unit ID"] == unit_id]
    if location_keyword and ("Location" in df.columns):
        df = df[df["Location"].str.contains(location_keyword, case=False, na=False)]

    df["Abs Amount"] = df["Transaction Amount"].abs()
    summary = {
        "Total Transactions": int(len(df)),
        "Total Amount": float(df["Abs Amount"].sum()),
    }
    return df, summary

# --- Agent 5: Natural Language Query (fuzzy, resilient) ---
def answer_question(file_path: str, question: str) -> str:
    df = load_file(file_path)
    if df.empty or has_error_df(df):
        return "No transactions found or file not uploaded."
    df = sanitize_amounts(df)
    df = sanitize_dates(df)

    q = (question or "").strip()
    if not q:
        return "Ask a question like: 'Total for F213', 'Average for F350', or 'List parking for plate VTP7031'."

    filtered = df.copy()
    details = []

    # Fuzzy match unit ID by substring against known units
    if "DFW Unit ID" in df.columns:
        known_units = [str(u) for u in df["DFW Unit ID"].dropna().unique()]
        # Check direct mention like "F213" or partials
        lowered_q = q.lower()
        matched_unit = None
        for unit in known_units:
            if unit and unit.lower() in lowered_q:
                matched_unit = unit
                break
        if not matched_unit:
            # Regex like F123
            regex_match = re.search(r"\bF\d{3}\b", q.upper())
            if regex_match:
                candidate = regex_match.group(0)
                if candidate in known_units:
                    matched_unit = candidate
        if matched_unit:
            filtered = filtered[filtered["DFW Unit ID"] == matched_unit]
            details.append(f"DFW Unit ID={matched_unit}")

    # Regex match plate (loose heuristic)
    plate_match = re.search(r"\b[A-Z0-9]{5,8}\b", q.upper())
    if plate_match and "Plate" in df.columns:
        plate = plate_match.group(0)
        filtered = filtered[filtered["Plate"].str.contains(plate, case=False, na=False)]
        details.append(f"Plate~{plate}")

    # Transaction type inference
    if "toll" in q.lower() and "Transaction Type" in df.columns:
        filtered = filtered[filtered["Transaction Type"] == "TOLL"]
        details.append("Type=TOLL")
    elif "parking" in q.lower() and "Transaction Type" in df.columns:
        filtered = filtered[filtered["Transaction Type"] == "PARKING"]
        details.append("Type=PARKING")

    # Simple date phrases (optional future extension)
    # Example: "last month", "october 2023" could be parsed here.

    if filtered.empty or "Transaction Amount" not in filtered.columns:
        return "No matching transactions found for your question."

    total = float(filtered["Transaction Amount"].abs().sum())
    avg = float(filtered["Transaction Amount"].abs().mean()) if len(filtered) > 0 else 0.0

    # Intent: average
    if any(word in q.lower() for word in ["average", "avg", "mean"]):
        return f"Average amount{(' (' + ', '.join(details) + ')') if details else ''}: ${avg:.2f} over {len(filtered)} transactions."

    # Intent: list
    if any(word in q.lower() for word in ["list", "show", "display"]):
        cols = [c for c in ["Transaction Date/Time", "DFW Unit ID", "Plate", "Transaction Type", "Transaction Amount", "Location"] if c in filtered.columns]
        preview = filtered[cols].head(20)
        return f"Showing up to 20 matching transactions{(' (' + ', '.join(details) + ')') if details else ''}:\n\n{preview.to_string(index=False)}"

    # Default: total
    return f"Total amount{(' (' + ', '.join(details) + ')') if details else ''}: ${total:.2f} over {len(filtered)} transactions."

# --- Gradio UI ---
with gr.Blocks(title=APP_NAME) as demo:
    gr.Markdown(f"# {APP_NAME}")
    uploaded_file = gr.State()

    # Upload
    with gr.Row():
        file_input = gr.File(label="Upload NTTA CSV or Excel", type="filepath")
        file_input.change(lambda f: f, inputs=file_input, outputs=uploaded_file)

    # Agent 1
    with gr.Tab("Agent 1: Parse Transactions"):
        parse_btn = gr.Button("Parse and Preview")
        df_output = gr.Dataframe(interactive=False)
        parse_btn.click(parse_transactions, inputs=uploaded_file, outputs=df_output)

    # Agent 2
    with gr.Tab("Agent 2: Calculate Totals"):
        calc_btn = gr.Button("Calculate Totals")
        totals_output = gr.Dataframe(interactive=False)
        calc_btn.click(calculate_totals, inputs=uploaded_file, outputs=totals_output)

    # Agent 3
    with gr.Tab("Agent 3: Generate Summary"):
        summary_btn = gr.Button("Generate Summary")
        summary_output = gr.Textbox(lines=8)
        summary_btn.click(generate_summary, inputs=uploaded_file, outputs=summary_output)

    # Agent 4
    with gr.Tab("Agent 4: Query Transactions"):
        with gr.Row():
            start_date = gr.Textbox(label="Start Date (YYYY-MM-DD)")
            end_date = gr.Textbox(label="End Date (YYYY-MM-DD)")
        with gr.Row():
            plate = gr.Textbox(label="Plate (optional)")
            tx_type = gr.Dropdown(choices=["", "TOLL", "PARKING", "WITHDRL"], label="Transaction Type", value="")
        with gr.Row():
            unit_id = gr.Textbox(label="DFW Unit ID (optional)")
            location_keyword = gr.Textbox(label="Location contains (optional)")
        query_btn = gr.Button("Run Query")
        query_results = gr.Dataframe(interactive=False)
        query_summary = gr.JSON()
        query_btn.click(
            query_transactions,
            inputs=[uploaded_file, start_date, end_date, plate, tx_type, unit_id, location_keyword],
            outputs=[query_results, query_summary]
        )

    # Agent 5
    with gr.Tab("Agent 5: Ask a question"):
        nlq_input = gr.Textbox(
            label="Ask anything (e.g., 'Total for F213', 'Average for F350', 'List parking for plate VTP7031')",
            lines=2
        )
        nlq_btn = gr.Button("Answer")
        nlq_output = gr.Textbox(label="Answer", lines=8)
        nlq_btn.click(answer_question, inputs=[uploaded_file, nlq_input], outputs=nlq_output)

if __name__ == "__main__":
    demo.launch(debug=DEBUG)