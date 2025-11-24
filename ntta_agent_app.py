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
MAX_ROWS_FOR_LLM = int(os.getenv("MAX_ROWS_FOR_LLM", "150"))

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
    df.columns = [HEADER_ALIASES.get(str(c).strip().lower(), str(c).strip()) for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    return df

# =========================================================
# 📁 File Loading (CSV, Excel, PDF)
# =========================================================

def load_file(file_path: str) -> pd.DataFrame:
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
                return pd.DataFrame(columns=["Error: Install openpyxl: pip install openpyxl"])

        elif lower.endswith(".pdf"):
            try:
                import pdfplumber
            except ImportError:
                return pd.DataFrame(columns=["Error: Install pdfplumber: pip install pdfplumber"])

            tables = []
            try:
                with pdfplumber.open(file_path) as pdf:
                    for pg in pdf.pages:
                        for t in pg.extract_tables():
                            if not t:
                                continue
                            header, *rows = t
                            if header and rows:
                                tables.append(pd.DataFrame(rows, columns=header))

                if not tables:
                    return pd.DataFrame(columns=["Error: No readable tables found in PDF"])
                df = pd.concat(tables, ignore_index=True)
            except Exception as e:
                return pd.DataFrame(columns=[f"Error loading PDF: {str(e)}"])

        else:
            return pd.DataFrame(columns=["Error: Unsupported file type (.csv/.xlsx/.xls/.pdf only)"])

    except Exception as e:
        return pd.DataFrame(columns=[f"Error loading file: {str(e)}"])

    return normalize_headers(df)

# =========================================================
# 🧼 Sanitizers
# =========================================================

def sanitize_amounts(df: pd.DataFrame) -> pd.DataFrame:
    if "Transaction Amount" in df.columns:
        df["Transaction Amount"] = pd.to_numeric(df["Transaction Amount"], errors="coerce").fillna(0)
    for col in ["Balance Before", "Balance After"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def sanitize_dates(df: pd.DataFrame) -> pd.DataFrame:
    if "Transaction Date/Time" in df.columns:
        df["Transaction Date/Time"] = pd.to_datetime(df["Transaction Date/Time"], errors="coerce")
    return df


def has_error_df(df: pd.DataFrame) -> bool:
    return df.shape[1] == 1 and df.columns[0].startswith("Error")

# =========================================================
# 🤖 Agent 1: Parse
# =========================================================

def parse_transactions(file_path: str) -> pd.DataFrame:
    return load_file(file_path)

# =========================================================
# 🤖 Agent 2: Totals by DFW Unit
# =========================================================

def calculate_totals(file_path: str) -> pd.DataFrame:
    df = load_file(file_path)
    if df.empty or has_error_df(df):
        return pd.DataFrame(columns=["DFW Unit ID", "Abs Amount", "Note"]).assign(Note="No data")

    df = sanitize_amounts(df)

    if "Transaction Amount" not in df.columns:
        return pd.DataFrame(columns=["DFW Unit ID", "Abs Amount"]).assign(Note="Missing Transaction Amount")
    if "DFW Unit ID" not in df.columns:
        return pd.DataFrame(columns=["DFW Unit ID", "Abs Amount"]).assign(Note="Missing DFW Unit ID")

    df["Abs Amount"] = df["Transaction Amount"].abs()
    return df.groupby("DFW Unit ID", dropna=False)["Abs Amount"].sum().reset_index()

# =========================================================
# 🤖 Agent 3: Summary
# =========================================================

def generate_summary(file_path: str) -> str:
    df = load_file(file_path)

    if df.empty or has_error_df(df):
        return "No transactions found or file not uploaded."

    df = sanitize_amounts(df)
    df = sanitize_dates(df)

    required = ["Transaction Amount", "Transaction Date/Time"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        return f"Missing required columns: {', '.join(missing)}"

    df = df.dropna(subset=["Transaction Date/Time"])

    if df.empty:
        return "No valid transaction timestamps available."

    start = df["Transaction Date/Time"].min().date()
    end = df["Transaction Date/Time"].max().date()
    total = float(df["Transaction Amount"].abs().sum())

    tx_type_col = "Transaction Type"
    tolls = len(df[df.get(tx_type_col, "").astype(str).str.upper() == "TOLL"])
    parking = len(df[df.get(tx_type_col, "").astype(str).str.upper() == "PARKING"])

    top_unit = (
        df["DFW Unit ID"].mode()[0]
        if "DFW Unit ID" in df.columns and df["DFW Unit ID"].dropna().any()
        else "N/A"
    )

    return (
        f"Date Range: {start} → {end}\n"
        f"Total Transactions: {len(df)}\n"
        f"Total Amount (absolute): ${total:.2f}\n"
        f"Tolls: {tolls} | Parking: {parking}\n"
        f"Most Active DFW Unit: {top_unit}"
    )

# =========================================================
# 🤖 Agent 4: Structured Query
# =========================================================

def query_transactions(file_path, start_date, end_date, plate, tx_type, unit_id, location):
    df = load_file(file_path)
    if df.empty or has_error_df(df):
        return pd.DataFrame(columns=["Note"]).assign(Note="No transactions parsed"), {
            "Total Transactions": 0, "Total Amount": 0
        }

    df = sanitize_amounts(df)
    df = sanitize_dates(df)

    if "Transaction Amount" not in df.columns or "Transaction Date/Time" not in df.columns:
        return pd.DataFrame(columns=["Note"]).assign(Note="Required columns missing"), {}

    df = df.dropna(subset=["Transaction Date/Time"])

    # Filters
    if start_date:
        try:
            df = df[df["Transaction Date/Time"] >= pd.to_datetime(start_date)]
        except:
            pass

    if end_date:
        try:
            df = df[df["Transaction Date/Time"] <= pd.to_datetime(end_date)]
        except:
            pass

    if plate and "Plate" in df.columns:
        df = df[df["Plate"].str.contains(plate, case=False, na=False)]

    if tx_type and "Transaction Type" in df.columns:
        df = df[df["Transaction Type"].str.upper() == tx_type.upper()]

    if unit_id and "DFW Unit ID" in df.columns:
        df = df[df["DFW Unit ID"].astype(str) == str(unit_id)]

    if location and "Location" in df.columns:
        df = df[df["Location"].str.contains(location, case=False, na=False)]

    if df.empty:
        return pd.DataFrame(columns=["Note"]).assign(Note="No matching transactions"), {
            "Total Transactions": 0, "Total Amount": 0
        }

    df["Abs Amount"] = df["Transaction Amount"].abs()

    summary = {
        "Total Transactions": int(len(df)),
        "Total Amount": float(df["Abs Amount"].sum()),
    }

    return df, summary

# =========================================================
# 🤖 Agent 5: LLM Q&A
# =========================================================

def filter_for_question(df: pd.DataFrame, question: str):
    q = question.lower()
    filtered = df.copy()
    details = []

    # fuzzy unit ID
    if "DFW Unit ID" in df.columns:
        for u in df["DFW Unit ID"].dropna().unique():
            if str(u).lower() in q:
                filtered = filtered[filtered["DFW Unit ID"] == u]
                details.append(f"Unit={u}")
                break

    # plate
    if "Plate" in df.columns:
        match = re.search(r"[A-Z0-9]{5,8}", q.upper())
        if match:
            plate = match.group()
            filtered = filtered[filtered["Plate"].str.contains(plate, case=False, na=False)]
            details.append(f"Plate~{plate}")

    # transaction type
    if "Transaction Type" in df.columns:
        if "toll" in q:
            filtered = filtered[filtered["Transaction Type"].str.upper() == "TOLL"]
            details.append("Type=TOLL")
        if "parking" in q:
            filtered = filtered[filtered["Transaction Type"].str.upper() == "PARKING"]
            details.append("Type=PARKING")

    return filtered, ", ".join(details)

def answer_question(file_path: str, question: str):
    df = load_file(file_path)
    if df.empty or has_error_df(df):
        return "No transactions found."

    df = sanitize_amounts(df)
    df = sanitize_dates(df)

    filtered, details = filter_for_question(df, question)
    if filtered.empty:
        return f"No matching transactions found. {details}"

    snippet = filtered.head(MAX_ROWS_FOR_LLM).to_csv(index=False)

    if not client:
        total = filtered["Transaction Amount"].abs().sum()
        return f"(No LLM configured) Total: ${total:.2f}"

    system_prompt = (
        "You are a precise financial analyst for NTTA toll data. "
        "Only use the provided CSV data. Compute totals or averages accurately."
    )

    user_prompt = f"""
Question: {question}

CSV Data:

Filters applied: {details}
"""

    try:
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
        )
        return resp.choices[0].message.content.strip()

    except Exception as e:
        total = filtered["Transaction Amount"].abs().sum()
        return f"(LLM error: {str(e)})\nFallback total: ${total:.2f}"

# =========================================================
# 🖥️ Gradio UI
# =========================================================

with gr.Blocks(title=APP_NAME) as demo:
    gr.Markdown(f"# {APP_NAME}")
    gr.Markdown("Upload NTTA CSV / Excel / PDF and use the intelligent agents.")

    uploaded_file = gr.State()

    with gr.Row():
        upload = gr.File(label="Upload File", type="filepath")
        upload.change(lambda f: f, upload, uploaded_file)

    # Agent 1
    with gr.Tab("Parse"):
        btn1 = gr.Button("Parse File")
        out1 = gr.Dataframe()
        btn1.click(parse_transactions, uploaded_file, out1)

    # Agent 2
    with gr.Tab("Totals"):
        btn2 = gr.Button("Calculate Totals")
        out2 = gr.Dataframe()
        btn2.click(calculate_totals, uploaded_file, out2)

    # Agent 3
    with gr.Tab("Summary"):
        btn3 = gr.Button("Generate Summary")
        out3 = gr.Textbox(lines=8)
        btn3.click(generate_summary, uploaded_file, out3)

    # Agent 4
    with gr.Tab("Query"):
        start = gr.Textbox(label="Start Date")
        end = gr.Textbox(label="End Date")
        plate = gr.Textbox(label="Plate")
        tx_type = gr.Textbox(label="Transaction Type")
        unit = gr.Textbox(label="DFW Unit ID")
        location = gr.Textbox(label="Location Contains")
        btn4 = gr.Button("Run Query")
        out4_df = gr.Dataframe()
        out4_json = gr.JSON()
        btn4.click(
            query_transactions,
            [uploaded_file, start, end, plate, tx_type, unit, location],
            [out4_df, out4_json],
        )

    # Agent 5
    with gr.Tab("Ask AI"):
        nlq = gr.Textbox(label="Ask a question", lines=3)
        btn5 = gr.Button("Answer")
        out5 = gr.Textbox(lines=10)
        btn5.click(answer_question, [uploaded_file, nlq], out5)

if __name__ == "__main__":
    demo.launch(debug=DEBUG)
