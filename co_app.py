import os
import gradio as gr
import pdfplumber
import pandas as pd
from dotenv import load_dotenv
import re
from datetime import datetime

# --- Load environment variables ---
load_dotenv()
APP_NAME = os.getenv("APP_NAME", "NTTA Agent Console")
DEBUG = os.getenv("DEBUG", "False") == "True"

# --- Helpers ---
money = re.compile(r'-?\$?([0-9]+\.[0-9]{2})')
ts_fmt = "%m/%d/%Y %H:%M:%S"

def parse_amount(text):
    """Parse currency strings to float, handling signs and None safely."""
    if not text:
        return None
    m = money.search(str(text))
    if not m:
        return None
    val = float(m.group(1))
    sign = -1.0 if '-' in str(text) else 1.0
    return sign * val

def parse_dt(text):
    """Parse NTTA timestamp string to datetime, otherwise None."""
    if not text:
        return None
    try:
        return datetime.strptime(str(text).strip(), ts_fmt)
    except Exception:
        return None

def sanitize_amount_column(df):
    """Ensure Transaction Amount is numeric and non-null to avoid abs() errors."""
    if "Transaction Amount" in df.columns:
        df["Transaction Amount"] = pd.to_numeric(df["Transaction Amount"], errors="coerce").fillna(0.0)
    return df

# --- Agent 1: Parse PDF ---
def parse_pdf(file_path):
    """Extract table rows from NTTA PDF into a DataFrame."""
    if not file_path or not os.path.exists(file_path):
        return pd.DataFrame(columns=["Error: File not found or not uploaded"])
    rows = []
    with pdfplumber.open(file_path) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            table = page.extract_table()
            if not table:
                continue
            headers = [h.strip() if h else "" for h in table[0]]
            for i, row in enumerate(table[1:], start=1):
                r = dict(zip(headers, row))
                rows.append({
                    "page": page_idx,
                    "row": i,
                    "Posted Date/Time": r.get("Posted Date/Time"),
                    "Transaction Date/Time": r.get("Transaction Date/Time"),
                    "Transaction ID": r.get("Transaction ID"),
                    "Location": r.get("Location"),
                    "TollTag ID": r.get("TollTag ID"),
                    "Plate": r.get("Plate"),
                    "Transaction Type": r.get("Transaction Type"),
                    "Balance Before": parse_amount(r.get("Balance Before")),
                    "Transaction Amount": parse_amount(r.get("Transaction Amount")),
                    "Balance After": parse_amount(r.get("Balance After")),
                    "DFW Unit ID": r.get("DFW Unit ID"),
                })
    df = pd.DataFrame(rows)
    # Sanitize numeric amounts to avoid NoneType errors downstream
    df = sanitize_amount_column(df)
    return df

# --- Agent 2: Totals ---
def aggregate_by_unit(file_path):
    """Compute totals by DFW Unit ID."""
    df = parse_pdf(file_path)
    if df.empty or ("Error" in df.columns and df.columns[0].startswith("Error")):
        return pd.DataFrame(columns=["DFW Unit ID", "Abs Amount"])
    df = sanitize_amount_column(df)
    df["Abs Amount"] = df["Transaction Amount"].abs()
    totals = df.groupby("DFW Unit ID", dropna=False)["Abs Amount"].sum().reset_index()
    return totals

# --- Agent 3: Summary ---
def generate_summary(file_path):
    """Generate a human-readable summary of the parsed transactions."""
    df = parse_pdf(file_path)
    if df.empty or ("Error" in df.columns and df.columns[0].startswith("Error")):
        return "No transactions found or file not uploaded."
    df = sanitize_amount_column(df)
    df["Abs Amount"] = df["Transaction Amount"].abs()
    df["Transaction Date/Time"] = df["Transaction Date/Time"].apply(parse_dt)
    df = df.dropna(subset=["Transaction Date/Time"])
    if df.empty:
        return "No valid transaction timestamps detected."
    start = df["Transaction Date/Time"].min().date()
    end = df["Transaction Date/Time"].max().date()
    total = float(df["Abs Amount"].sum())
    tolls = df[df["Transaction Type"] == "TOLL"]
    parking = df[df["Transaction Type"] == "PARKING"]
    # Robust mode for categorical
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

# --- Gradio UI ---
with gr.Blocks(title=APP_NAME) as demo:
    gr.Markdown(f"# {APP_NAME}")
    uploaded_file = gr.State()

    # Upload (Agent 1: Ingest only stores the path; no auto-run)
    with gr.Row():
        pdf_input = gr.File(label="Upload NTTA PDF", type="filepath")
        pdf_input.change(lambda f: f, inputs=pdf_input, outputs=uploaded_file)

    # Agent 1: Parse and Preview
    with gr.Tab("Agent 1: Parse Transactions"):
        parse_btn = gr.Button("Parse and Preview")
        df_output = gr.Dataframe()
        parse_btn.click(parse_pdf, inputs=uploaded_file, outputs=df_output)

    # Agent 2: Calculate Totals
    with gr.Tab("Agent 2: Calculate Totals"):
        calc_btn = gr.Button("Calculate Totals")
        totals_output = gr.Dataframe()
        calc_btn.click(aggregate_by_unit, inputs=uploaded_file, outputs=totals_output)

    # Agent 3: Generate Summary
    with gr.Tab("Agent 3: Generate Summary"):
        summary_btn = gr.Button("Generate Summary")
        summary_output = gr.Textbox(lines=8)
        summary_btn.click(generate_summary, inputs=uploaded_file, outputs=summary_output)

if __name__ == "__main__":
    demo.launch(debug=DEBUG)