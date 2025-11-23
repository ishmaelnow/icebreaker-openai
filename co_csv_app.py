import os
import gradio as gr
import pandas as pd
from dotenv import load_dotenv

# --- Load environment variables ---
load_dotenv()
APP_NAME = os.getenv("APP_NAME", "NTTA CSV Agent Console")
DEBUG = os.getenv("DEBUG", "False") == "True"

# --- Helpers ---
def load_file(file_path):
    if not file_path or not os.path.exists(file_path):
        return pd.DataFrame(columns=["Error: File not found or not uploaded"])
    try:
        if file_path.endswith(".csv"):
            return pd.read_csv(file_path)
        elif file_path.endswith(".xlsx"):
            return pd.read_excel(file_path)
        else:
            return pd.DataFrame(columns=["Error: Unsupported file type"])
    except Exception as e:
        return pd.DataFrame(columns=[f"Error loading file: {str(e)}"])

def sanitize_amount_column(df):
    if "Transaction Amount" in df.columns:
        df["Transaction Amount"] = pd.to_numeric(df["Transaction Amount"], errors="coerce").fillna(0.0)
    return df

def sanitize_datetime_column(df):
    if "Transaction Date/Time" in df.columns:
        df["Transaction Date/Time"] = pd.to_datetime(df["Transaction Date/Time"], errors="coerce")
    return df

# --- Agent 1: Parse and Preview ---
def parse_transactions(file_path):
    return load_file(file_path)

# --- Agent 2: Calculate Totals ---
def calculate_totals(file_path):
    df = load_file(file_path)
    if df.empty or "Error" in df.columns[0]:
        return pd.DataFrame(columns=["DFW Unit ID", "Abs Amount"])
    df = sanitize_amount_column(df)
    df["Abs Amount"] = df["Transaction Amount"].abs()
    return df.groupby("DFW Unit ID", dropna=False)["Abs Amount"].sum().reset_index()

# --- Agent 3: Generate Summary ---
def generate_summary(file_path):
    df = load_file(file_path)
    if df.empty or "Error" in df.columns[0]:
        return "No transactions found or file not uploaded."
    df = sanitize_amount_column(df)
    df = sanitize_datetime_column(df)
    df = df.dropna(subset=["Transaction Date/Time"])
    if df.empty:
        return "No valid transaction timestamps detected."
    start = df["Transaction Date/Time"].min().date()
    end = df["Transaction Date/Time"].max().date()
    total = df["Transaction Amount"].abs().sum()
    tolls = df[df["Transaction Type"] == "TOLL"]
    parking = df[df["Transaction Type"] == "PARKING"]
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

# --- Agent 4: Query Engine ---
def query_transactions(file_path, start_date, end_date, plate, tx_type, unit_id, location_keyword):
    df = load_file(file_path)
    if df.empty or "Error" in df.columns[0]:
        return pd.DataFrame(), {"error": "No transactions parsed"}
    df = sanitize_amount_column(df)
    df = sanitize_datetime_column(df)
    df = df.dropna(subset=["Transaction Date/Time"])

    if start_date:
        df = df[df["Transaction Date/Time"] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df["Transaction Date/Time"] <= pd.to_datetime(end_date)]
    if plate:
        df = df[df["Plate"].str.contains(plate, case=False, na=False)]
    if tx_type:
        df = df[df["Transaction Type"] == tx_type]
    if unit_id:
        df = df[df["DFW Unit ID"] == unit_id]
    if location_keyword:
        df = df[df["Location"].str.contains(location_keyword, case=False, na=False)]

    df["Abs Amount"] = df["Transaction Amount"].abs()
    summary = {
        "Total Transactions": len(df),
        "Total Amount": float(df["Abs Amount"].sum())
    }
    return df, summary

# --- Gradio UI ---
with gr.Blocks(title=APP_NAME) as demo:
    gr.Markdown(f"# {APP_NAME}")
    uploaded_file = gr.State()

    # Upload CSV or Excel
    with gr.Row():
        file_input = gr.File(label="Upload NTTA CSV or Excel", type="filepath")
        file_input.change(lambda f: f, inputs=file_input, outputs=uploaded_file)

    # Agent 1: Parse and Preview
    with gr.Tab("Agent 1: Parse Transactions"):
        parse_btn = gr.Button("Parse and Preview")
        df_output = gr.Dataframe()
        parse_btn.click(parse_transactions, inputs=uploaded_file, outputs=df_output)

    # Agent 2: Calculate Totals
    with gr.Tab("Agent 2: Calculate Totals"):
        calc_btn = gr.Button("Calculate Totals")
        totals_output = gr.Dataframe()
        calc_btn.click(calculate_totals, inputs=uploaded_file, outputs=totals_output)

    # Agent 3: Generate Summary
    with gr.Tab("Agent 3: Generate Summary"):
        summary_btn = gr.Button("Generate Summary")
        summary_output = gr.Textbox(lines=8)
        summary_btn.click(generate_summary, inputs=uploaded_file, outputs=summary_output)

    # Agent 4: Query Transactions
    with gr.Tab("Agent 4: Query Transactions"):
        with gr.Row():
            start_date = gr.Textbox(label="Start Date (YYYY-MM-DD)")
            end_date = gr.Textbox(label="End Date (YYYY-MM-DD)")
        with gr.Row():
            plate = gr.Textbox(label="Plate (optional)")
            tx_type = gr.Dropdown(choices=["TOLL", "PARKING"], label="Transaction Type", value=None)
        with gr.Row():
            unit_id = gr.Textbox(label="DFW Unit ID (optional)")
            location_keyword = gr.Textbox(label="Location contains (optional)")
        query_btn = gr.Button("Run Query")
        query_results = gr.Dataframe()
        query_summary = gr.JSON()
        query_btn.click(query_transactions,
                        inputs=[uploaded_file, start_date, end_date, plate, tx_type, unit_id, location_keyword],
                        outputs=[query_results, query_summary])

if __name__ == "__main__":
    demo.launch(debug=DEBUG)