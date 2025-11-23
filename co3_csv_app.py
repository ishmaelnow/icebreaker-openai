import os
import gradio as gr
import pandas as pd
from dotenv import load_dotenv

# --- Load environment variables ---
load_dotenv()
APP_NAME = os.getenv("APP_NAME", "NTTA CSV Agent Console")
DEBUG = os.getenv("DEBUG", "False") == "True"

# --- Header normalization ---
HEADER_ALIASES = {
    "dt": "Transaction Date/Time",
    "date": "Transaction Date/Time",
    "transaction date": "Transaction Date/Time",
    "transaction date/time": "Transaction Date/Time",
    "transaction datetime": "Transaction Date/Time",
    "dpw unit id": "DFW Unit ID",
    "dfw unit id": "DFW Unit ID",
    "amount": "Transaction Amount",
    "transaction amount": "Transaction Amount",
    "plate": "Plate",
    "transaction type": "Transaction Type",
    "location": "Location",
}

def normalize_headers(df):
    df.columns = [HEADER_ALIASES.get(col.strip().lower(), col.strip()) for col in df.columns]
    return df

# --- File loader ---
def load_file(file_path):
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
            return pd.DataFrame(columns=["Error: Unsupported file type"])
    except Exception as e:
        return pd.DataFrame(columns=[f"Error loading file: {str(e)}"])
    return normalize_headers(df)

def sanitize_amount_column(df):
    if "Transaction Amount" in df.columns:
        df["Transaction Amount"] = pd.to_numeric(df["Transaction Amount"], errors="coerce").fillna(0.0)
    return df

def sanitize_datetime_column(df):
    if "Transaction Date/Time" in df.columns:
        df["Transaction Date/Time"] = pd.to_datetime(df["Transaction Date/Time"], errors="coerce")
    return df

def has_error_df(df):
    return df.shape[1] == 1 and df.columns[0].startswith("Error")

# --- Agent 1: Parse and Preview ---
def parse_transactions(file_path):
    return load_file(file_path)

# --- Agent 2: Calculate Totals ---
def calculate_totals(file_path):
    df = load_file(file_path)
    if df.empty or has_error_df(df):
        return pd.DataFrame(columns=["DFW Unit ID", "Abs Amount"])
    df = sanitize_amount_column(df)
    if "Transaction Amount" not in df.columns or "DFW Unit ID" not in df.columns:
        return pd.DataFrame(columns=["DFW Unit ID", "Abs Amount"])
    df["Abs Amount"] = df["Transaction Amount"].abs()
    return df.groupby("DFW Unit ID", dropna=False)["Abs Amount"].sum().reset_index()

# --- Agent 3: Generate Summary ---
def generate_summary(file_path):
    df = load_file(file_path)
    if df.empty or has_error_df(df):
        return "No transactions found or file not uploaded."
    df = sanitize_amount_column(df)
    df = sanitize_datetime_column(df)

    missing = [col for col in ["Transaction Amount", "Transaction Date/Time"] if col not in df.columns]
    if missing:
        return f"Expected columns missing: {', '.join(missing)}. Try re-uploading or inspecting headers."

    df = df.dropna(subset=["Transaction Date/Time"])
    if df.empty:
        return "No valid transaction timestamps detected."

    start = df["Transaction Date/Time"].min().date()
    end = df["Transaction Date/Time"].max().date()
    total = df["Transaction Amount"].abs().sum()
    tolls = df[df.get("Transaction Type", "") == "TOLL"]
    parking = df[df.get("Transaction Type", "") == "PARKING"]
    top_unit = df["DFW Unit ID"].mode()[0] if "DFW Unit ID" in df.columns and not df["DFW Unit ID"].dropna().empty else "N/A"

    return (
        f"Date range: {start} to {end}\n"
        f"Total transactions: {len(df)}\n"
        f"Total amount: ${total:.2f}\n"
        f"Tolls: {len(tolls)} | Parking: {len(parking)}\n"
        f"Top DFW Unit ID: {top_unit}"
    )

# --- Agent 4: Query Engine ---
def query_transactions(file_path, start_date, end_date, plate, tx_type, unit_id, location_keyword):
    df = load_file(file_path)
    if df.empty or has_error_df(df):
        return pd.DataFrame(columns=["Note"]), {"error": "No transactions parsed"}
    df = sanitize_amount_column(df)
    df = sanitize_datetime_column(df)

    missing = [col for col in ["Transaction Amount", "Transaction Date/Time"] if col not in df.columns]
    if missing:
        note = f"Expected columns missing: {', '.join(missing)}"
        return pd.DataFrame(columns=["Note"]).assign(Note=note), {"error": note}

    df = df.dropna(subset=["Transaction Date/Time"])

    if start_date:
        df = df[df["Transaction Date/Time"] >= pd.to_datetime(start_date, errors="coerce")]
    if end_date:
        df = df[df["Transaction Date/Time"] <= pd.to_datetime(end_date, errors="coerce")]
    if plate and "Plate" in df.columns:
        df = df[df["Plate"].str.contains(plate, case=False, na=False)]
    if tx_type and "Transaction Type" in df.columns:
        df = df[df["Transaction Type"] == tx_type]
    if unit_id and "DFW Unit ID" in df.columns:
        df = df[df["DFW Unit ID"] == unit_id]
    if location_keyword and "Location" in df.columns:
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

    with gr.Row():
        file_input = gr.File(label="Upload NTTA CSV or Excel", type="filepath")
        file_input.change(lambda f: f, inputs=file_input, outputs=uploaded_file)

    with gr.Tab("Agent 1: Parse Transactions"):
        parse_btn = gr.Button("Parse and Preview")
        df_output = gr.Dataframe()
        parse_btn.click(parse_transactions, inputs=uploaded_file, outputs=df_output)

    with gr.Tab("Agent 2: Calculate Totals"):
        calc_btn = gr.Button("Calculate Totals")
        totals_output = gr.Dataframe()
        calc_btn.click(calculate_totals, inputs=uploaded_file, outputs=totals_output)

    with gr.Tab("Agent 3: Generate Summary"):
        summary_btn = gr.Button("Generate Summary")
        summary_output = gr.Textbox(lines=8)
        summary_btn.click(generate_summary, inputs=uploaded_file, outputs=summary_output)

    with gr.Tab("Agent 4: Query Transactions"):
        with gr.Row():
            start_date = gr.Textbox(label="Start Date (YYYY-MM-DD)")
            end_date = gr.Textbox(label="End Date (YYYY-MM-DD)")
        with gr.Row():
            plate = gr.Textbox(label="Plate (optional)")
            tx_type = gr.Dropdown(choices=["", "TOLL", "PARKING"], label="Transaction Type", value="")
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