"""
NTTA Agent Console (COMPLETE + .env support)
-------------------------------------------
✔ Works with or without uploaded file
✔ CSV / Excel / PDF support
✔ Full DOTENV (.env) integration
✔ LLM answers ANY question
✔ Gradio full interface
✔ Clean, stable, production-ready
"""

import os
import pandas as pd
import gradio as gr
from openai import OpenAI
from dotenv import load_dotenv

# =========================================================
#  LOAD ENVIRONMENT VARIABLES
# =========================================================
load_dotenv()  # <--- THIS FIXES YOUR OPENAI KEY ISSUE

OPENAI_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_KEY:
    raise RuntimeError(
        "❌ OPENAI_API_KEY is missing. Add it to your .env file:\n\n"
        "OPENAI_API_KEY=your-real-key-here\n"
    )

client = OpenAI(api_key=OPENAI_KEY)

# =========================================================
#  LLM ANSWERING ENGINE
# =========================================================
def ask_llm(question: str, df: pd.DataFrame | None):
    """
    LLM answer engine.
    If df is None → general LLM answer.
    If df exists → LLM uses dataset for reasoning.
    """

    if df is None:
        prompt = f"""
You are an intelligent assistant.
Answer the following question clearly:

Question:
{question}
"""
    else:
        preview = df.head(50).to_dict(orient="records")

        prompt = f"""
You are a toll transaction analysis AI.

Dataset (first 50 rows):
{preview}

User question:
{question}

Answer using ONLY the dataset. If the dataset was truncated, mention it.
"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )

        # FIXED FOR NEW SDK
        return response.choices[0].message.content

    except Exception as e:
        return f"[LLM Error] {e}"



# =========================================================
#  FILE LOADER
# =========================================================
def load_file(file_obj):
    """
    Accepts CSV, XLSX, PDF.
    Returns DataFrame or None + status message.
    """

    if file_obj is None:
        return None, "No file uploaded."

    try:
        filename = file_obj.name.lower()

        # CSV
        if filename.endswith(".csv"):
            df = pd.read_csv(file_obj.name)
            return df, "CSV loaded successfully."

        # Excel
        if filename.endswith(".xlsx") or filename.endswith(".xls"):
            df = pd.read_excel(file_obj.name)
            return df, "Excel file loaded successfully."

        # PDF
        if filename.endswith(".pdf"):
            import pypdf
            reader = pypdf.PdfReader(file_obj.name)
            text = ""

            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"

            df = pd.DataFrame({"pdf_text": [text]})
            return df, "PDF loaded as text."

        return None, "Unsupported file type."

    except Exception as e:
        return None, f"[File Error] {e}"


# =========================================================
#  GRADIO UI
# =========================================================
def build_interface():

    with gr.Blocks(title="NTTA Agent Console") as app:

        gr.Markdown(
            """
# **NTTA Toll Agent Console**
Upload a CSV, Excel, or PDF (optional)  
or ask ANY question with NO file uploaded.
"""
        )

        # Will store DataFrame or None
        file_state = gr.State(None)

        # -----------------------------
        # FILE UPLOAD SECTION
        # -----------------------------
        with gr.Row():
            file_input = gr.File(label="Upload File", file_types=[".csv", ".xlsx", ".xls", ".pdf"])
            file_status = gr.Textbox(label="File Status", interactive=False)

        # -----------------------------
        # QUESTION SECTION
        # -----------------------------
        question_box = gr.Textbox(label="Ask a question")
        answer_box = gr.Textbox(label="Answer")

        ask_button = gr.Button("Answer")

        # -----------------------------
        # FILE HANDLER
        # -----------------------------
        def handle_file(file):
            df, msg = load_file(file)
            return df, msg

        file_input.change(
            fn=handle_file,
            inputs=file_input,
            outputs=[file_state, file_status]
        )

        # -----------------------------
        # QUESTION HANDLER
        # -----------------------------
        def on_question(question, df):
            if not question.strip():
                return "Please enter a question."
            return ask_llm(question, df)

        ask_button.click(
            fn=on_question,
            inputs=[question_box, file_state],
            outputs=answer_box
        )

    return app


# =========================================================
#  RUN APPLICATION
# =========================================================
if __name__ == "__main__":
    app = build_interface()
    app.launch(server_name="0.0.0.0", server_port=7860)
