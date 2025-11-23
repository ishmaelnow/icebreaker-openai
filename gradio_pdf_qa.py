"""
gradio_pdf_qa.py

Self-contained Gradio + LlamaIndex app for Q&A over a PDF.

Pipeline:
1. Load PDF (uploaded file OR default local PDF)
2. Turn pages into LlamaIndex Documents
3. Build a VectorStoreIndex
4. Answer questions based ONLY on the PDF content
"""

import os

import gradio as gr
from dotenv import load_dotenv

# 🧠 LlamaIndex imports
from llama_index.core import Document, VectorStoreIndex, Settings
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.readers.file import PDFReader


# 0️⃣ GLOBAL SETUP: load API key + configure LlamaIndex defaults
load_dotenv()  # expects OPENAI_API_KEY in .env or environment

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Please set OPENAI_API_KEY in your environment or .env file.")

# Configure default embedding model
Settings.embed_model = OpenAIEmbedding(
    api_key=OPENAI_API_KEY,
    model="text-embedding-3-small",
)

# Configure default LLM
Settings.llm = OpenAI(
    api_key=OPENAI_API_KEY,
    model="gpt-4o-mini",  # or any small chat-capable model you have
)

# OPTIONAL: set a default local PDF so you can use the app even without upload.
# Put a PDF file in this folder (for example, "sample.pdf") or set this to None.
DEFAULT_PDF_PATH = "sample.pdf"  # change to your existing PDF name, or set to None


# 1️⃣ HELPER: load pages from PDF -> list[Document]
def load_pdf_documents(uploaded_file) -> list[Document]:
    """
    Decide which PDF to use (uploaded or default), then load it into Documents.

    - If the user uploaded a file, we use that.
    - Otherwise, if DEFAULT_PDF_PATH exists, we use that.
    - If neither is available, we raise an error.
    """
    pdf_path: str | None = None

    if uploaded_file is not None:
        # Gradio gives us a temp file object; .name is the path on disk
        pdf_path = uploaded_file.name
        print(f"📄 Using UPLOADED PDF: {pdf_path}")
    elif DEFAULT_PDF_PATH and os.path.exists(DEFAULT_PDF_PATH):
        pdf_path = DEFAULT_PDF_PATH
        print(f"📄 Using DEFAULT LOCAL PDF: {pdf_path}")
    else:
        raise FileNotFoundError(
            "No PDF provided and DEFAULT_PDF_PATH does not exist. "
            "Upload a PDF or set DEFAULT_PDF_PATH to a valid file."
        )

    reader = PDFReader()
    # This returns a list of LlamaIndex Documents, one per page (usually)
    documents = reader.load_data(file=pdf_path)
    return documents


# 2️⃣ HELPER: build index from documents
def build_index_from_documents(documents: list[Document]) -> VectorStoreIndex:
    """
    Build a VectorStoreIndex from the PDF documents.
    LlamaIndex will internally chunk/segment as needed.
    """
    index = VectorStoreIndex.from_documents(documents)
    return index


# 3️⃣ PIPELINE + ANSWER FUNCTION FOR GRADIO
def answer_question_over_pdf(uploaded_file, question: str):
    """
    This is what Gradio calls.

    Steps:
      1. Load PDF (uploaded or default)
      2. Build a VectorStoreIndex
      3. Create a query engine
      4. Ask the LLM the user's question
    """
    if not question.strip():
        return "Please type a question about the PDF."

    # 1. Load PDF into Documents
    try:
        documents = load_pdf_documents(uploaded_file)
    except Exception as e:
        return f"Error loading PDF: {e}"

    # 2. Build index
    index = build_index_from_documents(documents)

    # 3. Make a query engine
    query_engine = index.as_query_engine(
        similarity_top_k=4,  # use top 4 most relevant chunks
    )

    # 4. Ask the question with a specific instruction: be precise & grounded in the PDF
    full_prompt = (
        "You are a careful assistant. Answer the question using ONLY the information "
        "from the provided PDF. Be specific and, if helpful, quote short phrases "
        "or sentences from the document.\n\n"
        f"Question: {question}"
    )

    response = query_engine.query(full_prompt)

    # For now we just return the main answer.
    # (We could also show source snippets if you want later.)
    return str(response)


# 4️⃣ GRADIO UI
with gr.Blocks() as demo:
    gr.Markdown("## 📚 PDF Q&A (Minimal LlamaIndex + Gradio)")
    gr.Markdown(
        "1. Upload a PDF *or* rely on the default local PDF.\n"
        "2. Ask a question.\n"
        "3. Get a **specific, PDF-grounded** answer."
    )

    with gr.Row():
        pdf_input = gr.File(
            label="Upload PDF (optional)",
            file_types=[".pdf"],
        )

    question_box = gr.Textbox(
        label="Your Question",
        placeholder="e.g., What is the main conclusion of this report?",
        lines=2,
    )

    ask_button = gr.Button("Ask the PDF")

    answer_box = gr.Textbox(
        label="Answer from the PDF",
        lines=10,
    )

    ask_button.click(
        fn=answer_question_over_pdf,
        inputs=[pdf_input, question_box],
        outputs=answer_box,
    )


# 5️⃣ ENTRYPOINT
if __name__ == "__main__":
    demo.launch()
