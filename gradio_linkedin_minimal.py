"""
gradio_linkedin_minimal.py

Self-contained Gradio app + minimal LlamaIndex pipeline.

Pipeline:
1. Fetch JSON (from URL if provided, otherwise use built-in minimal JSON)
2. Clean / normalize it into a single text string
3. Chunk the text
4. Build a LlamaIndex VectorStoreIndex
5. Ask the LLM a question and show the answer in Gradio
"""

import os
import json
from textwrap import wrap

import requests
import gradio as gr
from dotenv import load_dotenv

# 🧠 LlamaIndex imports
from llama_index.core import Document, VectorStoreIndex, Settings
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI


# 0️⃣ GLOBAL SETUP: load API key + configure LlamaIndex defaults
load_dotenv()  # expects OPENAI_API_KEY in .env or environment

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Please set OPENAI_API_KEY in your environment or .env file.")

# Set default embedding model
Settings.embed_model = OpenAIEmbedding(
    api_key=OPENAI_API_KEY,
    model="text-embedding-3-small",
)

# Set default LLM
Settings.llm = OpenAI(
    api_key=OPENAI_API_KEY,
    model="gpt-4o-mini",  # or any small chat-capable model you have access to
)


# 🔹 Built-in minimal JSON profile (used if no URL is provided)
BUILTIN_PROFILE_JSON = {
    "data": {
        "profile": {
            "full_name": "Jane Doe",
            "headline": "Senior Data Scientist | AI & ML Enthusiast",
            "about": (
                "I turn messy data into useful products. I love machine learning, "
                "mentoring juniors, and building AI tools."
            ),
            "skills": [
                "Python",
                "Machine Learning",
                "NLP",
                "Data Visualization"
            ],
            "experience": [
                {
                    "title": "Senior Data Scientist",
                    "company": "TechCorp",
                    "summary": "Leading customer churn prediction and recommendation systems."
                },
                {
                    "title": "Data Scientist",
                    "company": "Analytics Co.",
                    "summary": "Built dashboards and sales forecasting models."
                }
            ],
            "interests": [
                "Teaching",
                "AI ethics",
                "Open-source projects"
            ]
        }
    }
}


# 1️⃣ FETCH STEP: from URL if provided, otherwise use built-in JSON
def fetch_profile_json(url: str | None = None) -> dict:
    """
    Fetch LinkedIn-style profile JSON.

    - If `url` is provided and not empty:
        -> use requests.get(url) and parse JSON
    - Else:
        -> return the built-in minimal JSON profile

    Expected JSON shape:
        { "data": { "profile": { ... } } }
    """
    if url and url.strip():
        # Try to fetch from the external URL
        resp = requests.get(url.strip(), timeout=10)
        resp.raise_for_status()
        raw_json = resp.json()

        # If the external JSON is already flat (no "data"/"profile" wrapper),
        # you can wrap it to match our cleaning logic:
        if "data" not in raw_json or "profile" not in raw_json["data"]:
            raw_json = {"data": {"profile": raw_json}}

        return raw_json

    # Fallback: use the built-in minimal JSON
    return BUILTIN_PROFILE_JSON


# 2️⃣ CLEAN STEP: raw JSON -> single clean text block
def clean_profile_json(raw_json: dict) -> str:
    """
    Extract only the fields we care about and turn them into readable text.

    Expected JSON shape:
        raw_json["data"]["profile"] -> dict with full_name, headline, etc.
    """
    profile = raw_json["data"]["profile"]

    # Basic fields
    name = profile.get("full_name", "Unknown")
    headline = profile.get("headline", "")
    about = profile.get("about", "")

    # List fields
    skills = ", ".join(profile.get("skills", []))

    # Experience as bullet points
    exp_lines = []
    for job in profile.get("experience", []):
        title = job.get("title", "")
        company = job.get("company", "")
        summary = job.get("summary", "")
        line = f"- {title} at {company}: {summary}"
        exp_lines.append(line)
    experience_text = "\n".join(exp_lines)

    interests = ", ".join(profile.get("interests", []))

    # Build one long text blob that describes the person
    cleaned_text = f"""
Name: {name}
Headline: {headline}

About:
{about}

Skills:
{skills}

Experience:
{experience_text}

Interests:
{interests}
    """.strip()

    return cleaned_text


# 3️⃣ CHUNK STEP: break big text into smaller pieces
def chunk_text(text: str, chunk_size: int = 300):
    """
    Simple character-based chunking.

    In real projects you'd probably use token-based or sentence-based
    chunking, but this is enough to understand the idea.
    """
    return wrap(text, width=chunk_size)


# 4️⃣ INDEX STEP: convert chunks to Documents and build VectorStoreIndex
def build_index_from_chunks(chunks: list[str]) -> VectorStoreIndex:
    """
    Each chunk becomes a LlamaIndex Document; then we build a vector index.
    """
    documents = [Document(text=chunk) for chunk in chunks]
    index = VectorStoreIndex.from_documents(documents)
    return index


# 5️⃣ PIPELINE BUILDER: fetch -> clean -> chunk -> index -> query_engine
def build_linkedin_query_engine(url: str | None = None, chunk_size: int = 300):
    """
    Build the full pipeline and return a ready-to-use query engine.

    Steps:
      - fetch (URL or built-in)
      - clean
      - chunk
      - build index
      - create query engine
    """
    raw_profile = fetch_profile_json(url=url)
    cleaned_text = clean_profile_json(raw_profile)
    chunks = chunk_text(cleaned_text, chunk_size=chunk_size)
    index = build_index_from_chunks(chunks)
    query_engine = index.as_query_engine()
    return query_engine, cleaned_text  # return cleaned_text so we can display it if we want


# 6️⃣ FUNCTION FOR GRADIO: ties UI -> pipeline
def gradio_generate_icebreaker(source_url: str, question: str):
    """
    This is the function that Gradio calls.

    - source_url: optional URL to fetch JSON from
    - question:   optional question for the LLM

    Returns:
      - cleaned_text (so the user can see what we indexed)
      - LLM answer
    """
    # Use default question if user didn't type anything
    if not question.strip():
        question = (
            "Based on this profile, suggest a friendly, professional icebreaker "
            "I could use when meeting this person."
        )

    # Build the full pipeline (using URL if provided)
    query_engine, cleaned_text = build_linkedin_query_engine(url=source_url)

    # Ask the LLM
    response = query_engine.query(question)

    return cleaned_text, str(response)


# 7️⃣ GRADIO UI DEFINITION
with gr.Blocks() as demo:
    gr.Markdown("## 🔥 Minimal LinkedIn Icebreaker (Self-contained Gradio App)")
    gr.Markdown(
        "This app:\n"
        "1. Fetches LinkedIn-style JSON (from a URL or a built-in example)\n"
        "2. Cleans it into text\n"
        "3. Chunks and indexes it with LlamaIndex\n"
        "4. Lets you ask an LLM for an icebreaker."
    )

    with gr.Row():
        source_url = gr.Textbox(
            label="JSON Source URL (optional)",
            placeholder="Paste a URL that returns JSON in LinkedIn-style format, or leave blank to use built-in profile...",
        )

    question_input = gr.Textbox(
        label="Your Question",
        placeholder="Type your question about this profile (or leave blank for a default icebreaker)...",
    )

    generate_btn = gr.Button("Generate Icebreaker")

    cleaned_output = gr.Textbox(
        label="Cleaned Profile Text (what we actually indexed)",
        lines=10,
    )

    answer_output = gr.Textbox(
        label="LLM Response",
        lines=8,
    )

    # Wire button click -> function -> outputs
    generate_btn.click(
        fn=gradio_generate_icebreaker,
        inputs=[source_url, question_input],
        outputs=[cleaned_output, answer_output],
    )


# 8️⃣ ENTRYPOINT FOR RUNNING THIS FILE
if __name__ == "__main__":
    demo.launch()
