"""
Minimal end-to-end demo that fetches LinkedIn-style JSON from an external URL.

Pipeline:
1. Fetch JSON with requests.get(...)
2. Clean / normalize it into a single text string
3. Chunk the text
4. Build a LlamaIndex VectorStoreIndex
5. Ask the LLM for an icebreaker question
"""

import os
import json
from textwrap import wrap

import requests           # <-- NEW: we use this to fetch from an external URL
from dotenv import load_dotenv

# 🧠 LlamaIndex core imports
from llama_index.core import Document, VectorStoreIndex, Settings
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI


# 0️⃣ GLOBAL SETUP: load API key + configure LlamaIndex defaults
load_dotenv()  # reads variables from .env in this folder (OPENAI_API_KEY, etc.)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Please set OPENAI_API_KEY in your .env file")

# Configure default embedding model
Settings.embed_model = OpenAIEmbedding(
    api_key=OPENAI_API_KEY,
    model="text-embedding-3-small",  # cheap + good for demos
)

# Configure default LLM
Settings.llm = OpenAI(
    api_key=OPENAI_API_KEY,
    model="gpt-4o-mini",             # or any chat-capable model you have
)


# 🔗 EXTERNAL JSON URL
# Replace this with a real URL that returns JSON in the same shape as your
# minimal linkedin_profile.json (i.e. { "data": { "profile": { ... } } }).
PROFILE_JSON_URL = "https://example.com/linkedin_profile.json"


# 1️⃣ FETCH STEP: get JSON from an external URL instead of local file
def fetch_profile_json():
    """
    Fetch LinkedIn-style profile JSON from an external HTTP endpoint.

    This simulates the 'fetch JSON from some LinkedIn API' step using
    the requests library.
    """
    # Make an HTTP GET request to the URL
    response = requests.get(PROFILE_JSON_URL, timeout=10)

    # If the status is 4xx or 5xx, this will raise an error (fail fast)
    response.raise_for_status()

    # Convert the HTTP response body from JSON text -> Python dict
    raw_json = response.json()

    # OPTIONAL: if your external JSON does NOT use the "data"/"profile" wrapper
    # and is already a flat profile object, you could wrap it manually here:
    #
    # raw_json = {"data": {"profile": raw_json}}
    #
    # But for now, we assume the external JSON already matches:
    # { "data": { "profile": { ... } } }

    return raw_json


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
def build_index_from_chunks(chunks):
    """
    Each chunk becomes a LlamaIndex Document; then we build a vector index.
    """
    documents = [Document(text=chunk) for chunk in chunks]
    index = VectorStoreIndex.from_documents(documents)
    return index


# 5️⃣ PIPELINE BUILDER: fetch -> clean -> chunk -> index -> query_engine
def build_linkedin_query_engine(chunk_size: int = 300):
    """
    Build the full pipeline and return a ready-to-use query engine.

    This is the "all helper steps combined" function:
      - fetch JSON via HTTP
      - clean it into text
      - chunk the text
      - build the vector index
      - create a query engine on top of it
    """
    raw_profile = fetch_profile_json()
    cleaned_text = clean_profile_json(raw_profile)
    chunks = chunk_text(cleaned_text, chunk_size=chunk_size)
    index = build_index_from_chunks(chunks)
    query_engine = index.as_query_engine()
    return query_engine


# 6️⃣ RUN ONCE: build pipeline + ask a question
def run_demo():
    """
    Build the full pipeline and run a single demo question.
    """
    query_engine = build_linkedin_query_engine()

    question = (
        "Based on this profile, suggest a friendly, professional icebreaker "
        "I could use when meeting this person."
    )

    print(f"\n🔍 Question to LLM:\n{question}\n")

    response = query_engine.query(question)

    print("🤖 LLM Response:\n")
    print(str(response))


# 🚀 MAIN ENTRYPOINT
if __name__ == "__main__":
    run_demo()
