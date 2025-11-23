"""
Minimal end-to-end demo that reads LinkedIn-style JSON from a local file.

Pipeline:
1. Read JSON from linkedin_profile.json
2. Clean / normalize it into a single text string
3. Chunk the text
4. Build a LlamaIndex VectorStoreIndex
5. Ask the LLM for an icebreaker question
"""

import os
import json
from textwrap import wrap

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

# Tell LlamaIndex which embedding model to use for vector search
Settings.embed_model = OpenAIEmbedding(
    api_key=OPENAI_API_KEY,
    model="text-embedding-3-small",  # cheap + good for demos
)

# Tell LlamaIndex which LLM to use for answering questions
Settings.llm = OpenAI(
    api_key=OPENAI_API_KEY,
    model="gpt-4o-mini",             # or any chat-capable model you have
)


# 1️⃣ FETCH STEP: read JSON from local file instead of API
def fetch_profile_json():
    """
    Simulate 'fetch JSON from some LinkedIn API' by reading a local file.

    The file must be in the same folder and named 'linkedin_profile.json'.
    """
    with open("linkedin_profile.json", "r", encoding="utf-8") as f:
        raw_json = json.load(f)  # JSON text -> Python dict
    return raw_json


# 2️⃣ CLEAN STEP: raw JSON -> single clean text block
def clean_profile_json(raw_json: dict) -> str:
    """
    Extract only the fields we care about and turn them into readable text.

    Our JSON shape is:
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


# 5️⃣ QUERY STEP: ask the LLM something about the profile
def run_demo_query(query_engine):
    """
    Ask for an icebreaker question based on the indexed profile data.
    """
    question = (
        "Based on this profile, suggest a friendly, professional icebreaker "
        "I could use when meeting this person."
    )
    print(f"\n🔍 Question to LLM:\n{question}\n")

    response = query_engine.query(question)
    print("🤖 LLM Response:\n")
    print(str(response))


# 🚀 MAIN: wire all steps together
if __name__ == "__main__":
    # Step 1: Fetch JSON from file
    raw_profile = fetch_profile_json()
    print("✅ Fetched raw JSON from linkedin_profile.json")

    # Step 2: Clean / normalize it
    cleaned_text = clean_profile_json(raw_profile)
    print("\n✅ Cleaned text representation:\n")
    print(cleaned_text)
    print("\n" + "=" * 80 + "\n")

    # Step 3: Chunk the text
    chunks = chunk_text(cleaned_text, chunk_size=300)
    print(f"✅ Created {len(chunks)} chunk(s)")

    # Step 4: Build index + query engine (uses Settings.embed_model & Settings.llm)
    index = build_index_from_chunks(chunks)
    query_engine = index.as_query_engine()
    print("✅ Index built and query engine ready")

    # Step 5: Ask the LLM something using the indexed data
    run_demo_query(query_engine)
