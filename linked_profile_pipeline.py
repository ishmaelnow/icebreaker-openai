"""
Minimal end-to-end demo of the course pipeline:

1. "Fetch" JSON (here we simulate it with a Python dict)
2. Clean/normalize it
3. Chunk the text
4. Feed chunks into LlamaIndex
5. Ask an LLM a question about the person
"""

import os
from textwrap import wrap

from dotenv import load_dotenv

# 🧠 LlamaIndex core imports
from llama_index.core import Document, VectorStoreIndex, Settings
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI


# 0️⃣ One-time global LlamaIndex setup
load_dotenv()  # load variables from .env

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Please set OPENAI_API_KEY in your .env file")

# Tell LlamaIndex which embedding model + chat model to use
Settings.embed_model = OpenAIEmbedding(
    api_key=OPENAI_API_KEY,
    model="text-embedding-3-small",  # cheap + good enough for demo
)
Settings.llm = OpenAI(
    api_key=OPENAI_API_KEY,
    model="gpt-4o-mini",             # or any chat-capable model you have
)


# 1️⃣ FETCH JSON (simulated instead of real LinkedIn / Bright Data)
def fetch_profile_json():
    """
    In the real world this might be:
        - A request to ProxyCurl / BrightData / LinkedIn API
        - A file read from disk
    For the lesson, we just return a dict that *looks* like API JSON.
    """
    return {
        "data": {
            "profile": {
                "full_name": "Jane Doe",
                "headline": "Senior Data Scientist | AI & ML Enthusiast",
                "about": (
                    "I help companies turn messy data into useful products. "
                    "Passionate about machine learning, education, and mentoring juniors."
                ),
                "skills": ["Python", "Machine Learning", "NLP", "Data Visualization"],
                "experience": [
                    {
                        "title": "Senior Data Scientist",
                        "company": "TechCorp",
                        "summary": "Leading ML projects for customer churn prediction.",
                    },
                    {
                        "title": "Data Scientist",
                        "company": "Analytics Co.",
                        "summary": "Built dashboards and forecasting models.",
                    },
                ],
                "interests": [
                    "Teaching",
                    "AI ethics",
                    "Open-source projects",
                ],
            }
        }
    }


# 2️⃣ CLEAN / NORMALIZE JSON → single text blob
def clean_profile_json(raw_json: dict) -> str:
    """
    Extract only the fields we care about and turn them into clean text.

    This is where we:
      - navigate nested JSON
      - drop noisy fields
      - build a coherent text representation
    """
    profile = raw_json["data"]["profile"]

    name = profile.get("full_name", "Unknown")
    headline = profile.get("headline", "")
    about = profile.get("about", "")

    # Join skills into a sentence
    skills = ", ".join(profile.get("skills", []))

    # Format experience as bullet points
    exp_lines = []
    for job in profile.get("experience", []):
        line = f"- {job['title']} at {job['company']}: {job['summary']}"
        exp_lines.append(line)
    experience_text = "\n".join(exp_lines)

    interests = ", ".join(profile.get("interests", []))

    # Build one clean text string we'll feed to LlamaIndex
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


# 3️⃣ CHUNKING FUNCTION
def chunk_text(text: str, chunk_size: int = 300):
    """
    Very simple chunker:
      - wraps text into pieces of at most `chunk_size` characters
      - real projects might use sentence-based or token-based chunking

    Returns a list of strings (chunks).
    """
    # `wrap` returns a list of lines with max width = chunk_size
    return wrap(text, width=chunk_size)


# 4️⃣ BUILD INDEX FROM CHUNKS
def build_index_from_chunks(chunks):
    """
    Convert each chunk into a LlamaIndex Document and create a VectorStoreIndex.
    """
    documents = [Document(text=chunk) for chunk in chunks]
    index = VectorStoreIndex.from_documents(documents)
    return index


# 5️⃣ RUN A DEMO QUERY
def run_demo_query(query_engine):
    """
    Ask the LLM a question based on the indexed profile.
    """
    question = "Based on this profile, what kind of icebreaker question could I ask Jane?"
    print(f"\n🔍 Question to LLM: {question}\n")

    response = query_engine.query(question)
    print("🤖 LLM Response:\n")
    print(str(response))


# 🚀 MAIN PIPELINE
if __name__ == "__main__":
    # Step 1: "Fetch" JSON
    raw_profile = fetch_profile_json()
    print("✅ Fetched raw JSON profile")

    # Step 2: Clean it
    cleaned_text = clean_profile_json(raw_profile)
    print("\n✅ Cleaned text representation:\n")
    print(cleaned_text)
    print("\n" + "=" * 80 + "\n")

    # Step 3: Chunk it
    chunks = chunk_text(cleaned_text, chunk_size=300)
    print(f"✅ Created {len(chunks)} chunk(s)")

    # Step 4: Build index + query engine
    index = build_index_from_chunks(chunks)
    query_engine = index.as_query_engine()
    print("✅ Index built and query engine ready")

    # Step 5: Ask an LLM question using the indexed data
    run_demo_query(query_engine)
