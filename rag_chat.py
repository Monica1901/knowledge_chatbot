import os
from dotenv import load_dotenv
import anthropic
import time

# Load environment variables
load_dotenv(dotenv_path="environment.env")

# Load Claude API key
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
if not ANTHROPIC_API_KEY:
    raise RuntimeError(
        "ANTHROPIC_API_KEY is missing. Copy environment.env.example to "
        "environment.env and fill in your key."
    )
claude_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


def answer_question(question, collection, embedding_model):

    # Embedding Time
    start_embed = time.time()
    query_embedding = embedding_model.encode(question).tolist()
    end_embed = time.time()

    # Retrieval Time
    start_search = time.time()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=20
    )
    end_search = time.time()

    if len(results["documents"][0]) == 0:
        return "No relevant documents found."

    contexts = results["documents"][0]
    context = "\n\n".join(contexts)

    start_llm = time.time()
    response = claude_client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=1000,
        messages=[
            {
                "role": "user",
                "content": f"""
            You are an expert assistant.

            From the context below, extract ALL information related to the user's question.
            Include every relevant point.
            If multiple sections discuss the topic, combine them.

            Context:
            {context}

            Question:
            {question}
            """
            }
        ]
    )
    end_llm = time.time()

    print(f"\nEmbedding Time: {end_embed - start_embed:.2f}s")
    print(f"Search Time: {end_search - start_search:.2f}s")
    print(f"LLM Time: {end_llm - start_llm:.2f}s")

    return response.content[0].text
