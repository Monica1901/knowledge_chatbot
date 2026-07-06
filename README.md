# kwldg-chatbot-project

A retrieval-augmented generation (RAG) chatbot. It embeds `.txt` documents into a local Chroma vector store, retrieves relevant chunks for a user's question, and asks Claude to answer using that context.

## How it works

1. `vector_store.py` splits files in `documents/` into overlapping chunks, embeds them with `sentence-transformers` (`all-mpnet-base-v2`), and stores them in a persistent Chroma DB (`chroma_db/`).
2. `rag_chat.py` embeds the user's question, retrieves the most relevant chunks, and sends them to Claude (`claude-haiku-4-5`) as context.
3. `chatbot.py` runs an interactive loop in the terminal for asking questions.

## Setup

```bash
python -m venv venv
venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

Copy `environment.env.example` to `environment.env` and fill in your API keys:

```
OPENAI_API_KEY=your-key-here
ANTHROPIC_API_KEY=your-key-here
```

Add your source documents (`.txt` files) to the `documents/` folder.

## Usage

```bash
python chatbot.py
```

Ask a question, and type `exit`, `quit`, or `no` to stop.

## Scripts

`scripts/` contains standalone dev/test scripts, not part of the main pipeline:

- `test_claude_api.py` — sanity-checks the Anthropic API key and connection.
- `embedding_test.py` — sanity-checks the sentence-transformers embedding model.

Run them from the project root, e.g. `python scripts/test_claude_api.py`.
