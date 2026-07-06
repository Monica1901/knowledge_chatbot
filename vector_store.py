import os
import chromadb
import time
from sentence_transformers import SentenceTransformer


def split_text(text, chunk_size=1000, overlap=200):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def initialize_vector_store(batch_size=50):

    embedding_model = SentenceTransformer("all-mpnet-base-v2")

    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection("knowledge_base")

    # Load documents only if empty
    if collection.count() == 0:
        print("Loading documents into vector database...")
        documents_folder = "documents"
        total_start_time = time.perf_counter()

        total_chunks = 0
        total_embedding_time = 0

        all_chunks = []
        chunk_ids = []
        metadatas = []

        for filename in os.listdir(documents_folder):
            if filename.endswith(".txt"):
                with open(os.path.join(documents_folder, filename), "r", encoding="utf-8") as f:
                    text = f.read()

                chunks = split_text(text)
                for idx, chunk in enumerate(chunks):
                    all_chunks.append(chunk)
                    chunk_ids.append(f"{filename}_{idx}")
                    metadatas.append({"source": filename})

        # Now embed in batches
        for i in range(0, len(all_chunks), batch_size):
            batch_chunks = all_chunks[i:i + batch_size]

            start_time = time.perf_counter()
            batch_embeddings = embedding_model.encode(batch_chunks)
            end_time = time.perf_counter()

            total_embedding_time += end_time - start_time
            total_chunks += len(batch_chunks)

            # Add batch to Chroma
            collection.add(
                documents=batch_chunks,
                embeddings=batch_embeddings.tolist(),
                ids=chunk_ids[i:i + batch_size],
                metadatas=metadatas[i:i + batch_size]
            )
        total_end_time = time.perf_counter()

        print("\n📊 Embedding Statistics:")
        print(f"Total chunks embedded: {total_chunks}")
        print(f"Total embedding time: {total_embedding_time:.2f}s")
        print(
            f"Average time per chunk: {total_embedding_time / total_chunks:.4f}s")
        print(
            f"Total processing time: {total_end_time - total_start_time:.2f}s\n")

        print("Documents stored successfully.\n")
    else:
        print("Vector database already initialized.\n")

    return collection, embedding_model
