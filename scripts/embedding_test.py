from sentence_transformers import SentenceTransformer

# Load free embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

text = "An embedding is a way to turn words into numbers."

embedding = model.encode(text)

print("Embedding length:", len(embedding))
print(embedding)
