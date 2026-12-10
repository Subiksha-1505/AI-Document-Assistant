
from sentence_transformers import SentenceTransformer, util
from pathlib import Path

from src.document_processor import extract_text_from_pdf
from src.chunking import split_text


# Step 1: Load embedding model
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# Step 2: Locate PDF automatically
project_folder = Path(__file__).resolve().parent.parent

pdf_path = project_folder / "data" / "document" / "Backtracking.pdf"


# Step 3: Check PDF existence
if not pdf_path.exists():
    raise FileNotFoundError(f"PDF not found at: {pdf_path}")


# Step 4: Extract PDF text
print("\nExtracting PDF text...")

text = extract_text_from_pdf(pdf_path)


if not text.strip():
    raise ValueError("No text extracted from PDF!")


# Step 5: Generate chunks
print("\nSplitting document into chunks...")

chunks = split_text(text)


if not chunks:
    raise ValueError("No chunks generated!")


# Step 6: Generate embeddings
print("\nGenerating embeddings...")

embeddings = model.encode(
    chunks,
    convert_to_tensor=True,
    normalize_embeddings=True
)


# Step 7: Display results
print("\nTotal chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)

print("\nFirst chunk:")
print(chunks[0])

print("\nFirst 10 embedding values:")
print(embeddings[0][:10])


# Step 8: Semantic search
query = "What is backtracking?"

query_embedding = model.encode(
    query,
    convert_to_tensor=True,
    normalize_embeddings=True
)

similarities = util.cos_sim(
    query_embedding,
    embeddings
)[0]

best_match = similarities.argmax().item()

print("\nUser Question:", query)

print("\nMost Relevant Chunk:")
print(chunks[best_match])

print("\nSimilarity Score:")
print(similarities[best_match].item())
