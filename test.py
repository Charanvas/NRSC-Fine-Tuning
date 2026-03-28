# test_vectordb.py
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from src.config import config
from src.vectordb.vector_store import VectorStore

# Test JSON2 DB
print("Testing JSON2 Vector DB...")
json2_store = VectorStore(config.JSON2_DB_PATH, "json2_documents")
stats = json2_store.get_stats()
print(f"✓ Total documents: {stats['total_documents']}")

# Test search
results = json2_store.search("What is NRSC?", top_k=3)
print(f"✓ Search returned {len(results)} results")

for i, result in enumerate(results, 1):
    print(f"\n{i}. Score: {result['distance']:.4f}")
    print(f"   Text: {result['text'][:100]}...")

# Test PDF DB
print("\n" + "="*50)
print("Testing PDF Vector DB...")
pdf_store = VectorStore(config.PDF_DB_PATH, "pdf_documents")
stats = pdf_store.get_stats()
print(f"✓ Total documents: {stats['total_documents']}")

results = pdf_store.search("remote sensing applications", top_k=3)
print(f"✓ Search returned {len(results)} results")

print("\n✓ All tests passed!")