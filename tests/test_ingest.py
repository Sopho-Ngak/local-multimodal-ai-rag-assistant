from pathlib import Path
import sys
import os


# Add root directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


from app.ingestion.pipeline import ingest_file

file_path = Path("uploads/Explainx.ai_RAG.pdf")

# print(file_path)

doc_id = ingest_file(file_path)
print("Stored document:", doc_id)