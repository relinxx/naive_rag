RAG practice (LangGraph removed)

How to run
- Ensure dependencies from pyproject.toml are installed with Poetry or pip.
- Index the data automatically happens when importing chroma_db.
- Start the Q&A loop:

Optional: with Poetry
- poetry install
- poetry run python src/main.py

Direct (if PYTHONPATH points to src):
- python src/main.py
