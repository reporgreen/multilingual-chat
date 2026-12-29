# Multi-Language RAG-Based AI

Web application that answers questions from uploaded documents in multiple languages.

## Setup
1. Install Python 3.10+ and [Ollama](https://ollama.com).
2. `ollama pull qwen2.5:3b`
3. `pip install -r requirements.txt`
4. `streamlit run app.py`

The first run needs internet to download the embedding model.

## Architecture
Upload -> text extraction -> chunking -> multilingual E5 embeddings -> FAISS search -> local LLM -> answer with sources

## Limitations
- Scanned PDFs need OCR.
- Some Tamil and Hindi PDFs extract as garbled text; use a UTF-8 TXT file to test.
- Small local models write weaker Tamil than English.
- The index is kept in memory and is lost on restart.
