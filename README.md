
# Finsage AI Analysis Backend

                ┌─────────────────────┐
   User Uploads │       PDF(s)        │
                └─────────┬───────────┘
                          │
             Text Extraction (PyPDF2/pdfplumber + OCR if needed)
                          │
                          ▼
                 Chunking (500–1000 tokens)
                          │
                          ▼
     ┌──────────────── Embedding ────────────────┐
     │   (OpenAI Embeddings API: text-embedding) │
     └──────────────────┬────────────────────────┘
                        │
                Store in Vector DB (Pinecone / FAISS)
                        │
                        ▼
        ┌───────────────────────────────────────────┐
        │  Retrieval-Augmented Generation (RAG)     │
        │                                           │
        │  1. User asks a question                  │
        │  2. Retrieve relevant chunks from DB      │
        │  3. Fetch internet data (Search API)      │
        │  4. Send both to GPT (reasoning model)    │
        └───────────────────────────────────────────┘
                        │
                        ▼
                Insights / Decisions
                (Summary, charts, recommendations)
                
## Project Structure
.\venv\Scripts\Activate
```
app/
	main.py            # FastAPI entrypoint
	services/
		pdf_service.py      # PDF extraction (text, OCR)
		pii_service.py      # PII scrubbing utility
		embedding_service.py# Chunking & Gemini embeddings
		faiss_service.py    # FAISS vector DB management
		rag_service.py      # Retrieval-augmented generation (RAG)
		langchain_service.py# Langchain integration (multi-tool, Wikipedia)
	utils/
		config.py        # Settings, env vars
requirements.txt     # Python dependencies
README.md            # This file
```
6. **(Optional) Install Langchain and Wikipedia support**
	```sh
	pip install langchain wikipedia
	```

- `GET /health` — Health check
+- `GET /wikipedia?query=...` — Query Wikipedia via Langchain
+- `POST /mcp` — MCP protocol endpoint for multi-tooling (JSON body: `{ "tool": "wikipedia", "content": "..." }`)
### Wikipedia Search
```
- Extend `pii_service.py` for more PII patterns as needed.
	utils/
		config.py        # Settings, env vars
requirements.txt     # Python dependencies
README.md            # This file
```

## Features
- Upload PDFs (text or scanned)
- Extract text (PyMuPDF/pdfplumber/Tesseract OCR)
- PII scrubbing (regex + spaCy NER)
- Chunking (500–1000 tokens, overlap)
- Gemini embeddings API
- Store embeddings in FAISS (self-hosted)
- Retrieval-augmented reasoning (Gemini)
- Clean async FastAPI endpoints
- Swagger UI for API testing
- No raw PII stored in vectors

## Setup & Run


2. **Install Python dependencies**
	 ```sh
	 pip install -r requirements.txt
	 python -m spacy download en_core_web_sm
	 ```

3. **Set environment variables**
	 - Create `.env` in project root:
		 ```env
		 GEMINI_API_KEY=your_gemini_api_key
		 FAISS_DIR=faiss_indexes
		 TESSERACT_CMD=C:\\Program Files\\Tesseract-OCR\\tesseract.exe
		 ```

4. **Run the server**
	 ```sh
	 uvicorn app.main:app --reload
	 ```

5. **Test API in Swagger UI**
	 - Visit: http://localhost:8000/docs

## API Endpoints

- `POST /upload_pdf` — Upload and process PDF, returns FAISS ID
- `GET /ask?query=...&faiss_id=...` — Ask a question, get answer from Gemini (RAG)
- `DELETE /delete_vectors?faiss_id=...` — Delete vector mapping
- `GET /health` — Health check

## Example Usage

### Upload PDF
```
curl -X POST "http://localhost:8000/upload_pdf" -F "file=@sample.pdf"
```
**Response:**
```
{
	"faiss_id": "...",
	"chunks": 12,
	"pii_map": {"john@email.com": "{{EMAIL}}", ...}
}
```

### Ask a Question
```
curl "http://localhost:8000/ask?query=What is the summary?&faiss_id=..."
```
**Response:**
```
{
	"answer": "...",
	"context": ["chunk1...", "chunk2..."]
}
```

### Delete Vectors
```
curl -X DELETE "http://localhost:8000/delete_vectors?faiss_id=..."
```
**Response:**
```
{"status": "deleted", "faiss_id": "..."}
```

## Notes
- No raw PII is stored in embeddings or vector DB.
- All endpoints are async and CORS-enabled for frontend integration.
- Extend `pii_service.py` for more PII patterns as needed.
