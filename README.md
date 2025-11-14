# AssortTech RAG Chatbot 🤖

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about the AssortTech website using FAISS vector search and Google's Gemini 2.5 Flash LLM.

## 📋 Overview

This project implements a complete RAG pipeline that:
1. **Scrapes** the AssortTech website to collect content
2. **Embeds** text chunks using sentence transformers
3. **Retrieves** relevant context using FAISS vector similarity search
4. **Generates** accurate answers using Google Gemini 2.5 Flash
5. **Serves** the chatbot via a FastAPI backend and Streamlit UI

## 🚀 Features

- **Full Website Crawling**: Recursively scrapes all internal pages from assorttech.com
- **Smart Text Processing**: Deduplicates and filters boilerplate content
- **Semantic Search**: Uses `intfloat/e5-large-v2` embeddings for accurate retrieval
- **FAISS Vector Store**: Efficient similarity search with L2 distance
- **Gemini 2.5 Flash Integration**: Context-grounded answer generation
- **RESTful API**: FastAPI backend with CORS support
- **Interactive UI**: Clean Streamlit interface for user interaction

## 📁 Project Structure

```
RAG_ASSORT_TECH/
├── scraper.py              # Website scraping logic
├── embeddings.py           # Embedding generation & FAISS indexing
├── rag_pipeline.py         # RAG retrieval & answer generation
├── app.py                  # FastAPI backend server
├── UI.py                   # Streamlit frontend interface
├── scraped_data.json       # Raw scraped text chunks
├── assorttech_texts.json   # Cleaned & deduplicated texts
├── assorttech_index.faiss  # FAISS vector index
├── pyproject.toml          # Project dependencies
└── README.md               # This file
```

## 🛠️ Installation

### Prerequisites

- Python 3.13+
- Google Gemini API key

### Setup Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd RAG_ASSORT_TECH
   ```

2. **Install dependencies**
   ```bash
   pip install -e .
   ```

3. **Set up environment variables**
   
   Create a `.env` file in the project root:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

## 📊 Usage

### Step 1: Scrape the Website

```bash
python scraper.py
```

This will:
- Crawl all internal pages on assorttech.com
- Extract meaningful text from `<p>`, `<li>`, `<h1>`, `<h2>`, `<h3>` tags
- Save results to `scraped_data.json`

### Step 2: Generate Embeddings

```bash
python embeddings.py
```

This will:
- Load and clean scraped data
- Generate embeddings using `intfloat/e5-large-v2`
- Build a FAISS index for fast retrieval
- Save `assorttech_index.faiss` and `assorttech_texts.json`

### Step 3: Run the Backend API

```bash
uvicorn app:app --reload
```

The API will be available at `http://127.0.0.1:8000`

**API Endpoints:**
- `POST /chat` - Submit a question and get an answer
  ```json
  {
    "query": "What services does AssortTech provide?"
  }
  ```
- `GET /` - Health check endpoint

### Step 4: Launch the UI

In a new terminal:
```bash
streamlit run UI.py
```

The chatbot interface will open in your browser at `http://localhost:8501`

### Test the RAG Pipeline Directly

```bash
python rag_pipeline.py
```

This starts an interactive CLI where you can test queries directly.

## 🧠 How It Works

### 1. Retrieval Phase
- User query is embedded using the same `e5-large-v2` model
- FAISS performs L2 distance search to find top-k similar chunks
- Duplicates are filtered to ensure diverse context

### 2. Generation Phase
- Retrieved snippets are formatted as numbered context blocks
- A system prompt instructs Gemini to use only provided context
- The LLM generates a factual, grounded answer
- Sources are returned with distance scores for transparency

### 3. RAG Pipeline Architecture

```
User Query
    ↓
[Embedding Model] → Query Vector
    ↓
[FAISS Index] → Top-K Similar Chunks
    ↓
[Context Builder] → Formatted Prompt
    ↓
[Gemini 2.5 Flash] → Generated Answer
    ↓
[FastAPI] → JSON Response
    ↓
[Streamlit UI] → User Display
```

## 🔧 Configuration

### Key Parameters (in `rag_pipeline.py`)

```python
EMBED_MODEL = "intfloat/e5-large-v2"  # Embedding model
TOP_K = 5                              # Number of chunks to retrieve
FAISS_INDEX_PATH = "assorttech_index.faiss"
TEXTS_PATH = "assorttech_texts.json"
```

### Customizing the System Prompt

Edit the `SYSTEM_PROMPT` variable in `rag_pipeline.py` to modify the chatbot's behavior and response style.

## 📦 Dependencies

Core libraries (see `pyproject.toml`):
- `sentence-transformers` - Text embeddings
- `faiss-cpu` - Vector similarity search
- `google-generativeai` - Gemini LLM integration
- `fastapi` & `uvicorn` - Backend API
- `streamlit` - Frontend UI
- `beautifulsoup4` - Web scraping
- `requests` - HTTP client
- `python-dotenv` - Environment management

## 🎯 Example Queries

- "What services does AssortTech provide?"
- "Tell me about AssortTech's approach to digital transformation"
- "What industries does AssortTech work with?"
- "How can I contact AssortTech?"

## 🐛 Troubleshooting

### Common Issues

1. **Missing GEMINI_API_KEY**
   - Ensure `.env` file exists with valid API key
   - Check the key is loaded: `os.getenv("GEMINI_API_KEY")`

2. **FAISS index not found**
   - Run `python embeddings.py` before starting the API
   - Verify `assorttech_index.faiss` exists

3. **No scraped data**
   - Run `python scraper.py` first
   - Check network connectivity to assorttech.com

4. **UI connection error**
   - Ensure FastAPI is running on port 8000
   - Check `API_URL` in `UI.py` matches your backend

## 🔒 Security Notes

- **API Key Protection**: Never commit `.env` file to version control
- **CORS**: Currently allows all origins (`allow_origins=["*"]`). Restrict in production.
- **Rate Limiting**: Consider adding rate limits for production deployment

## 🚀 Future Enhancements

- [ ] Add conversation memory for multi-turn dialogues
- [ ] Implement query refinement suggestions
- [ ] Add semantic caching for common queries
- [ ] Support for incremental website updates
- [ ] Hybrid search (keyword + semantic)
- [ ] User feedback collection and logging
- [ ] Docker containerization

## 📄 License

[Add your license information here]

## 👥 Contributing

[Add contribution guidelines here]

## 📧 Contact

For questions or support regarding this RAG chatbot, please [add contact information].

---

**Built with ❤️ using FAISS, Sentence Transformers, and Google Gemini**