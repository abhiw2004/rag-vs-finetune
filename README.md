# RAG vs Fine-Tuning Advisor

A full-stack tool that analyzes your labeled classification dataset and provides a data-driven recommendation on whether to use RAG or fine-tuning.

## Overview

Upload your dataset, configure parameters, and watch as the tool:
1. Evaluates baseline performance (few-shot prompting)
2. Evaluates RAG performance (retrieval + few-shot)
3. Compares metrics (accuracy, latency, token usage)
4. Provides a scored recommendation with detailed reasoning

## Features

- **Multiple AI Providers**: Choose between OpenAI, Groq, or Google Gemini
- **Live Progress**: Real-time streaming updates during evaluation
- **Multiple Models**: 
  - OpenAI: GPT-4o-mini, GPT-4o, GPT-3.5-turbo
  - Groq: Llama 3.3 70B, Llama 3.1 70B, Mixtral 8x7B (FREE & FAST!)
  - Gemini: gemini-3.5-flash, gemini-flash-latest, gemini-pro-latest
- **Flexible Configuration**: Adjust test size and RAG top-k parameters
- **Multiple Formats**: Supports JSON, JSONL, and CSV datasets
- **Detailed Metrics**: Side-by-side comparison of baseline vs RAG
- **Actionable Recommendations**: Get next steps based on your specific use case

## Dataset Format

Your dataset must contain `input` and `expected_output` fields.

**JSON:**
```json
[
  {"input": "App crashes on login", "expected_output": "Critical"},
  {"input": "Slow page load time", "expected_output": "Major"},
  {"input": "Button text misaligned", "expected_output": "Minor"},
  {"input": "Typo in footer", "expected_output": "Trivial"}
]
```

**CSV:**
```csv
input,expected_output
"App crashes on login","Critical"
"Slow page load time","Major"
```

**JSONL:**
```jsonl
{"input": "App crashes on login", "expected_output": "Critical"}
{"input": "Slow page load time", "expected_output": "Major"}
```

Minimum 20 examples recommended; 100+ examples for reliable recommendations.

## Setup

### Prerequisites

- Python 3.10+
- Node.js 18+
- API key from either:
  - **OpenAI** (https://platform.openai.com/api-keys) - $5 free credit for new users
  - **Groq** (https://console.groq.com/keys) - Free tier: 30 requests/minute, 14,400/day
  - **Google Gemini** (https://aistudio.google.com/app/apikey) - Free tier: 20 requests/day

### Installation

**Backend:**
```bash
cd backend

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
# source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

**Frontend:**
```bash
cd frontend
npm install
```

### Running

**Backend (Terminal 1):**
```bash
cd backend

# Activate virtual environment (if not already activated)
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

# Start server
uvicorn main:app --reload --port 8000
```

**Frontend (Terminal 2):**
```bash
cd frontend
npm run dev
```

Open http://localhost:5173

## Usage

1. **Upload Dataset**: Select your JSON, JSONL, or CSV file
2. **Task Description**: Describe what you're classifying (e.g., "classify bug severity")
3. **Choose API Provider**: Select OpenAI, Groq, or Google Gemini
4. **Configure Parameters**:
   - Model: Choose from available models for your provider
   - Test Size: Number of examples to hold out for testing (default: 50)
   - RAG Top-K: Number of similar examples to retrieve (default: 3)
5. **API Key**: Paste your API key
6. **Analyze**: Watch live progress as both approaches are evaluated
7. **Review Results**: Get recommendation with detailed metrics and next steps

## How Recommendations Are Scored

The tool evaluates 6 factors and assigns points to RAG or Fine-tuning:

| Factor | Favors RAG | Favors Fine-tuning |
|--------|-----------|-------------------|
| RAG lift > 8% over baseline | +3 | |
| RAG lift 3-8% | +1 | |
| RAG lift < 3% | | +2 |
| Dataset > 500 examples | | +2 |
| Dataset < 200 examples | +2 | |
| Labels <= 4 | +1 | |
| Labels > 10 | | +1 |
| Baseline > 85% accuracy | +1 | |
| Baseline < 60% accuracy | | +2 |
| RAG latency > 2x baseline | | +1 |

**Verdict**: RAG, FINE-TUNING, or HYBRID based on which approach scores higher.

**Confidence**: High (score difference >= 3) or Moderate (score difference < 3).

## Project Structure

```
finetune-rag-decision/
├── backend/
│   ├── advisor.py              # Core dataset utilities and pipeline logic
│   ├── advisor_runner.py       # Pipeline wrapper with progress events
│   ├── main.py                 # FastAPI server with SSE streaming
│   ├── models.py               # Pydantic models
│   └── requirements.txt        # All backend dependencies
├── frontend/
│   ├── src/
│   │   ├── App.tsx             # Main application component
│   │   ├── main.tsx            # Entry point
│   │   ├── types.ts            # TypeScript type definitions
│   │   ├── index.css           # Global styles
│   │   └── components/
│   │       ├── UploadForm.tsx      # Dataset upload and config
│   │       ├── ProgressFeed.tsx    # Live progress display
│   │       └── ResultsPanel.tsx    # Results and recommendation
│   ├── index.html
│   ├── package.json
│   ├── tsconfig.json
│   └── vite.config.ts
├── .gitignore
├── .env.example
└── README.md
```

## Technologies Used

**Backend:**
- Python 3.10+
- FastAPI (REST API + Server-Sent Events)
- OpenAI API / Groq API / Google Gemini API (LLM inference)
- sentence-transformers (embeddings for RAG)
- numpy, pandas (data processing)

**Frontend:**
- React 18
- TypeScript
- Vite (build tool)

## API Cost Estimates

### Groq (RECOMMENDED - FREE & FAST):

| Dataset Size | Test Size | Cost |
|--------------|-----------|------|
| 100 examples | 20 | **FREE** |
| 500 examples | 50 | **FREE** |
| 1000 examples | 100 | **FREE** |

**Free tier:** 30 requests/minute, 14,400 requests/day. Super fast inference!

### OpenAI (GPT-4o-mini):

| Dataset Size | Test Size | Approximate Cost |
|--------------|-----------|------------------|
| 100 examples | 20 | ~$0.10 |
| 500 examples | 50 | ~$0.30 |
| 1000 examples | 100 | ~$0.60 |

### Google Gemini (gemini-3.5-flash):

| Dataset Size | Test Size | Cost | Note |
|--------------|-----------|------|------|
| 100 examples | 20 | **FREE** | May hit rate limits |
| 500 examples | 50 | **FREE** | Will hit rate limits |

**Free tier:** 20 requests/day (very limited for testing)

## Development

**Run backend tests:**
```bash
cd backend
python -c "from advisor import validate_dataset; print('OK')"
```

**Build frontend for production:**
```bash
cd frontend
npm run build
```

**Type checking:**
```bash
cd frontend
npx tsc --noEmit
```

## Troubleshooting

**Backend won't start:**
```
ModuleNotFoundError: No module named 'fastapi'
```
→ Run `cd backend && pip install -r requirements.txt`

**Frontend won't start:**
```
Cannot find module 'vite'
```
→ Run `cd frontend && npm install`

**API key error:**
```
Error: Incorrect API key provided
```
→ Verify your OpenAI API key is valid and has credits

**CORS error:**
→ Ensure backend runs on port 8000 and frontend on port 5173

## License

MIT

## Contributing

Contributions welcome! Please open an issue first to discuss proposed changes.
