from __future__ import annotations

import asyncio
import csv
import io
import json
import uuid
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from advisor_runner import run_pipeline

app = FastAPI(title="RAG vs Fine-Tuning Advisor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def parse_upload(content: bytes, filename: str) -> list[dict]:
    ext = Path(filename).suffix.lower()

    if ext == ".json":
        return json.loads(content)

    if ext == ".jsonl":
        return [json.loads(line) for line in content.decode().splitlines() if line.strip()]

    if ext == ".csv":
        try:
            for encoding in ['utf-8', 'latin-1', 'iso-8859-1']:
                try:
                    text = content.decode(encoding)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise HTTPException(status_code=400, detail="Could not decode CSV file")
            
            reader = csv.DictReader(io.StringIO(text))
            data = list(reader)
            
            if not data:
                raise HTTPException(status_code=400, detail="CSV file is empty")
            
            if 'input' in data[0] and 'expected_output' in data[0]:
                return data
            
            first_row = data[0]
            
            if 'v1' in first_row and 'v2' in first_row:
                return [{'input': row['v2'], 'expected_output': row['v1']} for row in data]
            
            if 'message' in first_row and 'label' in first_row:
                return [{'input': row['message'], 'expected_output': row['label']} for row in data]
            
            if 'text' in first_row and 'label' in first_row:
                return [{'input': row['text'], 'expected_output': row['label']} for row in data]
            
            if 'review' in first_row and 'sentiment' in first_row:
                return [{'input': row['review'], 'expected_output': row['sentiment']} for row in data]
            
            available_cols = [col for col in first_row.keys() if col.strip()]
            raise HTTPException(
                status_code=400,
                detail=f"CSV must have 'input' and 'expected_output' columns, or v1/v2 (Kaggle format). Found: {available_cols}"
            )
            
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Error parsing CSV: {str(e)}")

    raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}. Use .json, .jsonl, or .csv")


async def event_stream(
    data: list[dict],
    task: str,
    model: str,
    test_size: int,
    top_k: int,
    api_key: str,
    provider: str,
) -> AsyncGenerator[str, None]:
    loop = asyncio.get_event_loop()

    gen = run_pipeline(
        data=data, task=task, model=model,
        test_size=test_size, top_k=top_k, api_key=api_key, provider=provider,
    )

    def next_event():
        try:
            return next(gen)
        except StopIteration:
            return None

    while True:
        event = await loop.run_in_executor(None, next_event)
        if event is None:
            yield "event: end\ndata: {}\n\n"
            break
        yield f"data: {json.dumps(event)}\n\n"
        await asyncio.sleep(0)


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    task: str = Form(...),
    model: str = Form("gpt-4o-mini"),
    test_size: int = Form(50),
    top_k: int = Form(3),
    api_key: str = Form(...),
    provider: str = Form("openai"),
):
    content = await file.read()
    try:
        data = parse_upload(content, file.filename)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Could not parse file: {e}")

    if not isinstance(data, list) or len(data) == 0:
        raise HTTPException(status_code=400, detail="File must contain a non-empty list of examples")

    return StreamingResponse(
        event_stream(data=data, task=task, model=model,
                     test_size=test_size, top_k=top_k, api_key=api_key, provider=provider),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
