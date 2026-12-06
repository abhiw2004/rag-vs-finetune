from __future__ import annotations

import json
import time
from typing import Generator

from advisor import (
    validate_dataset,
    analyze_dataset,
    split_dataset,
    select_few_shot,
    build_system_prompt,
    parse_response,
)


def _emit(kind: str, **payload) -> dict:
    return {"type": kind, **payload}


def _call_llm(provider: str, client, model: str, messages: list[dict], max_tokens: int = 80):
    if provider == "openai":
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            max_tokens=max_tokens,
        )
        return {
            "content": response.choices[0].message.content,
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
        }
    elif provider == "groq":
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            max_tokens=max_tokens,
        )
        return {
            "content": response.choices[0].message.content,
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
        }
    elif provider == "gemini":
        import google.generativeai as genai
        from google.generativeai.types import HarmCategory, HarmBlockThreshold
        
        prompt_parts = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                prompt_parts.append(f"Instructions: {content}\n")
            elif role == "user":
                prompt_parts.append(f"User: {content}\n")
            elif role == "assistant":
                prompt_parts.append(f"Assistant: {content}\n")
        
        prompt_parts.append("Assistant:")
        full_prompt = "\n".join(prompt_parts)
        
        safety_settings = {
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
        }
        
        response = client.generate_content(
            full_prompt,
            safety_settings=safety_settings
        )
        
        if not response.text:
            raise Exception("Gemini blocked the response. Try rephrasing your input.")
        
        prompt_chars = len(full_prompt)
        completion_chars = len(response.text)
        
        return {
            "content": response.text,
            "prompt_tokens": prompt_chars // 4,
            "completion_tokens": completion_chars // 4,
        }


def run_pipeline(
    data: list[dict],
    task: str,
    model: str,
    test_size: int,
    top_k: int,
    api_key: str,
    provider: str = "openai",
) -> Generator[dict, None, None]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    
    try:
        if provider == "openai":
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
        elif provider == "groq":
            from groq import Groq
            client = Groq(api_key=api_key)
            print(f"Initialized Groq with model: {model}")
        elif provider == "gemini":
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            
            model_mapping = {
                "gemini-3.5-flash": "gemini-3.5-flash",
                "gemini-flash-latest": "gemini-flash-latest",
                "gemini-pro-latest": "gemini-pro-latest",
            }
            
            actual_model = model_mapping.get(model, "gemini-3.5-flash")
            
            try:
                client = genai.GenerativeModel(actual_model)
                print(f"Initialized Gemini with model: {actual_model}")
            except Exception as e:
                raise Exception(f"Failed to initialize Gemini model '{actual_model}': {str(e)}")
        else:
            yield _emit("error", message=f"Unsupported provider: {provider}")
            return
    except Exception as e:
        yield _emit("error", message=f"Failed to initialize {provider} client: {str(e)}")
        return

    yield _emit("step", message="Validating dataset...")
    data = validate_dataset(data)
    if len(data) < 20:
        yield _emit("error", message=f"Need at least 20 valid examples, got {len(data)}")
        return

    yield _emit("step", message="Analyzing dataset...")
    stats = analyze_dataset(data)
    yield _emit("stats", data=stats)

    yield _emit("step", message=f"Splitting into train/test (test_size={test_size})...")
    train_data, test_data = split_dataset(data, test_size=test_size)
    yield _emit("split", train=len(train_data), test=len(test_data))

    system_prompt = build_system_prompt(task, stats["unique_labels"])
    few_shot = select_few_shot(train_data, stats["unique_labels"])
    yield _emit("step", message=f"Built prompt with {len(few_shot)} few-shot examples")

    yield _emit("phase", phase="baseline", total=len(test_data))
    baseline_results = []
    baseline_tokens = 0

    for i, example in enumerate(test_data):
        messages = [{"role": "system", "content": system_prompt}]
        for fs in few_shot:
            messages.append({"role": "user", "content": fs["input"]})
            messages.append({"role": "assistant", "content": json.dumps({
                "label": fs["expected_output"],
                "reasoning": "Classification based on content analysis."
            })})
        messages.append({"role": "user", "content": example["input"]})

        start = time.time()
        try:
            response = _call_llm(provider, client, model, messages, max_tokens=80)
        except Exception as e:
            yield _emit("error", message=f"API error: {e}")
            return
        latency = time.time() - start

        raw = response["content"]
        predicted = parse_response(raw, stats["unique_labels"])
        baseline_tokens += response["prompt_tokens"] + response["completion_tokens"]

        correct = predicted == example["expected_output"]
        baseline_results.append({
            "expected": example["expected_output"],
            "predicted": predicted,
            "correct": correct,
            "latency_s": latency,
        })
        yield _emit("progress", phase="baseline", index=i + 1, total=len(test_data),
                    correct=correct, expected=example["expected_output"],
                    predicted=predicted or "FAIL")

    baseline_correct = sum(r["correct"] for r in baseline_results)
    baseline_total = len(baseline_results)
    baseline_accuracy = baseline_correct / baseline_total if baseline_total else 0
    baseline_avg_latency = sum(r["latency_s"] for r in baseline_results) / baseline_total

    yield _emit("phase_done", phase="baseline", accuracy=baseline_accuracy,
                correct=baseline_correct, total=baseline_total)

    yield _emit("step", message="Embedding training examples for RAG...")
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    train_texts = [d["input"] for d in train_data]
    train_embeddings = vectorizer.fit_transform(train_texts).toarray()
    yield _emit("step", message=f"Embedded {len(train_texts)} training examples")

    rag_system = system_prompt + (
        "\n\nYou will receive similar previously-classified examples below the input. "
        "Use them as reference but classify based on the actual input."
    )

    yield _emit("phase", phase="rag", total=len(test_data))
    rag_results = []
    rag_tokens = 0

    for i, example in enumerate(test_data):
        query_emb = vectorizer.transform([example["input"]]).toarray()[0]
        similarities = cosine_similarity([query_emb], train_embeddings)[0]
        top_indices = np.argsort(similarities)[::-1][:top_k]
        context_lines = ["--- SIMILAR EXAMPLES ---"]
        for idx in top_indices:
            context_lines.append(
                f"[{train_data[idx]['expected_output']}] {train_data[idx]['input'][:150]}"
            )
        context_block = "\n".join(context_lines)
        messages = [{"role": "system", "content": rag_system}]
        messages.append({"role": "user", "content": f"{example['input']}\n\n{context_block}"})

        start = time.time()
        try:
            response = _call_llm(provider, client, model, messages, max_tokens=80)
        except Exception as e:
            yield _emit("error", message=f"API error: {e}")
            return
        latency = time.time() - start

        raw = response["content"]
        predicted = parse_response(raw, stats["unique_labels"])
        rag_tokens += response["prompt_tokens"] + response["completion_tokens"]

        correct = predicted == example["expected_output"]
        rag_results.append({
            "expected": example["expected_output"],
            "predicted": predicted,
            "correct": correct,
            "latency_s": latency,
        })
        yield _emit("progress", phase="rag", index=i + 1, total=len(test_data),
                    correct=correct, expected=example["expected_output"],
                    predicted=predicted or "FAIL")

    rag_correct = sum(r["correct"] for r in rag_results)
    rag_total = len(rag_results)
    rag_accuracy = rag_correct / rag_total if rag_total else 0
    rag_avg_latency = sum(r["latency_s"] for r in rag_results) / rag_total

    yield _emit("phase_done", phase="rag", accuracy=rag_accuracy,
                correct=rag_correct, total=rag_total)

    yield _emit("step", message="Computing recommendation...")

    rag_lift = rag_accuracy - baseline_accuracy
    n_examples = stats["total_examples"]
    n_labels = stats["label_count"]
    lat_ratio = rag_avg_latency / baseline_avg_latency if baseline_avg_latency > 0 else 1

    rag_score = 0
    ft_score = 0
    reasons_rag: list[str] = []
    reasons_ft: list[str] = []

    if rag_lift > 0.08:
        rag_score += 3
        reasons_rag.append(f"RAG gave a strong accuracy lift (+{rag_lift:.1%} over baseline)")
    elif rag_lift > 0.03:
        rag_score += 1
        reasons_rag.append(f"RAG gave a moderate accuracy lift (+{rag_lift:.1%})")
    else:
        ft_score += 2
        reasons_ft.append(f"RAG barely improved over baseline (+{rag_lift:.1%}), suggesting the task needs learned patterns")

    if n_examples > 500:
        ft_score += 2
        reasons_ft.append(f"Dataset is large enough for fine-tuning ({n_examples} examples)")
    elif n_examples > 200:
        ft_score += 1
        reasons_ft.append(f"Dataset is marginal for fine-tuning ({n_examples} examples)")
    else:
        rag_score += 2
        reasons_rag.append(f"Dataset is small ({n_examples} examples) - fine-tuning risks overfitting")

    if n_labels > 10:
        ft_score += 1
        reasons_ft.append(f"High label count ({n_labels}) benefits from learned decision boundaries")
    elif n_labels <= 4:
        rag_score += 1
        reasons_rag.append(f"Low label count ({n_labels}) - RAG with good examples can handle this")

    if baseline_accuracy > 0.85:
        rag_score += 1
        reasons_rag.append(f"Baseline is already strong ({baseline_accuracy:.1%}) - fine-tuning has diminishing returns")
    elif baseline_accuracy < 0.60:
        ft_score += 2
        reasons_ft.append(f"Baseline is weak ({baseline_accuracy:.1%}) - the model needs domain-specific training")

    if lat_ratio > 2.0:
        ft_score += 1
        reasons_ft.append(f"RAG adds significant latency ({lat_ratio:.1f}x baseline)")

    if rag_score > ft_score:
        verdict = "RAG"
        confidence = "high" if rag_score - ft_score >= 3 else "moderate"
    elif ft_score > rag_score:
        verdict = "FINE-TUNING"
        confidence = "high" if ft_score - rag_score >= 3 else "moderate"
    else:
        verdict = "HYBRID"
        confidence = "moderate"

    if verdict == "FINE-TUNING":
        next_steps = [
            "Run finetune_lora.py if you have a GPU",
            "Or use OpenAI fine-tuning API with your prepared JSONL",
            f"Expected accuracy: {rag_accuracy + 0.05:.1%} - {min(rag_accuracy + 0.15, 0.95):.1%}",
        ]
    elif verdict == "RAG":
        next_steps = [
            "Build a knowledge base with domain-specific guidelines",
            f"Tune top_k (currently {top_k}) - try 5 or 7",
            "Add policy documents that define your classification rules",
        ]
    else:
        next_steps = [
            "Start with RAG for immediate deployment",
            "Fine-tune once you have more labeled production data",
            "Use fine-tuned model as backbone with RAG for policy updates",
        ]

    yield _emit("done",
        baseline={"method": "baseline", "accuracy": baseline_accuracy,
                  "correct": baseline_correct, "total": baseline_total,
                  "avg_latency": baseline_avg_latency, "total_tokens": baseline_tokens},
        rag={"method": "rag", "accuracy": rag_accuracy,
             "correct": rag_correct, "total": rag_total,
             "avg_latency": rag_avg_latency, "total_tokens": rag_tokens},
        recommendation={
            "verdict": verdict, "confidence": confidence,
            "rag_score": rag_score, "ft_score": ft_score,
            "reasons_rag": reasons_rag, "reasons_ft": reasons_ft,
            "baseline_accuracy": baseline_accuracy, "rag_accuracy": rag_accuracy,
            "rag_lift": rag_lift, "baseline_latency": baseline_avg_latency,
            "rag_latency": rag_avg_latency, "next_steps": next_steps,
        },
        stats=stats,
    )
