export type Phase = "idle" | "running" | "done" | "error";

export interface DatasetStats {
  total_examples: number;
  label_count: number;
  unique_labels: string[];
  label_distribution: Record<string, number>;
  avg_input_chars: number;
}

export interface EvalResult {
  method: string;
  accuracy: number;
  correct: number;
  total: number;
  avg_latency: number;
  total_tokens: number;
}

export interface Recommendation {
  verdict: "RAG" | "FINE-TUNING" | "HYBRID";
  confidence: "high" | "moderate";
  rag_score: number;
  ft_score: number;
  reasons_rag: string[];
  reasons_ft: string[];
  baseline_accuracy: number;
  rag_accuracy: number;
  rag_lift: number;
  baseline_latency: number;
  rag_latency: number;
  next_steps: string[];
}

export interface ProgressEntry {
  phase: "baseline" | "rag";
  index: number;
  total: number;
  correct: boolean;
  expected: string;
  predicted: string;
}

export interface AppState {
  phase: Phase;
  logs: string[];
  progress: { baseline: ProgressEntry[]; rag: ProgressEntry[] };
  stats: DatasetStats | null;
  split: { train: number; test: number } | null;
  baseline: EvalResult | null;
  rag: EvalResult | null;
  recommendation: Recommendation | null;
  error: string | null;
}
