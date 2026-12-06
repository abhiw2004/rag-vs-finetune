import { useState } from "react";
import type { AppState, ProgressEntry } from "./types";
import UploadForm from "./components/UploadForm";
import ProgressFeed from "./components/ProgressFeed";
import ResultsPanel from "./components/ResultsPanel";

const initial: AppState = {
  phase: "idle",
  logs: [],
  progress: { baseline: [], rag: [] },
  stats: null,
  split: null,
  baseline: null,
  rag: null,
  recommendation: null,
  error: null,
};

export default function App() {
  const [state, setState] = useState<AppState>(initial);

  function log(message: string) {
    setState(s => ({ ...s, logs: [...s.logs, message] }));
  }

  async function handleSubmit(form: {
    file: File;
    task: string;
    model: string;
    testSize: number;
    topK: number;
    apiKey: string;
    provider: string;
  }) {
    setState({ ...initial, phase: "running" });

    const body = new FormData();
    body.append("file", form.file);
    body.append("task", form.task);
    body.append("model", form.model);
    body.append("test_size", String(form.testSize));
    body.append("top_k", String(form.topK));
    body.append("api_key", form.apiKey);
    body.append("provider", form.provider);

    const API_URL = import.meta.env.VITE_API_URL || "";

    let response: Response;
    try {
      response = await fetch(`${API_URL}/api/analyze`, { method: "POST", body });
    } catch {
      setState(s => ({ ...s, phase: "error", error: "Could not reach the API server." }));
      return;
    }

    if (!response.ok) {
      const text = await response.text();
      setState(s => ({ ...s, phase: "error", error: text }));
      return;
    }

    const reader = response.body!.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const raw = line.slice(6).trim();
        if (!raw) continue;

        let event: Record<string, unknown>;
        try {
          event = JSON.parse(raw);
        } catch {
          continue;
        }

        const type = event.type as string;

        if (type === "step") {
          log(event.message as string);
        } else if (type === "stats") {
          const data = event.data as AppState["stats"];
          setState(s => ({ ...s, stats: data }));
          log(`Dataset: ${data?.total_examples} examples, ${data?.label_count} labels`);
        } else if (type === "split") {
          const train = event.train as number;
          const test = event.test as number;
          setState(s => ({ ...s, split: { train, test } }));
          log(`Split: ${train} train / ${test} test`);
        } else if (type === "phase") {
          log(`Starting ${event.phase} eval (${event.total} examples)...`);
        } else if (type === "progress") {
          const entry: ProgressEntry = {
            phase: event.phase as "baseline" | "rag",
            index: event.index as number,
            total: event.total as number,
            correct: event.correct as boolean,
            expected: event.expected as string,
            predicted: event.predicted as string,
          };
          setState(s => ({
            ...s,
            progress: {
              ...s.progress,
              [entry.phase]: [...s.progress[entry.phase], entry],
            },
          }));
        } else if (type === "phase_done") {
          const phase = event.phase as string;
          const acc = ((event.accuracy as number) * 100).toFixed(1);
          log(`${phase} done — accuracy: ${acc}%`);
        } else if (type === "error") {
          setState(s => ({ ...s, phase: "error", error: event.message as string }));
          return;
        } else if (type === "done") {
          setState(s => ({
            ...s,
            phase: "done",
            baseline: event.baseline as AppState["baseline"],
            rag: event.rag as AppState["rag"],
            recommendation: event.recommendation as AppState["recommendation"],
            stats: (event.stats as AppState["stats"]) ?? s.stats,
          }));
          log("Analysis complete.");
        }
      }
    }
  }

  const running = state.phase === "running";
  const showProgress = running || state.phase === "done" || state.phase === "error";

  return (
    <div style={styles.root}>
      <div style={styles.inner}>
        <div style={styles.header}>
          <h1 style={styles.title}>RAG vs Fine-Tuning Advisor</h1>
          <p style={styles.subtitle}>
            Upload a labeled dataset and get a data-backed recommendation.
          </p>
        </div>

        <div style={styles.layout}>
          <div style={styles.left}>
            <UploadForm onSubmit={handleSubmit} disabled={running} />
          </div>

          <div style={styles.right}>
            {showProgress && (
              <div style={styles.card}>
                <div style={styles.cardTitle}>Progress</div>
                <ProgressFeed logs={state.logs} progress={state.progress} />
              </div>
            )}

            {state.phase === "error" && (
              <div style={styles.errorBox}>{state.error}</div>
            )}

            {state.phase === "done" && state.baseline && state.rag && state.recommendation && state.stats && (
              <div style={styles.card}>
                <div style={styles.cardTitle}>Results</div>
                <ResultsPanel
                  stats={state.stats}
                  baseline={state.baseline}
                  rag={state.rag}
                  recommendation={state.recommendation}
                />
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  root: { minHeight: "100vh", padding: "32px 16px" },
  inner: { maxWidth: 1100, margin: "0 auto" },
  header: { marginBottom: 32 },
  title: { fontSize: 22, fontWeight: 700, marginBottom: 6 },
  subtitle: { color: "#555", fontSize: 14 },
  layout: {
    display: "grid",
    gridTemplateColumns: "380px 1fr",
    gap: 24,
    alignItems: "start",
  },
  left: {},
  right: { display: "flex", flexDirection: "column", gap: 20 },
  card: {
    background: "#141414", border: "1px solid #222", borderRadius: 10,
    padding: "20px 24px",
  },
  cardTitle: {
    fontSize: 12, color: "#555", textTransform: "uppercase",
    letterSpacing: 1, marginBottom: 16,
  },
  errorBox: {
    background: "#1a0000", border: "1px solid #7f1d1d", borderRadius: 8,
    padding: "14px 16px", color: "#fca5a5", fontSize: 13,
  },
};
