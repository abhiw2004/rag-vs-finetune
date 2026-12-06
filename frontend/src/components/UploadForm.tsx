import { useRef, useState } from "react";

interface Props {
  onSubmit: (form: {
    file: File;
    task: string;
    model: string;
    testSize: number;
    topK: number;
    apiKey: string;
    provider: string;
  }) => void;
  disabled: boolean;
}

const PROVIDERS = {
  openai: {
    name: "OpenAI",
    models: ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
    keyPlaceholder: "sk-...",
  },
  groq: {
    name: "Groq",
    models: ["llama-3.3-70b-versatile", "llama-3.1-70b-versatile", "mixtral-8x7b-32768"],
    keyPlaceholder: "gsk_...",
  },
  gemini: {
    name: "Google Gemini",
    models: ["gemini-3.5-flash", "gemini-flash-latest", "gemini-pro-latest"],
    keyPlaceholder: "AIza...",
  },
};

export default function UploadForm({ onSubmit, disabled }: Props) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [fileName, setFileName] = useState("");
  const [task, setTask] = useState("");
  const [provider, setProvider] = useState<"openai" | "groq" | "gemini">("openai");
  const [model, setModel] = useState("gpt-4o-mini");
  const [testSize, setTestSize] = useState(50);
  const [topK, setTopK] = useState(3);
  const [apiKey, setApiKey] = useState("");

  const currentProvider = PROVIDERS[provider];

  function handleProviderChange(newProvider: "openai" | "groq" | "gemini") {
    setProvider(newProvider);
    setModel(PROVIDERS[newProvider].models[0]);
    setApiKey("");
  }

  function handleFile(e: React.ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0];
    if (f) setFileName(f.name);
  }

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const file = fileRef.current?.files?.[0];
    if (!file || !task.trim() || !apiKey.trim()) return;
    onSubmit({ file, task, model, testSize, topK, apiKey, provider });
  }

  return (
    <form onSubmit={handleSubmit} style={styles.form}>
      <div style={styles.field}>
        <label style={styles.label}>Dataset file</label>
        <div
          style={styles.dropzone}
          onClick={() => fileRef.current?.click()}
        >
          <input
            ref={fileRef}
            type="file"
            accept=".json,.jsonl,.csv"
            onChange={handleFile}
            style={{ display: "none" }}
          />
          {fileName
            ? <span style={styles.fileName}>{fileName}</span>
            : <span style={styles.dropzoneHint}>Click to upload .json, .jsonl, or .csv</span>}
        </div>
        <p style={styles.hint}>
          File must be a list of objects with <code>input</code> and <code>expected_output</code> fields.
        </p>
      </div>

      <div style={styles.field}>
        <label style={styles.label}>Task description</label>
        <input
          style={styles.input}
          type="text"
          placeholder="e.g. classify support tickets by priority"
          value={task}
          onChange={e => setTask(e.target.value)}
          required
        />
      </div>

      <div style={styles.field}>
        <label style={styles.label}>API Provider</label>
        <select
          style={styles.select}
          value={provider}
          onChange={e => handleProviderChange(e.target.value as "openai" | "groq" | "gemini")}
        >
          {Object.entries(PROVIDERS).map(([key, p]) => (
            <option key={key} value={key}>{p.name}</option>
          ))}
        </select>
      </div>

      <div style={styles.row}>
        <div style={styles.field}>
          <label style={styles.label}>Model</label>
          <select
            style={styles.select}
            value={model}
            onChange={e => setModel(e.target.value)}
          >
            {currentProvider.models.map(m => <option key={m} value={m}>{m}</option>)}
          </select>
        </div>

        <div style={styles.field}>
          <label style={styles.label}>Test size</label>
          <input
            style={styles.input}
            type="number"
            min={10}
            max={500}
            value={testSize}
            onChange={e => setTestSize(Number(e.target.value))}
          />
        </div>

        <div style={styles.field}>
          <label style={styles.label}>RAG top-k</label>
          <input
            style={styles.input}
            type="number"
            min={1}
            max={10}
            value={topK}
            onChange={e => setTopK(Number(e.target.value))}
          />
        </div>
      </div>

      <div style={styles.field}>
        <label style={styles.label}>{currentProvider.name} API Key</label>
        <input
          style={styles.input}
          type="password"
          placeholder={currentProvider.keyPlaceholder}
          value={apiKey}
          onChange={e => setApiKey(e.target.value)}
          required
          autoComplete="off"
        />
        <p style={styles.hint}>
          {provider === "openai" 
            ? "Get your key from platform.openai.com/api-keys"
            : provider === "groq"
            ? "Get your key from console.groq.com/keys (free tier: 30 req/min)"
            : "Get your key from aistudio.google.com/app/apikey"}
        </p>
      </div>

      <button type="submit" style={{ ...styles.button, opacity: disabled ? 0.5 : 1 }} disabled={disabled}>
        {disabled ? "Running..." : "Run Analysis"}
      </button>
    </form>
  );
}

const styles: Record<string, React.CSSProperties> = {
  form: { display: "flex", flexDirection: "column", gap: 20 },
  field: { display: "flex", flexDirection: "column", gap: 6 },
  label: { fontSize: 13, color: "#aaa", fontWeight: 500 },
  input: {
    background: "#1c1c1c", border: "1px solid #333", borderRadius: 6,
    color: "#e8e8e8", padding: "10px 12px", fontSize: 14, outline: "none",
  },
  select: {
    background: "#1c1c1c", border: "1px solid #333", borderRadius: 6,
    color: "#e8e8e8", padding: "10px 12px", fontSize: 14, outline: "none",
  },
  dropzone: {
    border: "1px dashed #444", borderRadius: 6, padding: "24px 16px",
    textAlign: "center", cursor: "pointer", background: "#161616",
    transition: "border-color 0.2s",
  },
  dropzoneHint: { color: "#555", fontSize: 13 },
  fileName: { color: "#7dd3fc", fontSize: 14 },
  hint: { fontSize: 12, color: "#555" },
  row: { display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 12 },
  button: {
    background: "#2563eb", color: "white", border: "none", borderRadius: 6,
    padding: "12px 24px", fontSize: 14, fontWeight: 600, transition: "opacity 0.2s",
  },
};
