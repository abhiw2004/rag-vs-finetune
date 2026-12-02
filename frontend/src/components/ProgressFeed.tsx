import { useEffect, useRef } from "react";
import type { ProgressEntry } from "../types";

interface Props {
  logs: string[];
  progress: { baseline: ProgressEntry[]; rag: ProgressEntry[] };
}

function PhaseBar({ label, entries, total }: { label: string; entries: ProgressEntry[]; total: number }) {
  if (entries.length === 0) return null;
  const correct = entries.filter(e => e.correct).length;
  const pct = Math.round((entries.length / total) * 100);
  const acc = entries.length > 0 ? Math.round((correct / entries.length) * 100) : 0;

  return (
    <div style={styles.phase}>
      <div style={styles.phaseHeader}>
        <span style={styles.phaseLabel}>{label}</span>
        <span style={styles.phaseStats}>
          {entries.length}/{total} &nbsp;|&nbsp; accuracy {acc}%
        </span>
      </div>
      <div style={styles.barTrack}>
        <div style={{ ...styles.barFill, width: `${pct}%` }} />
      </div>
      <div style={styles.dots}>
        {entries.map((e, i) => (
          <div
            key={i}
            title={`${e.expected} → ${e.predicted}`}
            style={{
              ...styles.dot,
              background: e.correct ? "#22c55e" : "#ef4444",
            }}
          />
        ))}
      </div>
    </div>
  );
}

export default function ProgressFeed({ logs, progress }: Props) {
  const logRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  }, [logs]);

  const baselineTotal = progress.baseline[0]?.total ?? 0;
  const ragTotal = progress.rag[0]?.total ?? 0;

  return (
    <div style={styles.container}>
      <PhaseBar label="Baseline" entries={progress.baseline} total={baselineTotal} />
      <PhaseBar label="RAG" entries={progress.rag} total={ragTotal} />

      <div ref={logRef} style={styles.logBox}>
        {logs.map((line, i) => (
          <div key={i} style={styles.logLine}>{line}</div>
        ))}
      </div>
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  container: { display: "flex", flexDirection: "column", gap: 16 },
  phase: { display: "flex", flexDirection: "column", gap: 6 },
  phaseHeader: { display: "flex", justifyContent: "space-between", alignItems: "center" },
  phaseLabel: { fontSize: 13, fontWeight: 600, color: "#aaa" },
  phaseStats: { fontSize: 12, color: "#666" },
  barTrack: { height: 6, background: "#1e1e1e", borderRadius: 3, overflow: "hidden" },
  barFill: { height: "100%", background: "#2563eb", borderRadius: 3, transition: "width 0.3s" },
  dots: { display: "flex", flexWrap: "wrap", gap: 3 },
  dot: { width: 8, height: 8, borderRadius: 2 },
  logBox: {
    background: "#111", border: "1px solid #222", borderRadius: 6,
    padding: "12px 14px", maxHeight: 180, overflowY: "auto",
    fontFamily: "monospace", fontSize: 12,
  },
  logLine: { color: "#777", lineHeight: 1.7 },
};
