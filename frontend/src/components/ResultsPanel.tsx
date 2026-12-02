import type { DatasetStats, EvalResult, Recommendation } from "../types";

interface Props {
  stats: DatasetStats;
  baseline: EvalResult;
  rag: EvalResult;
  recommendation: Recommendation;
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div style={styles.metric}>
      <div style={styles.metricLabel}>{label}</div>
      <div style={styles.metricValue}>{value}</div>
    </div>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div style={styles.section}>
      <div style={styles.sectionTitle}>{title}</div>
      {children}
    </div>
  );
}

export default function ResultsPanel({ stats, baseline, rag, recommendation }: Props) {
  const verdictColor =
    recommendation.verdict === "RAG"
      ? "#7dd3fc"
      : recommendation.verdict === "FINE-TUNING"
      ? "#86efac"
      : "#fde68a";

  return (
    <div style={styles.container}>
      <div style={{ ...styles.verdict, borderColor: verdictColor }}>
        <div style={styles.verdictLabel}>Recommendation</div>
        <div style={{ ...styles.verdictText, color: verdictColor }}>
          {recommendation.verdict}
        </div>
        <div style={styles.verdictConfidence}>
          {recommendation.confidence} confidence &nbsp;|&nbsp;
          RAG score: {recommendation.rag_score} &nbsp; FT score: {recommendation.ft_score}
        </div>
      </div>

      <Section title="Dataset">
        <div style={styles.metricsRow}>
          <Metric label="Examples" value={String(stats.total_examples)} />
          <Metric label="Labels" value={String(stats.label_count)} />
          <Metric label="Avg input" value={`${stats.avg_input_chars} chars`} />
        </div>
        <div style={styles.labelDist}>
          {Object.entries(stats.label_distribution).map(([label, count]) => (
            <span key={label} style={styles.labelBadge}>
              {label}: {count}
            </span>
          ))}
        </div>
      </Section>

      <Section title="Accuracy">
        <div style={styles.metricsRow}>
          <Metric label="Baseline" value={`${(baseline.accuracy * 100).toFixed(1)}%`} />
          <Metric label="RAG" value={`${(rag.accuracy * 100).toFixed(1)}%`} />
          <Metric
            label="RAG lift"
            value={`${recommendation.rag_lift >= 0 ? "+" : ""}${(recommendation.rag_lift * 100).toFixed(1)}%`}
          />
        </div>
      </Section>

      <Section title="Latency">
        <div style={styles.metricsRow}>
          <Metric label="Baseline avg" value={`${baseline.avg_latency.toFixed(2)}s`} />
          <Metric label="RAG avg" value={`${rag.avg_latency.toFixed(2)}s`} />
          <Metric label="Tokens used" value={String(baseline.total_tokens + rag.total_tokens)} />
        </div>
      </Section>

      <div style={styles.reasonsGrid}>
        <div style={styles.reasonsCol}>
          <div style={styles.reasonsTitle}>Favoring RAG</div>
          {recommendation.reasons_rag.length > 0
            ? recommendation.reasons_rag.map((r, i) => (
                <div key={i} style={styles.reason}>
                  <span style={{ color: "#7dd3fc" }}>+</span> {r}
                </div>
              ))
            : <div style={styles.reasonNone}>none</div>}
        </div>
        <div style={styles.reasonsCol}>
          <div style={styles.reasonsTitle}>Favoring Fine-tuning</div>
          {recommendation.reasons_ft.length > 0
            ? recommendation.reasons_ft.map((r, i) => (
                <div key={i} style={styles.reason}>
                  <span style={{ color: "#86efac" }}>+</span> {r}
                </div>
              ))
            : <div style={styles.reasonNone}>none</div>}
        </div>
      </div>

      <Section title="Next steps">
        {recommendation.next_steps.map((s, i) => (
          <div key={i} style={styles.step}>
            <span style={styles.stepNum}>{i + 1}</span>
            {s}
          </div>
        ))}
      </Section>
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  container: { display: "flex", flexDirection: "column", gap: 24 },
  verdict: {
    border: "1px solid", borderRadius: 10, padding: "20px 24px",
    textAlign: "center", background: "#111",
  },
  verdictLabel: { fontSize: 12, color: "#666", marginBottom: 6, textTransform: "uppercase", letterSpacing: 1 },
  verdictText: { fontSize: 28, fontWeight: 700, letterSpacing: 1 },
  verdictConfidence: { fontSize: 12, color: "#555", marginTop: 6 },
  section: { display: "flex", flexDirection: "column", gap: 10 },
  sectionTitle: { fontSize: 12, color: "#555", textTransform: "uppercase", letterSpacing: 1 },
  metricsRow: { display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 12 },
  metric: {
    background: "#151515", borderRadius: 6, padding: "12px 14px",
    border: "1px solid #222",
  },
  metricLabel: { fontSize: 11, color: "#555", marginBottom: 4 },
  metricValue: { fontSize: 18, fontWeight: 600, color: "#e8e8e8" },
  labelDist: { display: "flex", flexWrap: "wrap", gap: 6 },
  labelBadge: {
    background: "#1e1e1e", border: "1px solid #333", borderRadius: 4,
    padding: "3px 8px", fontSize: 12, color: "#aaa",
  },
  reasonsGrid: { display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 },
  reasonsCol: { display: "flex", flexDirection: "column", gap: 8 },
  reasonsTitle: { fontSize: 12, color: "#555", textTransform: "uppercase", letterSpacing: 1, marginBottom: 4 },
  reason: { fontSize: 13, color: "#ccc", lineHeight: 1.5 },
  reasonNone: { fontSize: 12, color: "#444", fontStyle: "italic" },
  step: {
    display: "flex", alignItems: "flex-start", gap: 10,
    fontSize: 13, color: "#ccc", lineHeight: 1.5,
  },
  stepNum: {
    background: "#1e1e1e", border: "1px solid #333", borderRadius: "50%",
    width: 20, height: 20, display: "flex", alignItems: "center",
    justifyContent: "center", fontSize: 11, flexShrink: 0, color: "#aaa",
  },
};
