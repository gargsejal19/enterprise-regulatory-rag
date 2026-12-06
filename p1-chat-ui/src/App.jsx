import { useState } from "react";

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [region, setRegion] = useState("GLOBAL");
  const [selectedCitation, setSelectedCitation] = useState(null);
  const [loading, setLoading] = useState(false);

  async function sendMessage(e) {
    e.preventDefault();
    if (!input.trim() || loading) return;

    const userText = input.trim();
    const historyPayload = messages.map((m) => ({ role: m.role, text: m.text }));
    const updated = [...messages, { role: "user", text: userText }, { role: "assistant", text: "", citations: [], rewritten: "" }];

    setMessages(updated);
    setInput("");
    setLoading(true);
    setSelectedCitation(null);

    const res = await fetch("http://127.0.0.1:8000/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: userText, region, history: historyPayload }),
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = decoder.decode(value).split("\n\n");
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const evt = JSON.parse(line.slice(6));
        setMessages((prev) => {
          const copy = [...prev];
          const last = { ...copy[copy.length - 1] };
          if (evt.type === "meta") {
            last.citations = evt.citations;
            last.rewritten = evt.rewritten_query;
          } else if (evt.type === "token") {
            last.text += evt.text;
          }
          copy[copy.length - 1] = last;
          return copy;
        });
      }
    }
    setLoading(false);
  }

  return (
    <div style={{ maxWidth: 760, margin: "30px auto", fontFamily: "system-ui, sans-serif", padding: 16 }}>
      <h2>Enterprise Regulatory Compliance Copilot (P1)</h2>
      <div style={{ marginBottom: 12 }}>
        <label>Region Filter: </label>
        <select value={region} onChange={(e) => setRegion(e.target.value)}>
          <option value="GLOBAL">GLOBAL</option>
          <option value="US">US</option>
          <option value="EU">EU</option>
          <option value="IN">IN</option>
        </select>
      </div>

      <div style={{ border: "1px solid #ccc", borderRadius: 8, padding: 16, minHeight: 320, background: "#fafafa" }}>
        {messages.map((m, i) => (
          <div key={i} style={{ marginBottom: 16 }}>
            <strong>{m.role === "user" ? "You" : "Copilot"}:</strong>
            {m.rewritten && m.rewritten !== messages[i - 1]?.text && (
              <div style={{ fontSize: 12, color: "#666" }}>Searched: "{m.rewritten}"</div>
            )}
            <p style={{ margin: "6px 0", whiteSpace: "pre-wrap" }}>{m.text}</p>
            {m.citations?.length > 0 && (
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                {m.citations.map((c) => (
                  <button
                    key={c.chunk_id}
                    onClick={() => setSelectedCitation(c)}
                    style={{ fontSize: 12, padding: "4px 8px", borderRadius: 4, border: "1px solid #0066cc", background: "#eef6ff", cursor: "pointer" }}
                  >
                    {c.source_file} (p.{c.page})
                  </button>
                ))}
              </div>
            )}
          </div>
        ))}
      </div>

      {selectedCitation && (
        <div style={{ marginTop: 12, padding: 12, border: "1px solid #0066cc", borderRadius: 6, background: "#f0f7ff" }}>
          <strong>Source: {selectedCitation.source_file} — Page {selectedCitation.page}</strong>
          <div style={{ fontSize: 12, color: "#555" }}>Chunk ID: {selectedCitation.chunk_id}</div>
          <p style={{ marginTop: 6, fontStyle: "italic" }}>"{selectedCitation.quote}"</p>
        </div>
      )}

      <form onSubmit={sendMessage} style={{ display: "flex", gap: 8, marginTop: 12 }}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask a compliance question (e.g., How long must wire blotters be kept under Clause 14.2(b)?)"
          style={{ flex: 1, padding: 10, borderRadius: 6, border: "1px solid #ccc" }}
        />
        <button type="submit" disabled={loading} style={{ padding: "10px 18px" }}>
          {loading ? "Streaming..." : "Send"}
        </button>
      </form>
    </div>
  );
}