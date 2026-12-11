"use client";

import { type FormEvent, useMemo, useState } from "react";
import { radToDeg } from "@/lib/trajectoryMath";
import { useStream } from "@/lib/useStream";

const PRESET_MESSAGES = ["FLY3D", "HELLO WORLD", "TURN! 42"];

export default function DecodedPanel() {
  const {
    sessionId,
    source,
    status,
    error,
    segments,
    liveSymbols,
    finalDecodedMessage,
    accuracy,
    selectedSegmentId,
    simulateSession,
    uploadCsv,
    seekToFrame,
  } = useStream();

  const [tab, setTab] = useState<"simulate" | "csv">("simulate");
  const [messageInput, setMessageInput] = useState("FLY3D");
  const [fsSim, setFsSim] = useState("100");
  const [noiseStd, setNoiseStd] = useState("0.012");

  const [csvFile, setCsvFile] = useState<File | null>(null);
  const [fsCsv, setFsCsv] = useState("");

  const activeSegment = useMemo(() => {
    if (segments.length === 0) return null;
    if (selectedSegmentId !== null) {
      return segments.find((s) => s.segment_id === selectedSegmentId) ?? segments[0];
    }
    return segments[0];
  }, [segments, selectedSegmentId]);

  const displayedMessage =
    status === "complete" ? finalDecodedMessage : liveSymbols.join("");

  const handleSimulate = async (e: FormEvent) => {
    e.preventDefault();
    const parsedFs = Number(fsSim);
    const parsedNoise = Number(noiseStd);
    await simulateSession({
      message: messageInput.trim() || "FLY3D",
      fs: Number.isFinite(parsedFs) && parsedFs > 0 ? parsedFs : 100,
      noise_std: Number.isFinite(parsedNoise) && parsedNoise >= 0 ? parsedNoise : 0.012,
    });
  };

  const handleCsvSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!csvFile) return;
    const parsedFs = fsCsv.trim() ? Number(fsCsv) : undefined;
    await uploadCsv(csvFile, parsedFs);
  };

  return (
    <aside className="sidebar">
      {/* Source Input Panel */}
      <section className="panel">
        <div className="panel-header">
          <h2>Data Source</h2>
          <span className={`status-dot status-${status}`}>{status}</span>
        </div>

        <div className="tab-row" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={tab === "simulate"}
            className={`tab-btn ${tab === "simulate" ? "tab-btn-active" : ""}`}
            onClick={() => setTab("simulate")}
          >
            Simulate fly
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "csv"}
            className={`tab-btn ${tab === "csv" ? "tab-btn-active" : ""}`}
            onClick={() => setTab("csv")}
          >
            Upload CSV
          </button>
        </div>

        {tab === "simulate" ? (
          <form onSubmit={handleSimulate} className="form-stack">
            <label className="field">
              <span>Message to encode</span>
              <input
                type="text"
                value={messageInput}
                maxLength={64}
                onChange={(e) => setMessageInput(e.target.value)}
                placeholder="FLY3D"
              />
            </label>

            <div className="preset-row">
              {PRESET_MESSAGES.map((preset) => (
                <button
                  key={preset}
                  type="button"
                  className="btn-chip"
                  onClick={() => setMessageInput(preset)}
                >
                  {preset}
                </button>
              ))}
            </div>

            <div className="field-row">
              <label className="field">
                <span>Rate (Hz)</span>
                <input
                  type="number"
                  min={20}
                  max={500}
                  step={10}
                  value={fsSim}
                  onChange={(e) => setFsSim(e.target.value)}
                />
              </label>
              <label className="field">
                <span>Noise std</span>
                <input
                  type="number"
                  min={0}
                  max={0.2}
                  step={0.002}
                  value={noiseStd}
                  onChange={(e) => setNoiseStd(e.target.value)}
                />
              </label>
            </div>

            <button
              type="submit"
              className="btn-primary"
              disabled={status === "loading"}
            >
              {status === "loading" ? "Generating..." : "Simulate fly"}
            </button>
          </form>
        ) : (
          <form onSubmit={handleCsvSubmit} className="form-stack">
            <label className="field">
              <span>Velocity CSV (`t,vx,vy,vz` or `vx,vy,vz`)</span>
              <input
                type="file"
                accept=".csv,text/csv"
                onChange={(e) => setCsvFile(e.target.files?.[0] ?? null)}
              />
            </label>

            <label className="field">
              <span>Sampling rate fs (Hz, required if no `t` column)</span>
              <input
                type="number"
                min={1}
                max={2000}
                step={1}
                value={fsCsv}
                onChange={(e) => setFsCsv(e.target.value)}
                placeholder="Optional if CSV has t"
              />
            </label>

            <button
              type="submit"
              className="btn-primary"
              disabled={!csvFile || status === "loading"}
            >
              {status === "loading" ? "Analyzing..." : "Upload & Analyze"}
            </button>
          </form>
        )}

        {error && (
          <p className="error-banner" role="alert">
            {error}
          </p>
        )}
      </section>

      {/* Decoded Output Panel */}
      <section className="panel">
        <div className="panel-header">
          <h2>Decoded Output</h2>
          {sessionId && (
            <span className="mono muted">
              {source} · {sessionId}
            </span>
          )}
        </div>

        <div className="decoded-box mono">
          {displayedMessage ? (
            displayedMessage
          ) : (
            <span className="muted">Waiting for segments...</span>
          )}
        </div>

        {segments.length > 0 && (
          <div className="symbol-chips">
            {segments.map((seg, idx) => {
              const revealed =
                status === "complete" || idx < liveSymbols.length;
              const isSelected = selectedSegmentId === seg.segment_id;

              return (
                <button
                  key={seg.segment_id}
                  type="button"
                  onClick={() => seekToFrame(seg.end_idx - 1)}
                  className={`symbol-chip mono ${
                    isSelected ? "symbol-chip-selected" : ""
                  } ${revealed ? "symbol-chip-ready" : "symbol-chip-pending"}`}
                  title={`Segment #${seg.segment_id}`}
                >
                  {revealed ? (seg.symbol === " " ? "␣" : seg.symbol) : "·"}
                </button>
              );
            })}
          </div>
        )}

        {accuracy && (
          <div className="accuracy-card">
            <div className="accuracy-row">
              <span>Decoder Accuracy</span>
              <strong className="mono">
                {(accuracy.accuracy * 100).toFixed(1)}% ({accuracy.matched}/
                {accuracy.total})
              </strong>
            </div>
            <div className="accuracy-row muted">
              <span>Ground Truth</span>
              <span className="mono">{accuracy.ground_truth_message}</span>
            </div>
          </div>
        )}
      </section>

      {/* Selected Segment Feature Inspector */}
      <section className="panel">
        <div className="panel-header">
          <h2>Segment Features</h2>
          {activeSegment && (
            <span className="mono muted">
              #{activeSegment.segment_id} → &quot;{activeSegment.symbol}&quot;
            </span>
          )}
        </div>

        {activeSegment ? (
          <dl className="feature-grid mono">
            <div>
              <dt>duration</dt>
              <dd>{activeSegment.duration.toFixed(3)} s</dd>
            </div>
            <div>
              <dt>path_length</dt>
              <dd>{activeSegment.path_length.toFixed(3)} m</dd>
            </div>
            <div>
              <dt>net_disp</dt>
              <dd>{activeSegment.net_displacement.toFixed(3)} m</dd>
            </div>
            <div>
              <dt>tortuosity</dt>
              <dd>
                {activeSegment.tortuosity !== null
                  ? activeSegment.tortuosity.toFixed(3)
                  : "∞"}
              </dd>
            </div>
            <div>
              <dt>peak_speed</dt>
              <dd>{activeSegment.peak_speed.toFixed(3)} m/s</dd>
            </div>
            <div>
              <dt>mean_speed</dt>
              <dd>{activeSegment.mean_speed.toFixed(3)} m/s</dd>
            </div>
            <div>
              <dt>azimuth</dt>
              <dd>{radToDeg(activeSegment.azimuth).toFixed(1)}°</dd>
            </div>
            <div>
              <dt>elevation</dt>
              <dd>{radToDeg(activeSegment.elevation).toFixed(1)}°</dd>
            </div>
            <div>
              <dt>saccades</dt>
              <dd>{activeSegment.saccade_count}</dd>
            </div>
            <div>
              <dt>confidence</dt>
              <dd>{(activeSegment.confidence * 100).toFixed(0)}%</dd>
            </div>
          </dl>
        ) : (
          <p className="muted">
            Select a segment from the timeline or symbols above to inspect its 3D kinematics.
          </p>
        )}
      </section>
    </aside>
  );
}
