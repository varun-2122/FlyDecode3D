"use client";

import { useMemo } from "react";
import { useStream } from "@/lib/useStream";

const SPEED_OPTIONS = [0.25, 0.5, 1, 2, 5];

export default function Timeline() {
  const {
    sessionId,
    status,
    speed,
    duration,
    trajectory,
    segments,
    saccades,
    cursorIndex,
    thetaHigh,
    thetaLow,
    selectedSegmentId,
    setSpeed,
    seekToFrame,
    stopStream,
    replayStream,
  } = useStream();

  const totalSamples = trajectory.length;
  const currentTime = useMemo(() => {
    if (totalSamples === 0) return 0;
    const idx = Math.min(Math.max(cursorIndex, 0), totalSamples - 1);
    return trajectory[idx].t;
  }, [trajectory, totalSamples, cursorIndex]);

  const safeDuration = duration > 0 ? duration : 1;
  const playheadPct = Math.min((currentTime / safeDuration) * 100, 100);

  return (
    <section className="panel timeline-panel">
      <div className="timeline-header">
        <div className="timeline-controls">
          {status === "streaming" ? (
            <button
              type="button"
              className="btn-secondary"
              onClick={stopStream}
            >
              Pause
            </button>
          ) : (
            <button
              type="button"
              className="btn-secondary"
              onClick={replayStream}
              disabled={!sessionId || status === "loading"}
            >
              {status === "paused" ? "Replay" : "Play Stream"}
            </button>
          )}

          <div className="speed-group" role="group" aria-label="Playback speed">
            {SPEED_OPTIONS.map((opt) => (
              <button
                key={opt}
                type="button"
                className={`btn-chip ${speed === opt ? "btn-chip-active" : ""}`}
                onClick={() => setSpeed(opt)}
              >
                {opt}x
              </button>
            ))}
          </div>
        </div>

        <div className="timeline-meta">
          <span className="mono">
            {currentTime.toFixed(2)}s / {duration.toFixed(2)}s
          </span>
          {thetaHigh !== null && thetaLow !== null && (
            <span className="threshold-pill mono">
              θ_high={thetaHigh.toFixed(3)} · θ_low={thetaLow.toFixed(3)} m/s
            </span>
          )}
        </div>
      </div>

      {/* Segment track */}
      <div className="track-container" aria-label="Segment timeline">
        <div className="track-bar">
          {segments.map((seg) => {
            const leftPct = (seg.start_time / safeDuration) * 100;
            const widthPct = Math.max(
              ((seg.end_time - seg.start_time) / safeDuration) * 100,
              1.6,
            );
            const isSelected = selectedSegmentId === seg.segment_id;

            return (
              <button
                key={seg.segment_id}
                type="button"
                title={`Segment #${seg.segment_id} · "${seg.symbol}" (${seg.start_time.toFixed(2)}s–${seg.end_time.toFixed(2)}s)`}
                className={`track-segment ${isSelected ? "track-segment-selected" : ""}`}
                style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                onClick={() => seekToFrame(seg.end_idx - 1)}
              >
                <span>{seg.symbol === " " ? "␣" : seg.symbol}</span>
              </button>
            );
          })}

          {saccades.map((sac) => {
            const leftPct = (sac.peak_time / safeDuration) * 100;
            return (
              <span
                key={sac.saccade_id}
                title={`Saccade #${sac.saccade_id} @ ${sac.peak_time.toFixed(2)}s`}
                className="track-saccade"
                style={{ left: `${leftPct}%` }}
              />
            );
          })}

          {totalSamples > 0 && (
            <div className="track-playhead" style={{ left: `${playheadPct}%` }} />
          )}
        </div>

        <input
          type="range"
          className="timeline-scrubber"
          aria-label="Scrub trajectory frame"
          min={0}
          max={Math.max(totalSamples - 1, 0)}
          value={Math.min(cursorIndex, Math.max(totalSamples - 1, 0))}
          disabled={totalSamples === 0}
          onChange={(e) => seekToFrame(Number(e.target.value))}
        />
      </div>
    </section>
  );
}
