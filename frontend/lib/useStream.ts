"use client";

import { create } from "zustand";
import type {
  AccuracyReport,
  DecodedResponse,
  Saccade,
  SegmentFeatures,
  SegmentsResponse,
  SessionCreatedResponse,
  SimulateRequest,
  StreamFrame,
  TrajectoryPoint,
  TrajectoryResponse,
} from "@/lib/types";

export const DEFAULT_API_BASE =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export function toWebSocketBase(httpBase: string): string {
  const trimmed = httpBase.replace(/\/+$/, "");
  if (trimmed.startsWith("https://")) {
    return `wss://${trimmed.slice("https://".length)}`;
  }
  if (trimmed.startsWith("http://")) {
    return `ws://${trimmed.slice("http://".length)}`;
  }
  return trimmed;
}

export type StreamStatus =
  | "idle"
  | "loading"
  | "streaming"
  | "paused"
  | "complete"
  | "error";

export interface FlyState {
  sessionId: string | null;
  source: "csv" | "simulator" | null;
  status: StreamStatus;
  error: string | null;
  speed: number;
  duration: number;
  trajectory: TrajectoryPoint[];
  truePosition: [number, number, number][] | null;
  liveFrames: StreamFrame[];
  cursorIndex: number;
  segments: SegmentFeatures[];
  saccades: Saccade[];
  thetaHigh: number | null;
  thetaLow: number | null;
  liveSymbols: string[];
  finalDecodedMessage: string;
  accuracy: AccuracyReport | null;
  selectedSegmentId: number | null;

  setSpeed: (speed: number) => void;
  selectSegment: (segmentId: number | null) => void;
  seekToFrame: (index: number) => void;
  stopStream: () => void;
  replayStream: () => void;
  simulateSession: (params?: SimulateRequest) => Promise<void>;
  uploadCsv: (file: File, fs?: number) => Promise<void>;
  reset: () => void;
}

let activeSocket: WebSocket | null = null;

function closeActiveSocket(): void {
  if (activeSocket !== null) {
    activeSocket.onopen = null;
    activeSocket.onmessage = null;
    activeSocket.onerror = null;
    activeSocket.onclose = null;
    activeSocket.close();
    activeSocket = null;
  }
}

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { detail?: string };
    if (body && typeof body.detail === "string") {
      return body.detail;
    }
  } catch {
    // Ignore non-JSON error bodies and fall back to status text.
  }
  return `Request failed (${res.status} ${res.statusText})`;
}

async function fetchSessionDetails(
  sessionId: string,
  apiBase: string = DEFAULT_API_BASE,
): Promise<{
  traj: TrajectoryResponse;
  segs: SegmentsResponse;
  decoded: DecodedResponse;
}> {
  const [trajRes, segRes, decRes] = await Promise.all([
    fetch(`${apiBase}/api/sessions/${sessionId}/trajectory`),
    fetch(`${apiBase}/api/sessions/${sessionId}/segments`),
    fetch(`${apiBase}/api/sessions/${sessionId}/decoded`),
  ]);

  if (!trajRes.ok) throw new Error(await parseErrorDetail(trajRes));
  if (!segRes.ok) throw new Error(await parseErrorDetail(segRes));
  if (!decRes.ok) throw new Error(await parseErrorDetail(decRes));

  const [traj, segs, decoded] = (await Promise.all([
    trajRes.json(),
    segRes.json(),
    decRes.json(),
  ])) as [TrajectoryResponse, SegmentsResponse, DecodedResponse];

  return { traj, segs, decoded };
}

async function hydrateAndStream(
  created: SessionCreatedResponse,
  speed: number,
): Promise<void> {
  const { traj, segs, decoded } = await fetchSessionDetails(created.session_id);

  useFlyStore.setState({
    sessionId: created.session_id,
    source: created.source,
    duration: traj.duration,
    trajectory: traj.points,
    truePosition: created.source === "simulator" ? traj.true_position : null,
    segments: segs.segments,
    saccades: segs.saccades,
    thetaHigh: segs.theta_high,
    thetaLow: segs.theta_low,
    finalDecodedMessage: decoded.message,
    accuracy: created.source === "simulator" ? decoded.accuracy : null,
  });

  openStreamConnection(created.session_id, speed);
}

function openStreamConnection(sessionId: string, speed: number): void {
  closeActiveSocket();

  if (typeof WebSocket === "undefined") {
    return;
  }

  const wsUrl = `${toWebSocketBase(DEFAULT_API_BASE)}/ws/stream/${sessionId}?speed=${speed}`;
  const ws = new WebSocket(wsUrl);
  activeSocket = ws;

  useFlyStore.setState({
    status: "streaming",
    liveFrames: [],
    liveSymbols: [],
    cursorIndex: 0,
    error: null,
  });

  ws.onmessage = (event: MessageEvent<string>) => {
    if (activeSocket !== ws) return;

    const frame = JSON.parse(event.data) as StreamFrame;
    useFlyStore.setState((state) => {
      const nextFrames = [...state.liveFrames, frame];
      const nextSymbols =
        frame.symbol !== null
          ? [...state.liveSymbols, frame.symbol]
          : state.liveSymbols;

      return {
        liveFrames: nextFrames,
        liveSymbols: nextSymbols,
        cursorIndex: nextFrames.length - 1,
      };
    });
  };

  ws.onerror = () => {
    if (activeSocket !== ws) return;
    activeSocket = null;
    useFlyStore.setState({
      status: "error",
      error: "WebSocket stream error.",
    });
  };

  ws.onclose = (event: CloseEvent) => {
    if (activeSocket !== ws) return;
    activeSocket = null;
    useFlyStore.setState((state) => ({
      status: event.code === 1000 || state.liveFrames.length > 0 ? "complete" : "error",
      error:
        event.code === 1000 || state.liveFrames.length > 0
          ? state.error
          : `Stream closed unexpectedly (code ${event.code}).`,
    }));
  };
}

const INITIAL_STATE = {
  sessionId: null,
  source: null,
  status: "idle" as StreamStatus,
  error: null,
  speed: 1.0,
  duration: 0,
  trajectory: [] as TrajectoryPoint[],
  truePosition: null as [number, number, number][] | null,
  liveFrames: [] as StreamFrame[],
  cursorIndex: 0,
  segments: [] as SegmentFeatures[],
  saccades: [] as Saccade[],
  thetaHigh: null as number | null,
  thetaLow: null as number | null,
  liveSymbols: [] as string[],
  finalDecodedMessage: "",
  accuracy: null as AccuracyReport | null,
  selectedSegmentId: null as number | null,
};

export const useFlyStore = create<FlyState>((set, get) => ({
  ...INITIAL_STATE,

  setSpeed: (speed: number) => {
    const clamped = Math.min(Math.max(speed, 0.1), 50);
    set({ speed: clamped });
  },

  selectSegment: (segmentId: number | null) => {
    set({ selectedSegmentId: segmentId });
  },

  seekToFrame: (index: number) => {
    const { trajectory, segments } = get();
    if (trajectory.length === 0) return;

    closeActiveSocket();
    const clampedIdx = Math.min(Math.max(index, 0), trajectory.length - 1);
    const point = trajectory[clampedIdx];
    const symbolsAtCursor = segments
      .filter((seg) => seg.end_idx - 1 <= clampedIdx)
      .map((seg) => seg.symbol);

    set({
      status: "paused",
      cursorIndex: clampedIdx,
      selectedSegmentId: point.segment_id,
      liveSymbols: symbolsAtCursor,
    });
  },

  stopStream: () => {
    closeActiveSocket();
    set((state) => ({
      status: state.trajectory.length > 0 ? "paused" : "idle",
    }));
  },

  replayStream: () => {
    const { sessionId, speed } = get();
    if (!sessionId) return;
    openStreamConnection(sessionId, speed);
  },

  simulateSession: async (params?: SimulateRequest) => {
    closeActiveSocket();
    set({ status: "loading", error: null, selectedSegmentId: null });

    try {
      const res = await fetch(`${DEFAULT_API_BASE}/api/sessions/simulate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(params ?? {}),
      });
      if (!res.ok) throw new Error(await parseErrorDetail(res));

      const created = (await res.json()) as SessionCreatedResponse;
      await hydrateAndStream(created, get().speed);
    } catch (err) {
      set({
        status: "error",
        error: err instanceof Error ? err.message : "Failed to simulate fly session.",
      });
    }
  },

  uploadCsv: async (file: File, fs?: number) => {
    closeActiveSocket();
    set({ status: "loading", error: null, selectedSegmentId: null });

    try {
      const formData = new FormData();
      formData.append("file", file);
      if (fs !== undefined && Number.isFinite(fs) && fs > 0) {
        formData.append("fs", String(fs));
      }

      const res = await fetch(`${DEFAULT_API_BASE}/api/sessions`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) throw new Error(await parseErrorDetail(res));

      const created = (await res.json()) as SessionCreatedResponse;
      await hydrateAndStream(created, get().speed);
    } catch (err) {
      set({
        status: "error",
        error: err instanceof Error ? err.message : "Failed to upload CSV.",
      });
    }
  },

  reset: () => {
    closeActiveSocket();
    set(INITIAL_STATE);
  },
}));

export function useStream(): FlyState {
  return useFlyStore();
}
