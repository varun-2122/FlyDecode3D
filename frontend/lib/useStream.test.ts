import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { toWebSocketBase, useFlyStore } from "@/lib/useStream";

class MockWebSocket {
  static instances: MockWebSocket[] = [];
  url: string;
  onopen: ((ev: Event) => void) | null = null;
  onmessage: ((ev: MessageEvent<string>) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;
  onclose: ((ev: CloseEvent) => void) | null = null;
  closed = false;

  constructor(url: string) {
    this.url = url;
    MockWebSocket.instances.push(this);
  }

  emitMessage(data: unknown): void {
    this.onmessage?.({ data: JSON.stringify(data) } as MessageEvent<string>);
  }

  emitClose(code = 1000): void {
    this.onclose?.({ code } as CloseEvent);
  }

  close(): void {
    this.closed = true;
  }
}

function makeMockFetch(source: "simulator" | "csv") {
  return vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);

    if (url.endsWith("/api/sessions/simulate") || url.endsWith("/api/sessions")) {
      return new Response(
        JSON.stringify({
          session_id: "sess123",
          source,
          sample_count: 3,
          duration: 0.2,
          fs: 100.0,
          segment_count: 2,
          message: "AB",
          accuracy:
            source === "simulator"
              ? {
                  matched: 2,
                  total: 2,
                  accuracy: 1.0,
                  exact_match: true,
                  ground_truth_message: "AB",
                }
              : null,
        }),
        { status: 201 },
      );
    }

    if (url.endsWith("/trajectory")) {
      return new Response(
        JSON.stringify({
          session_id: "sess123",
          sample_count: 3,
          duration: 0.2,
          points: [
            {
              t: 0.0,
              position: [0, 0, 0],
              velocity: [0, 0, 0],
              state: "pause",
              segment_id: null,
              saccade: false,
            },
            {
              t: 0.1,
              position: [0.1, 0, 0],
              velocity: [1, 0, 0],
              state: "flight",
              segment_id: 0,
              saccade: false,
            },
            {
              t: 0.2,
              position: [0.1, 0.2, 0],
              velocity: [0, 1, 0],
              state: "flight",
              segment_id: 1,
              saccade: true,
            },
          ],
          true_position:
            source === "simulator"
              ? [
                  [0, 0, 0],
                  [0.1, 0, 0],
                  [0.1, 0.2, 0],
                ]
              : null,
        }),
        { status: 200 },
      );
    }

    if (url.endsWith("/segments")) {
      return new Response(
        JSON.stringify({
          session_id: "sess123",
          theta_high: 0.2,
          theta_low: 0.08,
          segments: [
            {
              segment_id: 0,
              start_idx: 1,
              end_idx: 2,
              start_time: 0.1,
              end_time: 0.1,
              duration: 0.0,
              path_length: 0.1,
              net_displacement: 0.1,
              tortuosity: 1.0,
              peak_speed: 1.0,
              mean_speed: 1.0,
              azimuth: 0.0,
              elevation: 0.0,
              saccade_count: 0,
              symbol: "A",
              confidence: 1.0,
            },
            {
              segment_id: 1,
              start_idx: 2,
              end_idx: 3,
              start_time: 0.2,
              end_time: 0.2,
              duration: 0.0,
              path_length: 0.2,
              net_displacement: 0.2,
              tortuosity: 1.0,
              peak_speed: 1.0,
              mean_speed: 1.0,
              azimuth: 1.57,
              elevation: 0.0,
              saccade_count: 1,
              symbol: "B",
              confidence: 1.0,
            },
          ],
          saccades: [],
        }),
        { status: 200 },
      );
    }

    if (url.endsWith("/decoded")) {
      return new Response(
        JSON.stringify({
          session_id: "sess123",
          message: "AB",
          symbols: ["A", "B"],
          segments: [
            { segment_id: 0, symbol: "A", confidence: 1.0 },
            { segment_id: 1, symbol: "B", confidence: 1.0 },
          ],
          accuracy:
            source === "simulator"
              ? {
                  matched: 2,
                  total: 2,
                  accuracy: 1.0,
                  exact_match: true,
                  ground_truth_message: "AB",
                }
              : null,
        }),
        { status: 200 },
      );
    }

    return new Response("Not Found", { status: 404 });
  });
}

describe("useStream / useFlyStore", () => {
  beforeEach(() => {
    MockWebSocket.instances = [];
    useFlyStore.getState().reset();
    vi.stubGlobal("WebSocket", MockWebSocket);
  });

  afterEach(() => {
    useFlyStore.getState().reset();
    vi.unstubAllGlobals();
  });

  it("derives ws/wss URLs cleanly", () => {
    expect(toWebSocketBase("http://localhost:8000/")).toBe("ws://localhost:8000");
    expect(toWebSocketBase("https://fly.example.com")).toBe("wss://fly.example.com");
  });

  it("simulates a session and accumulates live WebSocket frames and symbols", async () => {
    vi.stubGlobal("fetch", makeMockFetch("simulator"));

    await useFlyStore.getState().simulateSession({ message: "AB" });

    expect(MockWebSocket.instances).toHaveLength(1);
    const ws = MockWebSocket.instances[0];
    expect(ws.url).toContain("/ws/stream/sess123?speed=1");
    expect(useFlyStore.getState().status).toBe("streaming");

    ws.emitMessage({
      t: 0.0,
      position: [0, 0, 0],
      velocity: [0, 0, 0],
      state: "pause",
      segment_id: null,
      saccade: false,
      symbol: null,
    });
    ws.emitMessage({
      t: 0.1,
      position: [0.1, 0, 0],
      velocity: [1, 0, 0],
      state: "flight",
      segment_id: 0,
      saccade: false,
      symbol: "A",
    });
    ws.emitMessage({
      t: 0.2,
      position: [0.1, 0.2, 0],
      velocity: [0, 1, 0],
      state: "flight",
      segment_id: 1,
      saccade: true,
      symbol: "B",
    });
    ws.emitClose(1000);

    const state = useFlyStore.getState();
    expect(state.status).toBe("complete");
    expect(state.liveFrames).toHaveLength(3);
    expect(state.liveSymbols).toEqual(["A", "B"]);
    expect(state.cursorIndex).toBe(2);
    expect(state.accuracy?.exact_match).toBe(true);
    expect(state.truePosition).toHaveLength(3);
  });

  it("uploads CSV with optional fs and clears simulator-only ground truth", async () => {
    const fetchMock = makeMockFetch("csv");
    vi.stubGlobal("fetch", fetchMock);

    const file = new File(["vx,vy,vz\n0,0,0\n"], "test.csv", { type: "text/csv" });
    await useFlyStore.getState().uploadCsv(file, 200);

    const state = useFlyStore.getState();
    expect(state.source).toBe("csv");
    expect(state.truePosition).toBeNull();
    expect(state.accuracy).toBeNull();
    expect(fetchMock).toHaveBeenCalled();
  });

  it("seeks to a specific frame and syncs symbols up to that cursor", async () => {
    vi.stubGlobal("fetch", makeMockFetch("simulator"));
    await useFlyStore.getState().simulateSession({ message: "AB" });
    const ws = MockWebSocket.instances[0];

    useFlyStore.getState().seekToFrame(1);

    const state = useFlyStore.getState();
    expect(ws.closed).toBe(true);
    expect(state.status).toBe("paused");
    expect(state.cursorIndex).toBe(1);
    expect(state.selectedSegmentId).toBe(0);
    expect(state.liveSymbols).toEqual(["A"]);
  });

  it("handles API errors and speed clamping", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ detail: "Missing fs" }), { status: 400 })),
    );

    const file = new File(["vx,vy,vz\n0,0,0\n"], "bad.csv", { type: "text/csv" });
    await useFlyStore.getState().uploadCsv(file);

    expect(useFlyStore.getState().status).toBe("error");
    expect(useFlyStore.getState().error).toBe("Missing fs");

    useFlyStore.getState().setSpeed(100);
    expect(useFlyStore.getState().speed).toBe(50);
    useFlyStore.getState().setSpeed(0);
    expect(useFlyStore.getState().speed).toBe(0.1);
  });
});
