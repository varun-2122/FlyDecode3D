import { describe, expect, it } from "vitest";
import {
  computeSpeed,
  computeTrajectoryBounds,
  getDisplayFrames,
  radToDeg,
  toThreeDirection,
  toThreePosition,
} from "@/lib/trajectoryMath";
import type { StreamFrame, TrajectoryPoint } from "@/lib/types";

describe("trajectoryMath", () => {
  it("maps Z-up physics coordinates to right-handed Three.js Y-up", () => {
    expect(toThreePosition([1, 2, 3])).toEqual([1, 3, -2]);
    expect(toThreeDirection([0, 3, 4])).toEqual([0, 0.8, -0.6]);
    expect(toThreeDirection([0.0001, 0, 0])).toBeNull();
  });

  it("computes trajectory bounding box center and minimum radius", () => {
    expect(computeTrajectoryBounds([])).toEqual({
      center: [0, 0, 0],
      radius: 1.5,
    });

    const bounds = computeTrajectoryBounds([
      [0, 0, 0],
      [4, 0, 0],
      [4, 2, 2],
    ]);
    expect(bounds.center).toEqual([2, 1, 1]);
    expect(bounds.radius).toBeGreaterThan(2);
  });

  it("selects live frames while streaming and sliced trajectory while paused/complete", () => {
    const traj: TrajectoryPoint[] = [
      { t: 0, position: [0, 0, 0], velocity: [0, 0, 0], state: "pause", segment_id: null, saccade: false },
      { t: 0.1, position: [1, 0, 0], velocity: [1, 0, 0], state: "flight", segment_id: 0, saccade: false },
      { t: 0.2, position: [2, 0, 0], velocity: [1, 0, 0], state: "flight", segment_id: 0, saccade: true },
    ];
    const live: StreamFrame[] = [{ ...traj[0], symbol: null }];

    expect(getDisplayFrames("streaming", live, traj, 0)).toHaveLength(1);
    expect(getDisplayFrames("paused", live, traj, 1)).toHaveLength(2);
    expect(getDisplayFrames("complete", live, traj, 2)).toHaveLength(3);
    expect(getDisplayFrames("idle", [], [], 0)).toEqual([]);
  });

  it("converts radians to degrees and computes Euclidean speed", () => {
    expect(radToDeg(Math.PI / 2)).toBeCloseTo(90);
    expect(computeSpeed([3, 4, 0])).toBeCloseTo(5);
  });
});
