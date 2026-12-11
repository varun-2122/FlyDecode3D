import type { StreamFrame, TrajectoryPoint } from "@/lib/types";

export type Vec3 = [number, number, number];

/**
 * Convert Z-up physics coordinates (x East, y North, z Up)
 * to right-handed Three.js Y-up coordinates (x East, z Up, -y North).
 */
export function toThreePosition(point: Vec3): Vec3 {
  return [point[0], point[2], -point[1]];
}

/**
 * Normalize a Z-up velocity vector into a unit Three.js direction vector.
 * Returns null when speed is below `minSpeed`.
 */
export function toThreeDirection(
  velocity: Vec3,
  minSpeed = 1e-3,
): Vec3 | null {
  const [vx, vy, vz] = velocity;
  const speed = Math.hypot(vx, vy, vz);
  if (!Number.isFinite(speed) || speed < minSpeed) {
    return null;
  }
  return [vx / speed, vz / speed, -vy / speed];
}

export function computeTrajectoryBounds(points: Vec3[]): {
  center: Vec3;
  radius: number;
} {
  if (points.length === 0) {
    return { center: [0, 0, 0], radius: 1.5 };
  }

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (const [x, y, z] of points) {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (z < minZ) minZ = z;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (z > maxZ) maxZ = z;
  }

  const center: Vec3 = [
    0.5 * (minX + maxX),
    0.5 * (minY + maxY),
    0.5 * (minZ + maxZ),
  ];
  const span = Math.hypot(maxX - minX, maxY - minY, maxZ - minZ);
  return { center, radius: Math.max(span * 0.5, 0.8) };
}

export type DisplayFrame = Pick<
  TrajectoryPoint,
  "t" | "position" | "velocity" | "state" | "segment_id" | "saccade"
>;

export function getDisplayFrames(
  status: string,
  liveFrames: StreamFrame[],
  trajectory: TrajectoryPoint[],
  cursorIndex: number,
): DisplayFrame[] {
  if (status === "streaming") {
    return liveFrames;
  }
  if (trajectory.length === 0) {
    return [];
  }
  const end = Math.min(Math.max(cursorIndex + 1, 1), trajectory.length);
  return trajectory.slice(0, end);
}

export function radToDeg(radians: number): number {
  return (radians * 180) / Math.PI;
}

export function computeSpeed(velocity: Vec3): number {
  return Math.hypot(velocity[0], velocity[1], velocity[2]);
}
