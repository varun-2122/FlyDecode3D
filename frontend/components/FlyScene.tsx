"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { GizmoHelper, GizmoViewport, Grid, Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import {
  computeSpeed,
  computeTrajectoryBounds,
  getDisplayFrames,
  toThreeDirection,
  toThreePosition,
  type DisplayFrame,
  type Vec3,
} from "@/lib/trajectoryMath";
import { useStream } from "@/lib/useStream";

const COLOR_PAUSE: [number, number, number] = [0.45, 0.53, 0.65];
const COLOR_FLIGHT: [number, number, number] = [0.22, 0.74, 0.97];
const COLOR_SELECTED: [number, number, number] = [0.98, 0.75, 0.14];
const COLOR_SACCADE: [number, number, number] = [0.96, 0.25, 0.37];

function CameraRig({
  center,
  radius,
  resetSignal,
}: {
  center: Vec3;
  radius: number;
  resetSignal: number;
}) {
  const { camera } = useThree();
  const controlsRef = useRef<OrbitControlsImpl | null>(null);

  useEffect(() => {
    const distance = Math.max(radius * 2.5, 2.2);
    camera.position.set(
      center[0] + distance * 0.78,
      center[1] + distance * 0.65,
      center[2] + distance * 0.85,
    );
    camera.lookAt(center[0], center[1], center[2]);
    if (controlsRef.current) {
      controlsRef.current.target.set(center[0], center[1], center[2]);
      controlsRef.current.update();
    }
  }, [camera, center, radius, resetSignal]);

  return <OrbitControls ref={controlsRef} makeDefault enableDamping dampingFactor={0.08} />;
}

function FlyMarker({ frame }: { frame: DisplayFrame | null }) {
  const lastDirRef = useRef<Vec3>([1, 0, 0]);

  const { position, quaternion, color, isSaccade } = useMemo(() => {
    if (!frame) {
      return {
        position: [0, 0, 0] as Vec3,
        quaternion: new THREE.Quaternion(),
        color: "#64748b",
        isSaccade: false,
      };
    }

    const pos = toThreePosition(frame.position);
    const dir = toThreeDirection(frame.velocity);
    if (dir) {
      lastDirRef.current = dir;
    }

    const targetDir = new THREE.Vector3(...lastDirRef.current).normalize();
    const quat = new THREE.Quaternion().setFromUnitVectors(
      new THREE.Vector3(0, 1, 0),
      targetDir,
    );

    const markerColor = frame.saccade
      ? "#f43f5e"
      : frame.state === "flight"
        ? "#38bdf8"
        : "#94a3b8";

    return {
      position: pos,
      quaternion: quat,
      color: markerColor,
      isSaccade: frame.saccade,
    };
  }, [frame]);

  if (!frame) return null;

  return (
    <group position={position} quaternion={quaternion}>
      {/* Oriented fly body cone */}
      <mesh>
        <coneGeometry args={[0.045, 0.14, 14]} />
        <meshStandardMaterial
          color={color}
          emissive={color}
          emissiveIntensity={isSaccade ? 0.8 : 0.35}
          roughness={0.25}
          metalness={0.15}
        />
      </mesh>
      {/* Left & right translucent wings */}
      <mesh position={[0.05, -0.01, 0]} rotation={[0.15, 0, -0.35]}>
        <boxGeometry args={[0.09, 0.04, 0.008]} />
        <meshStandardMaterial color="#e2e8f0" transparent opacity={0.65} />
      </mesh>
      <mesh position={[-0.05, -0.01, 0]} rotation={[0.15, 0, 0.35]}>
        <boxGeometry args={[0.09, 0.04, 0.008]} />
        <meshStandardMaterial color="#e2e8f0" transparent opacity={0.65} />
      </mesh>
    </group>
  );
}

export default function FlyScene() {
  const {
    status,
    trajectory,
    liveFrames,
    truePosition,
    saccades,
    cursorIndex,
    selectedSegmentId,
  } = useStream();

  const [showGroundTruth, setShowGroundTruth] = useState(true);
  const [resetSignal, setResetSignal] = useState(0);

  const displayFrames = useMemo(
    () => getDisplayFrames(status, liveFrames, trajectory, cursorIndex),
    [status, liveFrames, trajectory, cursorIndex],
  );

  const currentFrame =
    displayFrames.length > 0 ? displayFrames[displayFrames.length - 1] : null;

  const fullGhostPoints = useMemo(
    () => trajectory.map((pt) => toThreePosition(pt.position)),
    [trajectory],
  );

  const truePathPoints = useMemo(
    () => (truePosition ? truePosition.map((pt) => toThreePosition(pt)) : []),
    [truePosition],
  );

  const { activePoints, activeColors } = useMemo(() => {
    const pts: Vec3[] = [];
    const cols: [number, number, number][] = [];

    for (const frame of displayFrames) {
      pts.push(toThreePosition(frame.position));
      if (frame.saccade) {
        cols.push(COLOR_SACCADE);
      } else if (
        selectedSegmentId !== null &&
        frame.segment_id === selectedSegmentId
      ) {
        cols.push(COLOR_SELECTED);
      } else if (frame.state === "flight") {
        cols.push(COLOR_FLIGHT);
      } else {
        cols.push(COLOR_PAUSE);
      }
    }
    return { activePoints: pts, activeColors: cols };
  }, [displayFrames, selectedSegmentId]);

  const visibleSaccades = useMemo(() => {
    const visibleCount = displayFrames.length;
    return saccades
      .filter((sac) => sac.peak_idx < visibleCount && trajectory[sac.peak_idx])
      .map((sac) => ({
        id: sac.saccade_id,
        position: toThreePosition(trajectory[sac.peak_idx].position),
      }));
  }, [displayFrames.length, saccades, trajectory]);

  const bounds = useMemo(() => {
    const sourcePts = fullGhostPoints.length > 0 ? fullGhostPoints : activePoints;
    return computeTrajectoryBounds(sourcePts);
  }, [fullGhostPoints, activePoints]);

  const currentSpeed = currentFrame ? computeSpeed(currentFrame.velocity) : 0;

  return (
    <div className="scene-shell">
      <div className="scene-hud-top">
        <div className="telemetry-bar">
          <span className="telemetry-pill">
            t = <strong>{currentFrame ? currentFrame.t.toFixed(2) : "0.00"}s</strong>
          </span>
          <span className="telemetry-pill">
            pos ={" "}
            <strong>
              {currentFrame
                ? `(${currentFrame.position.map((n) => n.toFixed(2)).join(", ")})`
                : "(0.00, 0.00, 0.00)"}
            </strong>
          </span>
          <span className="telemetry-pill">
            speed = <strong>{currentSpeed.toFixed(2)} m/s</strong>
          </span>
          {currentFrame && (
            <span
              className={`state-badge ${
                currentFrame.saccade
                  ? "badge-saccade"
                  : currentFrame.state === "flight"
                    ? "badge-flight"
                    : "badge-pause"
              }`}
            >
              {currentFrame.saccade
                ? "SACCADE"
                : currentFrame.state === "flight"
                  ? `FLIGHT #${currentFrame.segment_id ?? "-"}`
                  : "PAUSE"}
            </span>
          )}
        </div>

        <div className="scene-actions">
          {truePathPoints.length >= 2 && (
            <button
              type="button"
              className={`btn-chip ${showGroundTruth ? "btn-chip-active" : ""}`}
              onClick={() => setShowGroundTruth((v) => !v)}
            >
              Ground Truth
            </button>
          )}
          <button
            type="button"
            className="btn-chip"
            onClick={() => setResetSignal((n) => n + 1)}
          >
            Reset View
          </button>
        </div>
      </div>

      {trajectory.length === 0 && (
        <div className="scene-empty-overlay">
          <p className="empty-title">3D Trajectory Viewport</p>
          <p className="empty-sub">
            Click <strong>Simulate fly</strong> or upload a velocity CSV to stream live 3D flight paths and saccades.
          </p>
        </div>
      )}

      <Canvas camera={{ fov: 45, near: 0.01, far: 500 }}>
        <color attach="background" args={["#070b12"]} />
        <ambientLight intensity={0.7} />
        <directionalLight position={[6, 10, 8]} intensity={1.1} />

        <CameraRig
          center={bounds.center}
          radius={bounds.radius}
          resetSignal={resetSignal}
        />

        <Grid
          position={[bounds.center[0], 0, bounds.center[2]]}
          args={[20, 20]}
          cellSize={0.25}
          cellThickness={0.5}
          cellColor="#1e293b"
          sectionSize={1}
          sectionThickness={1}
          sectionColor="#334155"
          fadeDistance={18}
          infiniteGrid
        />

        {/* Faint context path once session loads */}
        {fullGhostPoints.length >= 2 && (
          <Line
            points={fullGhostPoints}
            color="#334155"
            lineWidth={1}
            transparent
            opacity={0.35}
          />
        )}

        {/* Optional ground-truth trajectory overlay for simulator sessions */}
        {showGroundTruth && truePathPoints.length >= 2 && (
          <Line
            points={truePathPoints}
            color="#34d399"
            lineWidth={1.5}
            dashed
            dashSize={0.08}
            gapSize={0.05}
            transparent
            opacity={0.65}
          />
        )}

        {/* Live reconstructed trajectory colored by pause / flight / selected / saccade */}
        {activePoints.length >= 2 && (
          <Line
            points={activePoints}
            vertexColors={activeColors}
            lineWidth={3}
          />
        )}

        {/* Saccade peak markers */}
        {visibleSaccades.map((sac) => (
          <mesh key={sac.id} position={sac.position}>
            <sphereGeometry args={[0.032, 12, 12]} />
            <meshStandardMaterial
              color="#f43f5e"
              emissive="#f43f5e"
              emissiveIntensity={0.7}
            />
          </mesh>
        ))}

        <FlyMarker frame={currentFrame} />

        <GizmoHelper alignment="bottom-right" margin={[72, 72]}>
          <GizmoViewport
            axisColors={["#ef4444", "#22c55e", "#3b82f6"]}
            labelColor="#f8fafc"
          />
        </GizmoHelper>
      </Canvas>

      <div className="scene-legend">
        <span><i className="dot dot-flight" /> Flight</span>
        <span><i className="dot dot-saccade" /> Saccade</span>
        <span><i className="dot dot-pause" /> Pause</span>
        <span><i className="dot dot-selected" /> Selected</span>
        {truePathPoints.length >= 2 && (
          <span><i className="dot dot-truth" /> Ground Truth</span>
        )}
      </div>
    </div>
  );
}
