"use client";

import dynamic from "next/dynamic";
import DecodedPanel from "@/components/DecodedPanel";
import Timeline from "@/components/Timeline";

const FlyScene = dynamic(() => import("@/components/FlyScene"), {
  ssr: false,
  loading: () => (
    <div className="scene-shell">
      <div className="scene-empty-overlay">
        <p className="empty-title">Loading 3D Renderer…</p>
      </div>
    </div>
  ),
});

export default function HomePage() {
  return (
    <main className="app-shell">
      <header className="app-header">
        <div>
          <h1>FlyDecode3D</h1>
          <p>
            Real-time 3D trajectory reconstruction, adaptive segmentation, saccade detection &amp; decoding
          </p>
        </div>
      </header>

      <div className="workspace-grid">
        <div className="main-column">
          <FlyScene />
          <Timeline />
        </div>
        <DecodedPanel />
      </div>
    </main>
  );
}
