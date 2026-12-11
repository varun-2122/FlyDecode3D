import type { Metadata } from "next";
import type { ReactNode } from "react";
import "@/app/globals.css";

export const metadata: Metadata = {
  title: "FlyDecode3D — Live 3D Trajectory & Behavior Decoder",
  description:
    "Real-time 3D trajectory reconstruction, adaptive segmentation, saccade detection, and message decoding for fly flight vectors.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
