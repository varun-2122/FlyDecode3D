export type MovementState = "flight" | "pause";

export interface SimulateRequest {
  message?: string;
  fs?: number;
  cruise_speed?: number;
  pause_duration?: number;
  noise_std?: number;
  drift_bias?: [number, number, number] | null;
  seed?: number | null;
}

export interface AccuracyReport {
  matched: number;
  total: number;
  accuracy: number;
  exact_match: boolean;
  ground_truth_message: string;
}

export interface SessionCreatedResponse {
  session_id: string;
  source: "csv" | "simulator";
  sample_count: number;
  duration: number;
  fs: number | null;
  segment_count: number;
  message: string;
  accuracy: AccuracyReport | null;
}

export interface TrajectoryPoint {
  t: number;
  position: [number, number, number];
  velocity: [number, number, number];
  state: MovementState;
  segment_id: number | null;
  saccade: boolean;
}

export interface TrajectoryResponse {
  session_id: string;
  sample_count: number;
  duration: number;
  points: TrajectoryPoint[];
  true_position: [number, number, number][] | null;
}

export interface SegmentFeatures {
  segment_id: number;
  start_idx: number;
  end_idx: number;
  start_time: number;
  end_time: number;
  duration: number;
  path_length: number;
  net_displacement: number;
  tortuosity: number | null;
  peak_speed: number;
  mean_speed: number;
  azimuth: number;
  elevation: number;
  saccade_count: number;
  symbol: string;
  confidence: number;
}

export interface Saccade {
  saccade_id: number;
  peak_idx: number;
  start_idx: number;
  end_idx: number;
  peak_time: number;
  start_time: number;
  end_time: number;
  duration: number;
  peak_rate: number;
  turn_angle: number;
}

export interface SegmentsResponse {
  session_id: string;
  theta_high: number;
  theta_low: number;
  segments: SegmentFeatures[];
  saccades: Saccade[];
}

export interface DecodedSegment {
  segment_id: number;
  symbol: string;
  confidence: number;
}

export interface DecodedResponse {
  session_id: string;
  message: string;
  symbols: string[];
  segments: DecodedSegment[];
  accuracy: AccuracyReport | null;
}

export interface StreamFrame {
  t: number;
  position: [number, number, number];
  velocity: [number, number, number];
  state: MovementState;
  segment_id: number | null;
  saccade: boolean;
  symbol: string | null;
}
