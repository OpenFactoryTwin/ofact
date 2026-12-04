// SPDX-License-Identifier: Apache-2.0
// This file was developed with AI assistance.
/**
 * postMessage contract between the Dash host and the React factory
 * visualization microfrontend (ADR 0003, T-0015).
 *
 * All messages share the shape `{ type, payload }` with `type` as the
 * discriminator. Direction:
 * - `state:init` / `state:update` / `simulation:frame` — Dash → React
 * - `selection:change` / `position:change` / `navigation:request` / `resize` — React → Dash
 *
 * The Dash-side validator (T-0016) mirrors these shapes; keep both in sync.
 */

export type FvMessageType =
  | "state:init"
  | "state:update"
  | "simulation:frame"
  | "selection:change"
  | "position:change"
  | "navigation:request"
  | "resize";

export interface ResourceRect {
  id: string;
  label: string;
  type: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface MovingResource {
  id: string;
  label: string;
  type: string;
  routeOffset: number;
}

export interface FactorySnapshot {
  stationary: ResourceRect[];
  moving: MovingResource[];
}

export interface StateInitMessage {
  type: "state:init";
  payload: {
    stateModelRef: string;
    snapshot: FactorySnapshot;
  };
}

export interface StateUpdateMessage {
  type: "state:update";
  payload: {
    objectId: string;
    changes: Array<{ attribute: string; value: unknown }>;
  };
}

export interface SimulationFrameMessage {
  type: "simulation:frame";
  payload: {
    /** ISO-8601 timestamp of the frame (matches the Dash-side validator). */
    t: string;
    moving: Array<{ id: string; x: number; y: number }>;
  };
}

export interface SelectionChangeMessage {
  type: "selection:change";
  payload: {
    objectId: string | null;
    objectType?: string;
  };
}

export interface PositionChangeMessage {
  type: "position:change";
  payload: {
    objectId: string;
    x: number;
    y: number;
  };
}

export interface NavigationRequestMessage {
  type: "navigation:request";
  payload: {
    view: string;
    params?: Record<string, unknown>;
  };
}

export interface ResizeMessage {
  type: "resize";
  payload: {
    height: number;
    width: number;
  };
}

export type FvMessage =
  | StateInitMessage
  | StateUpdateMessage
  | SimulationFrameMessage
  | SelectionChangeMessage
  | PositionChangeMessage
  | NavigationRequestMessage
  | ResizeMessage;

export function isFvMessage(value: unknown): value is FvMessage {
  if (typeof value !== "object" || value === null) return false;
  const type = (value as { type?: unknown }).type;
  return (
    type === "state:init" ||
    type === "state:update" ||
    type === "simulation:frame" ||
    type === "selection:change" ||
    type === "position:change" ||
    type === "navigation:request" ||
    type === "resize"
  );
}
