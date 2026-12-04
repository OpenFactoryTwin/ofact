// SPDX-License-Identifier: Apache-2.0
// This file was developed with AI assistance.
/**
 * This file is the entry component of the factory visualization
 * microfrontend.
 *
 * Owns the postMessage bridge to the Dash host (ADR 0003/0004): receives
 * `state:init` / `simulation:frame`, posts `selection:change`,
 * `position:change` (T-0022 drag-to-reposition) and `resize`. Owns the shared
 * view state (snapshot, frame positions, selection) and the 2D/3D toggle
 * (T-0021) + layout reset (T-0022) so switching views never loses state.
 *
 * Usage example: rendered by `main.tsx` inside the `fv-iframe` of the Dash
 * host; exercise the bridge with `public/test-host.html`.
 */

import { useCallback, useEffect, useRef, useState, type CSSProperties } from "react";
import type {
  FactorySnapshot,
  PositionChangeMessage,
  ResizeMessage,
  SelectionChangeMessage,
} from "./types";
import { isFvMessage } from "./types";
import { ANTHRACITE, GREY_PALE, WHITE } from "./theme";
import type { Point } from "./geometry";
import FactoryView2D from "./FactoryView2D";
import FactoryView3D from "./FactoryView3D";

const HOST_ORIGIN = "*";

type ViewMode = "2d" | "3d";

const TOGGLE_STYLE: CSSProperties = {
  color: ANTHRACITE,
  background: WHITE,
  border: `1px solid ${GREY_PALE}`,
  borderRadius: "4px",
  padding: "0.25rem 1rem",
  cursor: "pointer",
};

const TOGGLE_ACTIVE_STYLE: CSSProperties = {
  ...TOGGLE_STYLE,
  color: WHITE,
  background: ANTHRACITE,
};

const RESET_STYLE: CSSProperties = {
  ...TOGGLE_STYLE,
  color: ANTHRACITE,
  background: GREY_PALE,
};

export default function App() {
  const [snapshot, setSnapshot] = useState<FactorySnapshot | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [framePositions, setFramePositions] = useState<
    Record<string, Point> | null
  >(null);
  const [viewMode, setViewMode] = useState<ViewMode>("2d");
  const hostRef = useRef<HTMLDivElement | null>(null);
  // Stationary positions from the last state:init (T-0022): the Reset button
  // restores them locally; resetting sends no bridge message
  const originPositionsRef = useRef<Record<string, Point>>({});

  useEffect(() => {
    const onMessage = (event: MessageEvent) => {
      const msg = event.data;
      if (!isFvMessage(msg)) return;
      if (msg.type === "state:init") {
        setSnapshot(msg.payload.snapshot);
        setFramePositions(null);
        const origins: Record<string, Point> = {};
        for (const m of msg.payload.snapshot.stationary) {
          origins[m.id] = { x: m.x, y: m.y };
        }
        originPositionsRef.current = origins;
      } else if (msg.type === "simulation:frame") {
        console.log("[fv-react] simulation:frame received:", msg.payload.moving.length, "moving");
        const positions: Record<string, Point> = {};
        for (const item of msg.payload.moving) {
          positions[item.id] = { x: item.x, y: item.y };
        }
        setFramePositions(positions);
      }
    };
    window.addEventListener("message", onMessage);
    return () => window.removeEventListener("message", onMessage);
  }, []);

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    const sendResize = (width: number, height: number) => {
      const resizeMsg: ResizeMessage = { type: "resize", payload: { width, height } };
      window.parent.postMessage(resizeMsg, HOST_ORIGIN);
    };
    const observer = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (entry) {
        sendResize(entry.contentRect.width, entry.contentRect.height);
      }
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const sendSelection = (objectId: string | null) => {
    const selectionMsg: SelectionChangeMessage = {
      type: "selection:change",
      payload: { objectId },
    };
    window.parent.postMessage(selectionMsg, HOST_ORIGIN);
  };

  const handleSelect = (id: string) => {
    const nowSelected = selectedId !== id;
    setSelectedId(nowSelected ? id : null);
    sendSelection(nowSelected ? id : null);
  };

  const handleMove = useCallback((id: string, x: number, y: number) => {
    setSnapshot((prev) =>
      prev
        ? {
            ...prev,
            stationary: prev.stationary.map((m) =>
              m.id === id ? { ...m, x, y } : m
            ),
          }
        : prev
    );
  }, []);

  const handleMoveEnd = useCallback((id: string, x: number, y: number) => {
    const positionMsg: PositionChangeMessage = {
      type: "position:change",
      payload: { objectId: id, x, y },
    };
    window.parent.postMessage(positionMsg, HOST_ORIGIN);
  }, []);

  const handleResetLayout = () => {
    setSnapshot((prev) =>
      prev
        ? {
            ...prev,
            stationary: prev.stationary.map((m) => {
              const origin = originPositionsRef.current[m.id];
              return origin ? { ...m, ...origin } : m;
            }),
          }
        : prev
    );
  };

  return (
    <main ref={hostRef}>
      <h1>OFacT Factory Visualization</h1>
      <div style={{ display: "flex", gap: "0.5rem", margin: "0.5rem 0" }}>
        {(["2d", "3d"] as const).map((mode) => (
          <button
            key={mode}
            type="button"
            onClick={() => setViewMode(mode)}
            style={viewMode === mode ? TOGGLE_ACTIVE_STYLE : TOGGLE_STYLE}
          >
            {mode.toUpperCase()}
          </button>
        ))}
        <button type="button" onClick={handleResetLayout} style={RESET_STYLE}>
          ⟳ Reset View
        </button>
      </div>
      {snapshot ? (
        viewMode === "3d" ? (
          <FactoryView3D
            snapshot={snapshot}
            framePositions={framePositions}
            selectedId={selectedId}
            onSelect={handleSelect}
          />
        ) : (
          <FactoryView2D
            snapshot={snapshot}
            framePositions={framePositions}
            selectedId={selectedId}
            onSelect={handleSelect}
            onMove={handleMove}
            onMoveEnd={handleMoveEnd}
          />
        )
      ) : (
        <p>No state model loaded.</p>
      )}
    </main>
  );
}
