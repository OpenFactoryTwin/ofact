// SPDX-License-Identifier: Apache-2.0
// This file was developed with AI assistance.
/**
 * This file is the 3D view of the factory visualization microfrontend.
 *
 * Parity port of `physical_model/panel.py:make_3d_view()` /
 * `make_3d_sim_view()` (T-0021, ADR 0004): stationary resources render as
 * flat footprint boxes, moving resources as octahedron markers; labels use
 * drei `Html` so no webfont is fetched. Factory coordinates map to the
 * ground plane (x east, factory-y as depth), markers hover at the same
 * heights as the legacy Scatter3d view (0.5 / 1.0).
 *
 * Usage example (see `App.tsx`):
 *   <FactoryView3D snapshot={snapshot} framePositions={framePositions}
 *     selectedId={null} onSelect={(id) => console.log(id)} />
 */

import { useMemo, type CSSProperties } from "react";
import { Canvas } from "@react-three/fiber";
import { Html, OrbitControls } from "@react-three/drei";
import {
  ANTHRACITE,
  BG_PLOT,
  GREY_PALE,
  TYPE_COLORS,
  TYPE_DEFAULT,
  VEHICLE_COLORS,
  VEHICLE_DEFAULT,
  WHITE,
} from "./theme";
import { center, computeExtents, resolveMovingItems, type Point } from "./geometry";
import type { FactorySnapshot } from "./types";

const STAGE_HEIGHT = 420; // parity with the legacy physical_model 3D graph height

const HTML_LABEL_STYLE: CSSProperties = {
  color: WHITE,
  fontWeight: "bold",
  fontSize: 10,
  whiteSpace: "nowrap",
  fontFamily: "inherit",
  textShadow: `0 1px 2px ${ANTHRACITE}`,
  pointerEvents: "none",
};

interface FactoryView3DProps {
  snapshot: FactorySnapshot;
  framePositions: Record<string, Point> | null;
  selectedId: string | null;
  onSelect: (id: string) => void;
}

export default function FactoryView3D({
  snapshot,
  framePositions,
  selectedId,
  onSelect,
}: FactoryView3DProps) {
  const { stationary } = snapshot;
  const movingItems = useMemo(
    () => resolveMovingItems(snapshot, framePositions),
    [snapshot, framePositions]
  );
  const { minX, maxX, minY, maxY } = useMemo(
    () => computeExtents(stationary),
    [stationary]
  );
  const cx = (minX + maxX) / 2;
  const cz = (minY + maxY) / 2;
  const span = Math.max(maxX - minX, maxY - minY, 10);
  const dist = span * 1.8;
  const cameraPosition: [number, number, number] = [
    cx,
    dist * 0.8,
    cz + dist * 0.7,
  ];

  // Visual sizes anchor to the typical stationary footprint so markers,
  // heights and labels stay proportionate at any coordinate scale.
  const refSize = useMemo(() => {
    if (stationary.length === 0) return 2;
    const sizes = stationary
      .map((m) => Math.max(m.w, m.h, 0.001))
      .sort((a, b) => a - b);
    const mid = Math.floor(sizes.length / 2);
    return sizes.length % 2 === 1
      ? sizes[mid]
      : (sizes[mid - 1] + sizes[mid]) / 2;
  }, [stationary]);
  const boxH = refSize * 0.5;
  const markerR = refSize * 0.45;

  return (
    <div
      style={{
        height: STAGE_HEIGHT,
        width: "100%",
        backgroundColor: BG_PLOT,
        border: `1px solid ${GREY_PALE}`,
        borderRadius: "4px",
      }}
    >
      <Canvas camera={{ position: cameraPosition, fov: 45 }}>
        <color attach="background" args={[ANTHRACITE]} />
        {stationary.map((m) => {
          const c = center(m);
          const isSelected = selectedId === m.id;
          const w = Math.max(m.w, 0.5);
          const h = Math.max(m.h, 0.5);
          return (
            <group
              key={m.id}
              position={[c.x, boxH / 2, c.y]}
              onClick={() => onSelect(m.id)}
            >
              <mesh>
                <boxGeometry args={[w, boxH, h]} />
                <meshBasicMaterial
                  color={TYPE_COLORS[m.type] ?? TYPE_DEFAULT}
                />
              </mesh>
              {isSelected ? (
                <mesh scale={1.08}>
                  <boxGeometry args={[w, boxH, h]} />
                  <meshBasicMaterial color={WHITE} wireframe />
                </mesh>
              ) : null}
              <Html position={[0, boxH * 1.3, 0]} center>
                <div style={HTML_LABEL_STYLE}>{m.label}</div>
              </Html>
            </group>
          );
        })}
        {movingItems.map(({ m, pos }) => (
          <group key={m.id} position={[pos.x, boxH, pos.y]}>
            <mesh>
              <octahedronGeometry args={[markerR, 0]} />
              <meshBasicMaterial
                color={VEHICLE_COLORS[m.type] ?? VEHICLE_DEFAULT}
              />
            </mesh>
            <Html position={[0, boxH * 1.3, 0]} center>
              <div style={HTML_LABEL_STYLE}>{m.label}</div>
            </Html>
          </group>
        ))}
        <OrbitControls target={[cx, 0, cz]} enableDamping />
      </Canvas>
    </div>
  );
}
