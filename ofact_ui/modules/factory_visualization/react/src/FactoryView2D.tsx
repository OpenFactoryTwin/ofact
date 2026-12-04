// SPDX-License-Identifier: Apache-2.0
// This file was developed with AI assistance.
/**
 * This file is the 2D SVG factory view of the visualization microfrontend.
 *
 * Renders the grid, the cyclic route arrows, the stationary resource
 * rectangles and the moving-resource markers (T-0019; frame-driven marker
 * positions since T-0020). Marker positions resolve from the latest
 * `simulation:frame`, falling back to the `routeOffset` route walk.
 *
 * Editor interactions (T-0022): stationary rectangles are draggable via
 * pointer events; every drag updates the shared React snapshot through
 * `onMove` (App posts the final position as `position:change` on pointerup).
 * Clicking a rectangle still toggles selection (`onSelect`).
 *
 * Usage example (see `App.tsx`):
 *   <FactoryView2D snapshot={snapshot} framePositions={framePositions}
 *     selectedId={selectedId} onSelect={handleSelect} onMove={handleMove}
 *     onMoveEnd={handleMoveEnd} />
 */

import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from "react";
import type { FactorySnapshot, MovingResource, ResourceRect } from "./types";
import {
  ANTHRACITE,
  BG_PLOT,
  GREY_PALE,
  ROUTE_ARROW,
  TYPE_COLORS,
  TYPE_DEFAULT,
  VEHICLE_COLORS,
  VEHICLE_DEFAULT,
  WHITE,
} from "./theme";
import {
  center,
  computeExtents,
  gridLines,
  niceStep,
  resolveMovingItems,
  routeSegments,
  type Point,
} from "./geometry";

interface FactoryViewProps {
  snapshot: FactorySnapshot;
  framePositions: Record<string, Point> | null;
  selectedId: string | null;
  onSelect: (id: string) => void;
  onMove: (id: string, x: number, y: number) => void;
  onMoveEnd: (id: string, x: number, y: number) => void;
}

interface DragState {
  id: string;
  grabX: number;
  grabY: number;
}

interface PendingMove {
  id: string;
  x: number;
  y: number;
}

const round2 = (v: number) => Math.round(v * 100) / 100;

function eventToUser(svg: SVGSVGElement, event: PointerEvent): Point {
  // Pointer client coordinates -> SVG user units, valid outside the element
  // too, so drags may leave the svg without the rect snapping
  const ctm = svg.getScreenCTM();
  if (!ctm) return { x: 0, y: 0 };
  const pos = new DOMPoint(event.clientX, event.clientY).matrixTransform(
    ctm.inverse()
  );
  return { x: pos.x, y: pos.y };
}

export default function FactoryView2D({
  snapshot,
  framePositions,
  selectedId,
  onSelect,
  onMove,
  onMoveEnd,
}: FactoryViewProps) {
  const { stationary } = snapshot;
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [dragging, setDragging] = useState<DragState | null>(null);
  const lastMoveRef = useRef<PendingMove | null>(null);
  const { minX, maxX, minY, maxY, padX, padY } = useMemo(
    () => computeExtents(stationary),
    [stationary]
  );
  const viewWidth = maxX - minX + 2 * padX;
  const viewHeight = maxY - minY + 2 * padY;
  // Scale unit: converts screen-pixel-sized constants into user units so
  // markers, strokes and labels stay ~constant in px at any coordinate range.
  const u = Math.max(viewWidth, 1e-6) / 800;
  const gridStepX = niceStep(maxX - minX, 12);
  const gridStepY = niceStep(maxY - minY, 12);
  const gx = gridLines(minX - padX, maxX + padX, gridStepX);
  const gy = gridLines(minY - padY, maxY + padY, gridStepY);

  // Window-level pointer tracking so a drag continues even when the pointer
  // leaves the rect (and the svg) between pointerdown and pointerup
  useEffect(() => {
    if (!dragging) return;
    const svg = svgRef.current;
    if (!svg) return;
    const onMoveEvent = (event: PointerEvent) => {
      lastMoveRef.current = {
        id: dragging.id,
        x: round2(eventToUser(svg, event).x - dragging.grabX),
        y: round2(eventToUser(svg, event).y - dragging.grabY),
      };
      onMove(lastMoveRef.current.id, lastMoveRef.current.x, lastMoveRef.current.y);
    };
    // pointerup and pointercancel both end the drag; canceling (e.g. a
    // browser gesture) must not leave the listeners attached to a stale move
    const onUpEvent = () => {
      const last = lastMoveRef.current;
      setDragging(null);
      if (last) {
        onMoveEnd(last.id, last.x, last.y);
        lastMoveRef.current = null;
      }
    };
    window.addEventListener("pointermove", onMoveEvent);
    window.addEventListener("pointerup", onUpEvent);
    window.addEventListener("pointercancel", onUpEvent);
    return () => {
      window.removeEventListener("pointermove", onMoveEvent);
      window.removeEventListener("pointerup", onUpEvent);
      window.removeEventListener("pointercancel", onUpEvent);
    };
  }, [dragging, onMove, onMoveEnd]);

  const handlePointerDown = (m: ResourceRect, event: ReactPointerEvent) => {
    const svg = svgRef.current;
    if (!svg) return;
    const pos = eventToUser(svg, event.nativeEvent);
    setDragging({ id: m.id, grabX: pos.x - m.x, grabY: pos.y - m.y });
  };

  return (
    <svg
      ref={svgRef}
      viewBox={`${minX - padX} ${minY - padY} ${viewWidth} ${viewHeight}`}
      preserveAspectRatio="xMidYMid meet"
      style={{
        width: "100%",
        height: "auto",
        backgroundColor: BG_PLOT,
        border: `1px solid ${GREY_PALE}`,
        borderRadius: "4px",
      }}
    >
      <defs>
        <marker
          id="route-arrow"
          viewBox="0 0 8 8"
          markerWidth={8 * u}
          markerHeight={8 * u}
          refX={6}
          refY={3}
          orient="auto"
          markerUnits="userSpaceOnUse"
        >
          <path d="M0,0 L6,3 L0,6 z" fill={ROUTE_ARROW} />
        </marker>
      </defs>
      {gx.map((x) => (
        <line
          key={`gx-${x}`}
          x1={x}
          y1={minY - padY}
          x2={x}
          y2={maxY + padY}
          stroke={GREY_PALE}
          strokeWidth={u}
        />
      ))}
      {gy.map((y) => (
        <line
          key={`gy-${y}`}
          x1={minX - padX}
          y1={y}
          x2={maxX + padX}
          y2={y}
          stroke={GREY_PALE}
          strokeWidth={u}
        />
      ))}
      {routeSegments(stationary).map((seg, i) => (
        <line
          key={`route-${i}`}
          x1={seg.from.x}
          y1={seg.from.y}
          x2={seg.to.x}
          y2={seg.to.y}
          stroke={ROUTE_ARROW}
          strokeWidth={1.2 * u}
          markerEnd="url(#route-arrow)"
        />
      ))}
      {stationary.map((m) => {
        const isSelected = selectedId === m.id;
        const c = center(m);
        return (
          <g
            key={m.id}
            onClick={() => onSelect(m.id)}
            onPointerDown={(event) => handlePointerDown(m, event)}
            style={{
              cursor: dragging?.id === m.id ? "grabbing" : "grab",
              userSelect: "none",
              touchAction: "none",
            }}
          >
            <rect
              x={m.x}
              y={m.y}
              width={m.w}
              height={m.h}
              fill={TYPE_COLORS[m.type] ?? TYPE_DEFAULT}
              opacity={0.75}
              stroke={isSelected ? WHITE : ANTHRACITE}
              strokeWidth={isSelected ? 3 * u : 1.5 * u}
            />
            <text
              x={c.x}
              y={c.y}
              textAnchor="middle"
              dominantBaseline="central"
              fill={WHITE}
              fontWeight="bold"
              fontSize={10 * u}
            >
              {m.label}
            </text>
          </g>
        );
      })}
      {resolveMovingItems(snapshot, framePositions).map(({ m, pos }) => (
        <MovingMarker key={m.id} m={m} pos={pos} u={u} />
      ))}
    </svg>
  );
}

function MovingMarker({ m, pos, u }: { m: MovingResource; pos: Point; u: number }) {
  const half = 7 * u;
  const points = `${pos.x},${pos.y - half} ${pos.x - half + 2 * u},${pos.y + half - 2 * u} ${pos.x + half - 2 * u},${pos.y + half - 2 * u}`;
  return (
    <g>
      <polygon
        points={points}
        fill={VEHICLE_COLORS[m.type] ?? VEHICLE_DEFAULT}
        stroke={ANTHRACITE}
        strokeWidth={u}
      />
      <text
        x={pos.x}
        y={pos.y - half - 2 * u}
        textAnchor="middle"
        fill={WHITE}
        stroke={ANTHRACITE}
        strokeWidth={0.5 * u}
        paintOrder="stroke"
        fontSize={9 * u}
      >
        {m.label}
      </text>
    </g>
  );
}
