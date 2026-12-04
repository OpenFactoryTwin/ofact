// SPDX-License-Identifier: Apache-2.0
// This file was developed with AI assistance.
/**
 * This file is the shared geometry math of the factory visualization views.
 *
 * Route walking, extents and moving-position resolution used by both the 2D
 * and the 3D view, so both render identical positions.
 *
 * Usage example (see `App.tsx` / `FactoryView3D.tsx`):
 *   resolveMovingItems(snapshot, framePositions).map(({ m, pos }) => ...)
 */

import type {
  FactorySnapshot,
  MovingResource,
  ResourceRect,
} from "./types";

export interface Point {
  x: number;
  y: number;
}

export const center = (r: ResourceRect): Point => ({
  x: r.x + r.w / 2,
  y: r.y + r.h / 2,
});

function routePath(stationary: ResourceRect[]): Point[] {
  if (stationary.length === 0) return [];
  const pts = stationary.map(center);
  pts.push(pts[0]);
  return pts;
}

export function pointAlongRoute(
  stationary: ResourceRect[],
  frac: number,
  fallback: Point
): Point {
  const pts = routePath(stationary);
  if (pts.length < 2) return fallback;
  const lengths: number[] = [];
  let total = 0;
  for (let i = 1; i < pts.length; i += 1) {
    const d = Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
    lengths.push(d);
    total += d;
  }
  if (total <= 0) return pts[0];
  let target = Math.min(Math.max(frac, 0), 1) * total;
  for (let i = 1; i < pts.length; i += 1) {
    const seg = lengths[i - 1];
    if (target <= seg) {
      const t = seg === 0 ? 0 : target / seg;
      return {
        x: pts[i - 1].x + t * (pts[i].x - pts[i - 1].x),
        y: pts[i - 1].y + t * (pts[i].y - pts[i - 1].y),
      };
    }
    target -= seg;
  }
  return pts[pts.length - 1];
}

export function computeExtents(stationary: ResourceRect[]) {
  const xs = stationary.flatMap((m) => [m.x, m.x + m.w]);
  const ys = stationary.flatMap((m) => [m.y, m.y + m.h]);
  const minX = Math.min(...(xs.length ? xs : [0]));
  const maxX = Math.max(...(xs.length ? xs : [10]));
  const minY = Math.min(...(ys.length ? ys : [0]));
  const maxY = Math.max(...(ys.length ? ys : [10]));
  const padX = Math.max((maxX - minX) * 0.1, 0.5);
  const padY = Math.max((maxY - minY) * 0.1, 0.5);
  return { minX, maxX, minY, maxY, padX, padY };
}

export function routeSegments(
  stationary: ResourceRect[]
): Array<{ from: Point; to: Point }> {
  const segs: Array<{ from: Point; to: Point }> = [];
  const n = stationary.length;
  if (n < 2) return segs;
  for (let i = 0; i < n; i += 1) {
    segs.push({ from: center(stationary[i]), to: center(stationary[(i + 1) % n]) });
  }
  return segs;
}

export function niceStep(range: number, target: number): number {
  if (range <= 0) return 1;
  const raw = range / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  let step: number;
  if (norm < 1.5) step = 1;
  else if (norm < 3) step = 2;
  else if (norm < 7) step = 5;
  else step = 10;
  return step * mag;
}

export function gridLines(min: number, max: number, step: number): number[] {
  const lines: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max; v += step) {
    lines.push(v);
  }
  return lines;
}

/**
 * Positions of all moving resources for the latest `simulation:frame`, with
 * the route-walk fallback (`routeOffset`) used when no frame has arrived.
 */
export function resolveMovingItems(
  snapshot: FactorySnapshot,
  framePositions: Record<string, Point> | null
): Array<{ m: MovingResource; pos: Point }> {
  const { minX, minY } = computeExtents(snapshot.stationary);
  return snapshot.moving.map((m) => {
    const framePos = framePositions?.[m.id];
    const pos =
      framePos ?? pointAlongRoute(snapshot.stationary, m.routeOffset, {
        x: minX,
        y: minY,
      });
    return { m, pos };
  });
}
