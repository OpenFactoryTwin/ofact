// SPDX-License-Identifier: Apache-2.0
// This file was developed with AI assistance.
/**
 * This file is the shared color palette of the factory visualization views.
 *
 * Usage example (see `App.tsx` / `FactoryView3D.tsx`):
 *   fill={TYPE_COLORS[m.type] ?? TYPE_DEFAULT}
 */

export const TYPE_COLORS: Record<string, string> = {
  Warehouse: "#1a6fa8",
  Storage: "#16a085",
  WorkStation: "#8e44ad",
  ConveyorBelt: "#d35400",
};
export const TYPE_DEFAULT = "#636e72";

export const VEHICLE_COLORS: Record<string, string> = {
  ActiveMovingResource: "#e74c3c",
  PassiveMovingResource: "#e67e22",
};
export const VEHICLE_DEFAULT = "#e74c3c";

export const ANTHRACITE = "#2E3A3F";
export const GREY_PALE = "#ecf0f1";
export const BG_PLOT = "#f8f9fa";
export const WHITE = "#ffffff";
export const ROUTE_ARROW = "rgba(150,150,150,0.4)";
