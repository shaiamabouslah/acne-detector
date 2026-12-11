import React from "react";
import Svg, { Rect, Circle, Path, Line } from "react-native-svg";

export type ProductKind = "bottle" | "tube" | "dropper" | "jar" | "rollon";

function IconShape({ kind, color }: { kind: ProductKind; color: string }) {
  switch (kind) {
    case "tube":
      return (
        <>
          <Path d="M9 21H15L14 11H10L9 21Z" stroke={color} strokeWidth={1.6} fill={color} fillOpacity={0.14} strokeLinejoin="round" />
          <Path d="M10 11L9.3 7.5H14.7L14 11" stroke={color} strokeWidth={1.6} fill="none" strokeLinejoin="round" />
          <Rect x={9.8} y={4.5} width={4.4} height={3} rx={0.8} stroke={color} strokeWidth={1.6} fill={color} />
        </>
      );
    case "dropper":
      return (
        <>
          <Path d="M9 22H15L14.2 12H9.8L9 22Z" stroke={color} strokeWidth={1.6} fill={color} fillOpacity={0.14} strokeLinejoin="round" />
          <Rect x={10.2} y={7} width={3.6} height={5} stroke={color} strokeWidth={1.6} fill="none" />
          <Circle cx={12} cy={4.3} r={2.3} stroke={color} strokeWidth={1.6} fill={color} fillOpacity={0.25} />
          <Line x1={12} y1={7} x2={12} y2={15} stroke={color} strokeWidth={1} opacity={0.6} />
        </>
      );
    case "jar":
      return (
        <>
          <Rect x={6.5} y={11} width={11} height={9} rx={2} stroke={color} strokeWidth={1.6} fill={color} fillOpacity={0.14} />
          <Rect x={6} y={7.5} width={12} height={4} rx={1.5} stroke={color} strokeWidth={1.6} fill={color} fillOpacity={0.3} />
        </>
      );
    case "rollon":
      return (
        <>
          <Rect x={9.5} y={9} width={5} height={11} rx={2} stroke={color} strokeWidth={1.6} fill={color} fillOpacity={0.14} />
          <Circle cx={12} cy={6.5} r={2.6} stroke={color} strokeWidth={1.6} fill={color} fillOpacity={0.35} />
        </>
      );
    case "bottle":
    default:
      return (
        <>
          <Rect x={7} y={9} width={10} height={12} rx={2} stroke={color} strokeWidth={1.6} fill={color} fillOpacity={0.14} />
          <Rect x={10} y={5.5} width={4} height={4} stroke={color} strokeWidth={1.6} fill="none" />
          <Rect x={9} y={2.5} width={6} height={3} rx={1} stroke={color} strokeWidth={1.6} fill={color} />
          <Line x1={9.5} y1={14} x2={14.5} y2={14} stroke={color} strokeWidth={1.1} opacity={0.5} />
        </>
      );
  }
}

export function ProductIcon({ kind, color, size = 22 }: { kind: string; color: string; size?: number }) {
  return (
    <Svg width={size} height={size} viewBox="0 0 24 24">
      <IconShape kind={(kind as ProductKind) || "bottle"} color={color} />
    </Svg>
  );
}
