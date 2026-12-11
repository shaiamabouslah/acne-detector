import React from "react";
import { View, Text, StyleSheet } from "react-native";
import Svg, { Circle, Polygon, Line, Text as SvgText } from "react-native-svg";
import { colors, fonts } from "./theme";

export function RingGauge({
  value, size = 90, strokeWidth = 8, color, trackColor = colors.creamDark, label,
}: {
  value: number; size?: number; strokeWidth?: number; color: string; trackColor?: string; label?: string;
}) {
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;
  const clamped = Math.max(0, Math.min(100, value));
  const dashoffset = circumference * (1 - clamped / 100);

  return (
    <View style={{ alignItems: "center" }}>
      <View style={{ width: size, height: size }}>
        <Svg width={size} height={size}>
          <Circle cx={size / 2} cy={size / 2} r={radius} stroke={trackColor} strokeWidth={strokeWidth} fill="none" />
          <Circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            stroke={color}
            strokeWidth={strokeWidth}
            fill="none"
            strokeDasharray={`${circumference} ${circumference}`}
            strokeDashoffset={dashoffset}
            strokeLinecap="round"
            rotation={-90}
            origin={`${size / 2}, ${size / 2}`}
          />
        </Svg>
        <View style={[StyleSheet.absoluteFill, { alignItems: "center", justifyContent: "center" }]}>
          <Text style={{ fontFamily: fonts.bodyBold, fontSize: size * 0.22, color: colors.ink }}>{Math.round(clamped)}%</Text>
        </View>
      </View>
      {label && <Text style={{ fontFamily: fonts.bodyMedium, fontSize: 12, color: colors.inkSoft, marginTop: 6, textAlign: "center" }}>{label}</Text>}
    </View>
  );
}

export function RadarChart({
  data, size = 300, maxValue = 100, color = colors.clay, gridColor = "#E8E2D8",
}: {
  data: { label: string; value: number }[]; size?: number; maxValue?: number; color?: string; gridColor?: string;
}) {
  const center = size / 2;
  const radius = size / 2 - 46;
  const n = data.length;
  if (n < 3) return null;

  const angleFor = (i: number) => (Math.PI * 2 * i) / n - Math.PI / 2;
  const pointFor = (i: number, value: number) => {
    const r = (Math.max(0, Math.min(maxValue, value)) / maxValue) * radius;
    const a = angleFor(i);
    return [center + r * Math.cos(a), center + r * Math.sin(a)] as const;
  };

  const polygonPoints = data.map((d, i) => pointFor(i, d.value).join(",")).join(" ");
  const rings = [0.25, 0.5, 0.75, 1];

  return (
    <Svg width={size} height={size}>
      {rings.map((f, idx) => (
        <Polygon key={idx} points={data.map((_, i) => pointFor(i, maxValue * f).join(",")).join(" ")} fill="none" stroke={gridColor} strokeWidth={1} />
      ))}
      {data.map((_, i) => {
        const [x, y] = pointFor(i, maxValue);
        return <Line key={i} x1={center} y1={center} x2={x} y2={y} stroke={gridColor} strokeWidth={1} />;
      })}
      <Polygon points={polygonPoints} fill={color} fillOpacity={0.25} stroke={color} strokeWidth={2} />
      {data.map((d, i) => {
        const [lx, ly] = pointFor(i, maxValue * 1.16);
        const [vx, vy] = pointFor(i, maxValue * 1.16);
        return (
          <React.Fragment key={i}>
            <SvgText x={lx} y={ly} fontSize={11} fill={colors.ink} textAnchor="middle" fontWeight="600">
              {d.label}
            </SvgText>
            <SvgText x={vx} y={vy + 13} fontSize={11} fill={color} textAnchor="middle" fontWeight="700">
              {Math.round(d.value)}
            </SvgText>
          </React.Fragment>
        );
      })}
    </Svg>
  );
}
