import React from "react";
import { View, Text } from "react-native";
import Svg, { Path, Circle } from "react-native-svg";
import { colors, fonts } from "./theme";

export type IconName = "home" | "scan" | "chat" | "profile" | "dashboard";

function IconPaths({ name, color }: { name: IconName; color: string }) {
  if (name === "home") {
    return (
      <Path
        d="M4 10.5L12 4L20 10.5V19A1 1 0 0 1 19 20H15V14H9V20H5A1 1 0 0 1 4 19V10.5Z"
        stroke={color}
        strokeWidth={1.7}
        strokeLinejoin="round"
      />
    );
  }
  if (name === "scan") {
    return (
      <>
        <Path d="M5 9V6.5A1.5 1.5 0 0 1 6.5 5H9" stroke={color} strokeWidth={1.7} strokeLinecap="round" />
        <Path d="M15 5H17.5A1.5 1.5 0 0 1 19 6.5V9" stroke={color} strokeWidth={1.7} strokeLinecap="round" />
        <Path d="M5 15V17.5A1.5 1.5 0 0 0 6.5 19H9" stroke={color} strokeWidth={1.7} strokeLinecap="round" />
        <Path d="M15 19H17.5A1.5 1.5 0 0 0 19 17.5V15" stroke={color} strokeWidth={1.7} strokeLinecap="round" />
        <Circle cx={12} cy={12} r={2.6} stroke={color} strokeWidth={1.7} />
      </>
    );
  }
  if (name === "dashboard") {
    return (
      <>
        <Path d="M12 12L12 5.3" stroke={color} strokeWidth={1.7} strokeLinecap="round" />
        <Path d="M4.5 16.5A8.6 8.6 0 0 1 12 4.5A8.6 8.6 0 0 1 19.5 16.5" stroke={color} strokeWidth={1.7} strokeLinecap="round" />
        <Path d="M4.5 16.5H19.5" stroke={color} strokeWidth={1.7} strokeLinecap="round" />
      </>
    );
  }
  if (name === "chat") {
    return (
      <>
        <Path
          d="M4 6.8A2.3 2.3 0 0 1 6.3 4.5H17.7A2.3 2.3 0 0 1 20 6.8V13.2A2.3 2.3 0 0 1 17.7 15.5H9.2L5.3 19V15.5H6.3A2.3 2.3 0 0 1 4 13.2V6.8Z"
          stroke={color}
          strokeWidth={1.7}
          strokeLinejoin="round"
        />
        <Circle cx={9} cy={10} r={0.95} fill={color} />
        <Circle cx={12} cy={10} r={0.95} fill={color} />
        <Circle cx={15} cy={10} r={0.95} fill={color} />
      </>
    );
  }
  return (
    <>
      <Circle cx={12} cy={8.3} r={2.7} stroke={color} strokeWidth={1.7} />
      <Path d="M5.3 19.3C5.3 15.7 8.1 13.3 12 13.3C15.9 13.3 18.7 15.7 18.7 19.3" stroke={color} strokeWidth={1.7} strokeLinecap="round" />
    </>
  );
}

export default function TabIcon({ name, label, focused }: { name: IconName; label: string; focused: boolean }) {
  return (
    <View style={{ alignItems: "center", gap: 4 }}>
      <View
        style={{
          width: 42,
          height: 30,
          borderRadius: 15,
          alignItems: "center",
          justifyContent: "center",
          backgroundColor: focused ? colors.goldLight : "transparent",
        }}
      >
        <Svg width={22} height={22} viewBox="0 0 24 24" fill="none">
          <IconPaths name={name} color={focused ? colors.clay : colors.inkSoft} />
        </Svg>
      </View>
      <Text style={{ fontSize: 10, fontFamily: focused ? fonts.bodyBold : fonts.body, color: focused ? colors.clay : colors.inkSoft }}>
        {label}
      </Text>
    </View>
  );
}
