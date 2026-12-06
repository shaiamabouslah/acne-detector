import React from "react";
import { View, ImageBackground, StyleSheet, ViewStyle } from "react-native";
import { LinearGradient } from "expo-linear-gradient";

const DEFAULT_IMAGE =
  "https://images.unsplash.com/photo-1670201203208-055d6d79db4a?auto=format&fit=crop&w=900&q=80";

export default function GradientHeader({
  image,
  height = 190,
  children,
  style,
}: {
  image?: string;
  height?: number;
  children?: React.ReactNode;
  style?: ViewStyle;
}) {
  return (
    <ImageBackground
      source={{ uri: image || DEFAULT_IMAGE }}
      style={[{ height }, style]}
      imageStyle={{ resizeMode: "cover" }}
    >
      <LinearGradient
        colors={["rgba(43,36,32,0.6)", "rgba(43,36,32,0.15)", "rgba(43,36,32,0.35)"]}
        locations={[0, 0.55, 1]}
        style={StyleSheet.absoluteFill}
      />
      <View style={styles.content}>{children}</View>
    </ImageBackground>
  );
}

const styles = StyleSheet.create({
  content: {
    flex: 1,
    justifyContent: "flex-end",
    paddingHorizontal: 24,
    paddingBottom: 22,
    paddingTop: 44,
  },
});
