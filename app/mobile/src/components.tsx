import React from "react";
import { View, Text, Pressable, StyleSheet, ActivityIndicator, TextInput, TextInputProps } from "react-native";
import { colors, fonts, radii, statusLabel } from "./theme";

export function Screen({ children, style }: { children: React.ReactNode; style?: any }) {
  return <View style={[{ flex: 1, backgroundColor: colors.cream }, style]}>{children}</View>;
}

export function Heading({ children, size = 26, style }: { children: React.ReactNode; size?: number; style?: any }) {
  return <Text style={[{ fontFamily: fonts.heading, fontSize: size, color: colors.ink }, style]}>{children}</Text>;
}

export function Body({ children, style, color = colors.inkSoft }: { children: React.ReactNode; style?: any; color?: string }) {
  return <Text style={[{ fontFamily: fonts.body, fontSize: 14, color, lineHeight: 21 }, style]}>{children}</Text>;
}

export function PrimaryButton({ title, onPress, loading, disabled, variant = "clay", style }: {
  title: string; onPress: () => void; loading?: boolean; disabled?: boolean; variant?: "clay" | "ghost"; style?: any;
}) {
  const isClay = variant === "clay";
  return (
    <Pressable
      onPress={onPress}
      disabled={disabled || loading}
      style={({ pressed }) => [
        styles.button,
        isClay ? { backgroundColor: colors.clay } : { backgroundColor: "transparent", borderWidth: 1.5, borderColor: colors.clay },
        (disabled || loading) && { opacity: 0.6 },
        pressed && { transform: [{ scale: 0.98 }] },
        style,
      ]}
    >
      {loading ? (
        <ActivityIndicator color={isClay ? colors.white : colors.clay} />
      ) : (
        <Text style={{ fontFamily: fonts.bodyBold, fontSize: 15, color: isClay ? colors.white : colors.clay }}>{title}</Text>
      )}
    </Pressable>
  );
}

export function Card({ children, style }: { children: React.ReactNode; style?: any }) {
  return <View style={[styles.card, style]}>{children}</View>;
}

export function StatusBadge({ status }: { status: string }) {
  const s = statusLabel[status] || statusLabel.fair;
  return (
    <View style={[styles.badge, { backgroundColor: s.bg }]}>
      <Text style={{ fontFamily: fonts.bodyBold, fontSize: 10, color: s.fg }}>{s.text}</Text>
    </View>
  );
}

export function Input({ style, ...rest }: TextInputProps) {
  return (
    <TextInput
      placeholderTextColor={colors.inkSoft}
      style={[styles.input, style]}
      {...rest}
    />
  );
}

const styles = StyleSheet.create({
  button: {
    paddingVertical: 15,
    borderRadius: radii.md,
    alignItems: "center",
    justifyContent: "center",
  },
  card: {
    backgroundColor: colors.white,
    borderRadius: radii.md,
    padding: 16,
    shadowColor: "#2B2420",
    shadowOpacity: 0.06,
    shadowRadius: 12,
    shadowOffset: { width: 0, height: 2 },
    elevation: 2,
  },
  badge: {
    alignSelf: "flex-start",
    paddingHorizontal: 9,
    paddingVertical: 3,
    borderRadius: radii.pill,
    marginTop: 8,
  },
  input: {
    backgroundColor: colors.cream,
    borderRadius: radii.sm,
    paddingHorizontal: 16,
    paddingVertical: 14,
    fontFamily: fonts.body,
    fontSize: 15,
    color: colors.ink,
    borderWidth: 1.5,
    borderColor: "#E8DDCD",
  },
});
