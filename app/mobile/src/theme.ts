export const colors = {
  cream: "#FAF6F0",
  creamDark: "#F2ECE2",
  clay: "#C06B4F",
  clayDark: "#8F4A33",
  sage: "#7D9474",
  sageLight: "#E3EAE0",
  gold: "#C9A574",
  goldLight: "#F3E9DA",
  ink: "#2B2420",
  inkSoft: "#6B6158",
  white: "#FFFFFF",
  danger: "#B3473C",
};

export const fonts = {
  heading: "Fraunces_500Medium",
  headingSemibold: "Fraunces_600SemiBold",
  body: "Manrope_400Regular",
  bodyMedium: "Manrope_500Medium",
  bodyBold: "Manrope_700Bold",
};

export const radii = { sm: 12, md: 18, lg: 24, pill: 999 };

export const spacing = (n: number) => n * 4;

export const statusLabel: Record<string, { text: string; bg: string; fg: string }> = {
  supported: { text: "fiable", bg: colors.sageLight, fg: colors.sage },
  fair: { text: "fiable", bg: colors.sageLight, fg: colors.sage },
  experimental: { text: "expérimental", bg: colors.goldLight, fg: colors.gold },
};
