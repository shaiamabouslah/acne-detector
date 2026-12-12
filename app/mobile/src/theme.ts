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

// One distinct color per concern type, used to tell detected issues apart at a
// glance (scan overlay contours, legend dots) - independent of severity color.
export const concernColors: Record<string, string> = {
  acne: "#D9534F",
  blackhead: "#4A4A4A",
  whitehead: "#D8B23A",
  dark_spots: "#8B5E3C",
  pores_dilates: "#6C63A6",
  wrinkles: "#4E8C8C",
  eye_bag: "#5B7FA6",
  rougeurs_sensibilite: "#C9516B",
  dark_circle: "#7A5AA6",
};
export function concernColor(id: string): string {
  return concernColors[id] || colors.clay;
}

export const statusLabel: Record<string, { text: string; bg: string; fg: string }> = {
  supported: { text: "fiable", bg: colors.sageLight, fg: colors.sage },
  fair: { text: "fiable", bg: colors.sageLight, fg: colors.sage },
  experimental: { text: "expérimental", bg: colors.goldLight, fg: colors.gold },
};
