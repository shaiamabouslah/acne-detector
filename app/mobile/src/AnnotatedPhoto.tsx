import React, { useEffect, useState } from "react";
import { View, Image, Text, StyleSheet } from "react-native";
import { colors, fonts, radii } from "./theme";
import type { Concern } from "./api";

const LABELS: Record<string, string> = {
  acne: "Acné", dark_spots: "Taches", wrinkles: "Rides", blackhead: "Points noirs",
  whitehead: "Points blancs", eye_bag: "Poches", dark_circle: "Cernes",
  pores_dilates: "Pores dilatés", rougeurs_sensibilite: "Rougeurs",
};

export default function AnnotatedPhoto({ uri, result }: { uri: string; result: Concern[] }) {
  const [aspect, setAspect] = useState(1);

  useEffect(() => {
    Image.getSize(
      uri,
      (w, h) => setAspect(w / h),
      () => setAspect(1)
    );
  }, [uri]);

  const boxed = result.filter((c) => c.detected && c.boxes && c.boxes.length > 0);

  return (
    <View style={[styles.wrap, { aspectRatio: aspect }]}>
      <Image source={{ uri }} style={StyleSheet.absoluteFill} resizeMode="cover" />
      {boxed.flatMap((c) =>
        c.boxes.map((box, i) => {
          const [x1, y1, x2, y2] = box;
          const labelTop = y1 > 0.08;
          return (
            <View
              key={`${c.id}-${i}`}
              style={{
                position: "absolute",
                left: `${x1 * 100}%`,
                top: `${y1 * 100}%`,
                width: `${Math.max(x2 - x1, 0.03) * 100}%`,
                height: `${Math.max(y2 - y1, 0.03) * 100}%`,
                borderWidth: 2,
                borderColor: colors.clay,
                borderRadius: 6,
              }}
            >
              <View style={[styles.tag, labelTop ? { top: -22 } : { bottom: -22 }]}>
                <Text style={styles.tagText}>{LABELS[c.id] || c.id}</Text>
              </View>
            </View>
          );
        })
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  wrap: {
    width: "100%",
    borderRadius: radii.md,
    overflow: "hidden",
    backgroundColor: colors.creamDark,
  },
  tag: {
    position: "absolute",
    left: 0,
    backgroundColor: colors.clay,
    paddingHorizontal: 7,
    paddingVertical: 2,
    borderRadius: 6,
  },
  tagText: {
    color: colors.white,
    fontSize: 10,
    fontFamily: fonts.bodyBold,
  },
});
