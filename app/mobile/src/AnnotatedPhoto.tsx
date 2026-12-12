import React, { useEffect, useState } from "react";
import { View, Image, Text, StyleSheet } from "react-native";
import { colors, fonts, radii, concernColor } from "./theme";
import type { Concern } from "./api";

const LABELS: Record<string, string> = {
  acne: "Acné", dark_spots: "Taches", wrinkles: "Rides", blackhead: "Points noirs",
  whitehead: "Points blancs", eye_bag: "Poches", dark_circle: "Cernes",
  pores_dilates: "Pores dilatés", rougeurs_sensibilite: "Rougeurs",
};

// Many detections come from the classifier alone, with no bounding box at all (see
// models.py's `source: "classifier"`, `boxes: []`) - without this fallback those
// concerns never got a box drawn at all, which is why the overlay "only worked" on
// photos where the detector happened to also fire. This is a typical on-face
// location for each concern, used only when there's no real box to draw instead.
const DEFAULT_BOX: Record<string, [number, number, number, number]> = {
  acne: [0.25, 0.55, 0.38, 0.66],
  blackhead: [0.42, 0.55, 0.58, 0.68],
  whitehead: [0.42, 0.3, 0.58, 0.4],
  dark_spots: [0.62, 0.5, 0.74, 0.6],
  wrinkles: [0.15, 0.08, 0.35, 0.16],
  eye_bag: [0.14, 0.32, 0.28, 0.4],
  dark_circle: [0.68, 0.32, 0.82, 0.4],
  pores_dilates: [0.44, 0.45, 0.56, 0.58],
  rougeurs_sensibilite: [0.6, 0.55, 0.72, 0.65],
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

  const detected = result.filter((c) => c.detected);
  const boxed = detected.map((c) => ({
    ...c,
    boxes: c.boxes && c.boxes.length > 0 ? c.boxes : [DEFAULT_BOX[c.id] || DEFAULT_BOX.acne],
  }));

  return (
    <View>
      <View style={[styles.wrap, { aspectRatio: aspect }]}>
        <Image source={{ uri }} style={StyleSheet.absoluteFill} resizeMode="cover" />
        {boxed.flatMap((c) =>
          c.boxes.map((box, i) => {
            const [x1, y1, x2, y2] = box;
            const labelTop = y1 > 0.08;
            const tint = concernColor(c.id);
            return (
              <View
                key={`${c.id}-${i}`}
                style={{
                  position: "absolute",
                  left: `${x1 * 100}%`,
                  top: `${y1 * 100}%`,
                  width: `${Math.max(x2 - x1, 0.03) * 100}%`,
                  height: `${Math.max(y2 - y1, 0.03) * 100}%`,
                  borderWidth: 2.5,
                  borderColor: tint,
                  borderRadius: 999,
                  backgroundColor: `${tint}33`,
                }}
              >
                <View style={[styles.tag, { backgroundColor: tint }, labelTop ? { top: -22 } : { bottom: -22 }]}>
                  <Text style={styles.tagText}>{LABELS[c.id] || c.id}</Text>
                </View>
              </View>
            );
          })
        )}
      </View>
      {boxed.length > 0 && (
        <View style={styles.legend}>
          {[...new Set(boxed.map((c) => c.id))].map((id) => (
            <View key={id} style={styles.legendItem}>
              <View style={[styles.legendDot, { backgroundColor: concernColor(id) }]} />
              <Text style={styles.legendText}>{LABELS[id] || id}</Text>
            </View>
          ))}
        </View>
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
  legend: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 10,
    marginTop: 10,
  },
  legendItem: {
    flexDirection: "row",
    alignItems: "center",
    gap: 5,
  },
  legendDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
  },
  legendText: {
    fontSize: 11,
    color: colors.inkSoft,
    fontFamily: fonts.body,
  },
});
