import React, { useCallback, useMemo, useState } from "react";
import { View, Text, Pressable, FlatList, RefreshControl } from "react-native";
import { useFocusEffect } from "@react-navigation/native";
import { Screen, Heading, Body, Card, StatusBadge, PrimaryButton } from "../components";
import GradientHeader from "../GradientHeader";
import { useAuth } from "../AuthContext";
import * as api from "../api";
import { colors, fonts, radii } from "../theme";

const CONCERN_ORDER = ["acne", "blackhead", "whitehead", "dark_spots", "wrinkles", "dark_circle", "eye_bag", "pores_dilates", "rougeurs_sensibilite"];
const SKIN_TYPE_LABEL: Record<string, string> = {
  normale: "Normale", seche: "Sèche", grasse: "Grasse", mixte: "Mixte", sensible: "Sensible",
};
const todayKey = () => new Date().toISOString().slice(0, 10);

export default function HomeScreen({ navigation }: any) {
  const { displayName } = useAuth();
  const [scans, setScans] = useState<any[]>([]);
  const [skinType, setSkinType] = useState<string | null>(null);
  const [scope, setScope] = useState<Record<string, { label_fr: string; status: string }>>({});
  const [routineDone, setRoutineDone] = useState({ matin: false, soir: false });
  const [refreshing, setRefreshing] = useState(false);

  const load = useCallback(async () => {
    try {
      const [rows, profile, concernsScope] = await Promise.all([
        api.listScans(),
        api.me(),
        api.concernsScope(),
      ]);
      setScans(rows);
      setSkinType(profile.skin_type);
      setScope(concernsScope);
    } catch {}
    try {
      const key = todayKey();
      const [m, s] = await Promise.all([api.getLocal(`routine_${key}_matin`), api.getLocal(`routine_${key}_soir`)]);
      setRoutineDone({ matin: m === "1", soir: s === "1" });
    } catch {}
  }, []);

  useFocusEffect(useCallback(() => { load(); }, [load]));

  async function toggleRoutine(period: "matin" | "soir") {
    const next = { ...routineDone, [period]: !routineDone[period] };
    setRoutineDone(next);
    await api.setLocal(`routine_${todayKey()}_${period}`, next[period] ? "1" : "0").catch(() => {});
  }

  const last = scans[0];

  const stats = useMemo(() => {
    const freq: Record<string, number> = {};
    scans.forEach((s) => s.result.forEach((c: any) => { if (c.detected) freq[c.id] = (freq[c.id] || 0) + 1; }));
    const top = Object.entries(freq).sort((a, b) => b[1] - a[1])[0];
    let trend: "down" | "up" | "stable" | null = null;
    if (scans.length >= 2) {
      const latestCount = scans[0].result.filter((c: any) => c.detected).length;
      const prevCount = scans[1].result.filter((c: any) => c.detected).length;
      trend = latestCount < prevCount ? "down" : latestCount > prevCount ? "up" : "stable";
    }
    return { totalScans: scans.length, topConcern: top ? labelOf(top[0]) : "—", trend };
  }, [scans]);

  const trendLabel = { down: "En amélioration", up: "À surveiller", stable: "Stable" } as const;
  const trendColor = { down: colors.sage, up: colors.clay, stable: colors.inkSoft } as const;
  const routinePct = Math.round(((routineDone.matin ? 1 : 0) + (routineDone.soir ? 1 : 0)) / 2 * 100);

  const concernRows = CONCERN_ORDER.map((id) => {
    const hit = last?.result.find((c: any) => c.id === id);
    const pct = hit?.detected ? Math.round(hit.confidence * 100) : 0;
    const status = scope[id]?.status || hit?.status || "fair";
    return { id, label: scope[id]?.label_fr || labelOf(id), pct, status };
  });

  return (
    <Screen>
      <GradientHeader height={168}>
        <Text style={{ fontFamily: fonts.body, fontSize: 13, color: colors.white, opacity: 0.85, marginBottom: 2 }}>
          Bonjour, {displayName}
        </Text>
        <Text style={{ fontFamily: fonts.heading, fontSize: 24, color: colors.white }}>Votre peau aujourd'hui</Text>
      </GradientHeader>
      <FlatList
        data={[]}
        keyExtractor={() => "x"}
        style={{ flex: 1 }}
        refreshControl={<RefreshControl refreshing={refreshing} onRefresh={async () => { setRefreshing(true); await load(); setRefreshing(false); }} />}
        contentContainerStyle={{ padding: 24, paddingTop: 20, paddingBottom: 40 }}
        renderItem={() => null}
        ListHeaderComponent={
          <View style={{ marginTop: -36 }}>
            <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 12, marginTop: 20 }}>
              <Card style={{ flexBasis: "47%", flexGrow: 1 }}>
                <Body style={{ fontSize: 11 }}>Scans effectués</Body>
                <Heading size={22} style={{ marginTop: 6 }}>{stats.totalScans}</Heading>
              </Card>
              <Card style={{ flexBasis: "47%", flexGrow: 1 }}>
                <Body style={{ fontSize: 11 }}>Type de peau</Body>
                <Body color={colors.ink} style={{ fontFamily: fonts.bodyBold, fontSize: 15, marginTop: 8 }}>
                  {skinType ? SKIN_TYPE_LABEL[skinType] || skinType : "Non renseigné"}
                </Body>
              </Card>
              <Card style={{ flexBasis: "47%", flexGrow: 1 }}>
                <Body style={{ fontSize: 11 }}>Suivi fréquent</Body>
                <Body color={colors.ink} style={{ fontFamily: fonts.bodyBold, fontSize: 15, marginTop: 8 }} numberOfLines={1}>
                  {scans.length ? stats.topConcern : "—"}
                </Body>
                {stats.trend && (
                  <Body style={{ fontSize: 11, marginTop: 4, color: trendColor[stats.trend] }}>{trendLabel[stats.trend]}</Body>
                )}
              </Card>
              <Card style={{ flexBasis: "47%", flexGrow: 1 }}>
                <Body style={{ fontSize: 11 }}>Routine aujourd'hui</Body>
                <Heading size={22} style={{ marginTop: 6 }}>{routinePct}%</Heading>
              </Card>
            </View>

            {last ? (
              <Card style={{ marginTop: 12, flexDirection: "row", alignItems: "center", gap: 14 }}>
                <View style={{ width: 56, height: 56, borderRadius: 14, backgroundColor: colors.creamDark }} />
                <View>
                  <Body style={{ fontSize: 12 }}>Dernier scan</Body>
                  <Body color={colors.ink} style={{ fontFamily: fonts.bodyMedium, fontSize: 15, marginTop: 2 }}>
                    {new Date(last.created_at).toLocaleDateString("fr-FR", { day: "numeric", month: "long", hour: "2-digit", minute: "2-digit" })}
                  </Body>
                </View>
              </Card>
            ) : (
              <Card style={{ marginTop: 12 }}>
                <Body color={colors.ink} style={{ fontFamily: fonts.bodyMedium, fontSize: 15 }}>Aucun scan pour l'instant</Body>
                <Body style={{ marginTop: 4 }}>Faites votre premier scan du visage pour commencer votre suivi.</Body>
              </Card>
            )}

            <Body style={{ marginTop: 24, marginBottom: 10, fontFamily: fonts.heading, fontSize: 17, color: colors.ink }}>
              Vue d'ensemble
            </Body>
            <Card>
              {concernRows.map((row, i) => (
                <View key={row.id} style={{ marginTop: i === 0 ? 0 : 14 }}>
                  <View style={{ flexDirection: "row", justifyContent: "space-between", marginBottom: 6 }}>
                    <Body color={colors.ink} style={{ fontFamily: fonts.bodyMedium, fontSize: 13 }}>{row.label}</Body>
                    <Body style={{ fontSize: 12 }}>{row.pct}%</Body>
                  </View>
                  <View style={{ height: 6, borderRadius: 3, backgroundColor: colors.creamDark, overflow: "hidden" }}>
                    <View style={{ height: 6, borderRadius: 3, width: `${row.pct}%`, backgroundColor: row.pct > 0 ? colors.clay : colors.creamDark }} />
                  </View>
                </View>
              ))}
            </Card>

            <Body style={{ marginTop: 24, marginBottom: 10, fontFamily: fonts.heading, fontSize: 17, color: colors.ink }}>
              Routine du jour
            </Body>
            <Card>
              <RoutineRow
                label="Matin"
                text="Nettoyant doux, hydratant, protection solaire"
                done={routineDone.matin}
                onToggle={() => toggleRoutine("matin")}
              />
              <View style={{ height: 1, backgroundColor: colors.creamDark, marginVertical: 14 }} />
              <RoutineRow
                label="Soir"
                text="Démaquillage, nettoyant, soin ciblé"
                done={routineDone.soir}
                onToggle={() => toggleRoutine("soir")}
              />
            </Card>

            <PrimaryButton title="Discuter avec l'assistant" onPress={() => navigation.navigate("Assistant")} style={{ marginTop: 24 }} />
          </View>
        }
      />
    </Screen>
  );
}

function RoutineRow({ label, text, done, onToggle }: { label: string; text: string; done: boolean; onToggle: () => void }) {
  return (
    <Pressable onPress={onToggle} style={{ flexDirection: "row", alignItems: "center", gap: 12 }}>
      <View
        style={{
          width: 24, height: 24, borderRadius: radii.sm,
          borderWidth: 1.5, borderColor: done ? colors.sage : "#E8DDCD",
          backgroundColor: done ? colors.sage : "transparent",
          alignItems: "center", justifyContent: "center",
        }}
      >
        {done && <Text style={{ color: colors.white, fontSize: 13, fontFamily: fonts.bodyBold }}>✓</Text>}
      </View>
      <View style={{ flex: 1 }}>
        <Body color={colors.ink} style={{ fontFamily: fonts.bodyBold, fontSize: 14 }}>{label}</Body>
        <Body style={{ fontSize: 12, marginTop: 2 }}>{text}</Body>
      </View>
    </Pressable>
  );
}

function labelOf(id: string) {
  const map: Record<string, string> = {
    acne: "Acné", dark_spots: "Taches", wrinkles: "Rides", blackhead: "Points noirs",
    whitehead: "Points blancs", eye_bag: "Poches", dark_circle: "Cernes",
    pores_dilates: "Pores dilatés", rougeurs_sensibilite: "Rougeurs",
  };
  return map[id] || id;
}
