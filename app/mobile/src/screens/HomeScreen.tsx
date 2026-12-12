import React, { useCallback, useState } from "react";
import { View, Text, ScrollView, Pressable, RefreshControl, ActivityIndicator } from "react-native";
import { useFocusEffect } from "@react-navigation/native";
import Svg, { Path, Circle } from "react-native-svg";
import { Screen, Heading, Body, Card, PrimaryButton } from "../components";
import GradientHeader from "../GradientHeader";
import { RingGauge, RadarChart } from "../charts";
import { useAuth } from "../AuthContext";
import * as api from "../api";
import { colors, fonts, concernColor } from "../theme";

const SKIN_TYPE_LABEL: Record<string, string> = {
  normale: "Normale", seche: "Sèche", grasse: "Grasse", mixte: "Mixte", sensible: "Sensible",
};

const SKIN_TYPE_TIPS: Record<string, string> = {
  normale: "Peau équilibrée : une routine simple et constante suffit à la garder ainsi.",
  seche: "Misez sur l'hydratation : une crème riche matin et soir évite les tiraillements.",
  grasse: "Un nettoyage doux et des soins non comédogènes limitent l'excès de sébum.",
  mixte: "Adaptez par zone : plus léger sur la zone T, plus riche sur les joues.",
  sensible: "Préférez des formules sans parfum, et testez chaque nouveauté sur une petite zone.",
};

function initials(name: string) {
  const parts = name.trim().split(/\s+/).filter(Boolean);
  return (parts[0]?.[0] || "?").toUpperCase() + (parts[1]?.[0] || "").toUpperCase();
}

function healthTier(score: number) {
  if (score >= 75) return { color: colors.sage, label: "Peau en bonne santé" };
  if (score >= 45) return { color: colors.gold, label: "Quelques points à surveiller" };
  return { color: colors.danger, label: "Attention recommandée" };
}

function BellButton({ unreadCount, onPress }: { unreadCount: number; onPress: () => void }) {
  return (
    <Pressable onPress={onPress} style={{ width: 36, height: 36, alignItems: "center", justifyContent: "center" }}>
      <Svg width={22} height={22} viewBox="0 0 24 24" fill="none">
        <Path
          d="M12 4.5C9.5 4.5 7.8 6.4 7.8 8.9V12.3C7.8 13.1 7.5 13.9 6.9 14.5L5.8 15.6C5.3 16.1 5.7 17 6.4 17H17.6C18.3 17 18.7 16.1 18.2 15.6L17.1 14.5C16.5 13.9 16.2 13.1 16.2 12.3V8.9C16.2 6.4 14.5 4.5 12 4.5Z"
          stroke={colors.white}
          strokeWidth={1.7}
          strokeLinejoin="round"
        />
        <Path d="M10.2 19.2C10.5 19.9 11.2 20.3 12 20.3C12.8 20.3 13.5 19.9 13.8 19.2" stroke={colors.white} strokeWidth={1.7} strokeLinecap="round" />
      </Svg>
      {unreadCount > 0 && (
        <View style={{
          position: "absolute", top: 2, right: 2, minWidth: 16, height: 16, borderRadius: 8,
          backgroundColor: colors.danger, alignItems: "center", justifyContent: "center", paddingHorizontal: 3,
        }}>
          <Text style={{ color: colors.white, fontSize: 9, fontFamily: fonts.bodyBold }}>{unreadCount > 9 ? "9+" : unreadCount}</Text>
        </View>
      )}
    </Pressable>
  );
}

function DropletIcon({ color, size = 22 }: { color: string; size?: number }) {
  return (
    <Svg width={size} height={size} viewBox="0 0 24 24" fill="none">
      <Path
        d="M12 3.5C12 3.5 6 10.8 6 15.2C6 18.6 8.7 21 12 21C15.3 21 18 18.6 18 15.2C18 10.8 12 3.5 12 3.5Z"
        stroke={color}
        strokeWidth={1.7}
        strokeLinejoin="round"
      />
    </Svg>
  );
}

function SparkleIcon({ color, size = 22 }: { color: string; size?: number }) {
  return (
    <Svg width={size} height={size} viewBox="0 0 24 24" fill="none">
      <Path
        d="M12 3L13.6 9.2C13.9 10.4 14.8 11.4 16 11.8L21 13.5L16 15.2C14.8 15.6 13.9 16.6 13.6 17.8L12 24L10.4 17.8C10.1 16.6 9.2 15.6 8 15.2L3 13.5L8 11.8C9.2 11.4 10.1 10.4 10.4 9.2L12 3Z"
        fill={color}
      />
    </Svg>
  );
}

export default function HomeScreen({ navigation }: any) {
  const { displayName } = useAuth();
  const [scans, setScans] = useState<any[]>([]);
  const [skinType, setSkinType] = useState<string | null>(null);
  const [dashboard, setDashboard] = useState<api.Dashboard | null>(null);
  const [routine, setRoutine] = useState<api.Routine | null>(null);
  const [unreadCount, setUnreadCount] = useState(0);
  const [loadingInitial, setLoadingInitial] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const [rows, profile, data] = await Promise.all([api.listScans(), api.me(), api.getDashboard()]);
      setScans(rows);
      setSkinType(profile.skin_type);
      setDashboard(data);
      if (data.has_scan) setRoutine(data.routine);
    } catch {}
    try {
      const notif = await api.listNotifications();
      setUnreadCount(notif.unread_count);
    } catch {}
    setLoadingInitial(false);
  }, []);

  useFocusEffect(useCallback(() => { load(); }, [load]));

  const hasScan = dashboard?.has_scan === true;
  const tier = hasScan ? healthTier(dashboard.health_score) : null;

  const header = (
    <GradientHeader height={200}>
      <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center" }}>
        <View style={{ flexDirection: "row", alignItems: "center", gap: 10 }}>
          <View style={{
            width: 38, height: 38, borderRadius: 19, backgroundColor: "rgba(255,255,255,0.22)",
            borderWidth: 1.5, borderColor: "rgba(255,255,255,0.5)", alignItems: "center", justifyContent: "center",
          }}>
            <Text style={{ color: colors.white, fontFamily: fonts.bodyBold, fontSize: 13 }}>{initials(displayName || "?")}</Text>
          </View>
          {hasScan && (
            <View style={{ backgroundColor: "rgba(255,255,255,0.22)", borderRadius: 999, paddingHorizontal: 10, paddingVertical: 4 }}>
              <Text style={{ color: colors.white, fontFamily: fonts.bodyBold, fontSize: 12 }}>{dashboard.health_score}% Santé</Text>
            </View>
          )}
        </View>
        <BellButton unreadCount={unreadCount} onPress={() => navigation.navigate("Notifications")} />
      </View>
      <View style={{ marginTop: 18 }}>
        <Text style={{ fontFamily: fonts.heading, fontSize: 26, color: colors.white }}>Bonjour, {displayName}</Text>
        <Text style={{ fontFamily: fonts.body, fontSize: 13, color: colors.white, opacity: 0.85, marginTop: 2 }}>
          {tier ? tier.label : "Votre peau vous attend"}
        </Text>
      </View>
    </GradientHeader>
  );

  if (loadingInitial) {
    return (
      <Screen>
        {header}
        <View style={{ flex: 1, alignItems: "center", justifyContent: "center", marginTop: -36 }}>
          <ActivityIndicator color={colors.clay} size="large" />
        </View>
      </Screen>
    );
  }

  if (!dashboard || !dashboard.has_scan) {
    return (
      <Screen>
        {header}
        <View style={{ padding: 24, marginTop: -36 }}>
          <Card>
            <Body color={colors.ink} style={{ fontFamily: fonts.bodyMedium, fontSize: 15 }}>Aucun scan pour l'instant</Body>
            <Body style={{ marginTop: 4 }}>Faites votre premier scan du visage pour commencer votre suivi.</Body>
          </Card>
          <PrimaryButton title="Scanner mon visage" onPress={() => navigation.navigate("Scanner")} style={{ marginTop: 16 }} />
        </View>
      </Screen>
    );
  }

  const sorted = [...dashboard.concern_scores].sort((a, b) => b.severity - a.severity);
  const featured = sorted.slice(0, 3);
  const rest = sorted.slice(3);
  const byId = Object.fromEntries(dashboard.analysis.map((a) => [a.id, a]));

  function goAskAbout(label: string) {
    navigation.navigate("Main", { screen: "Assistant", params: { prefill: `Explique-moi ce que signifie "${label}" sur mon scan.` } });
  }

  return (
    <Screen>
      {header}
      <ScrollView
        contentContainerStyle={{ padding: 24, paddingTop: 0, paddingBottom: 40 }}
        refreshControl={<RefreshControl refreshing={refreshing} onRefresh={async () => { setRefreshing(true); await load(); setRefreshing(false); }} />}
      >
        <Card style={{ marginTop: -36, flexDirection: "row", alignItems: "center" }}>
          <View style={{ flex: 1 }}>
            <Body style={{ fontSize: 12 }}>Score de peau</Body>
            <Heading size={34} style={{ marginTop: 2 }}>{dashboard.health_score}%</Heading>
            <Body style={{ fontSize: 11, marginTop: 4 }}>
              Dernier scan {new Date(dashboard.last_scan_at).toLocaleDateString("fr-FR", { day: "numeric", month: "long" })}
            </Body>
          </View>
          <RingGauge value={dashboard.health_score} size={84} strokeWidth={8} color={tier!.color} />
        </Card>

        <Card style={{ marginTop: 12, flexDirection: "row", alignItems: "center", gap: 14 }}>
          <View style={{ width: 48, height: 48, borderRadius: 24, backgroundColor: colors.sageLight, alignItems: "center", justifyContent: "center" }}>
            <DropletIcon color={colors.sage} />
          </View>
          <View style={{ flex: 1 }}>
            <Body style={{ fontSize: 11 }}>Profil de peau</Body>
            <Body color={colors.ink} style={{ fontFamily: fonts.bodyBold, fontSize: 15, marginTop: 2 }}>
              {skinType ? SKIN_TYPE_LABEL[skinType] || skinType : "Non renseigné"}
            </Body>
            {!!skinType && SKIN_TYPE_TIPS[skinType] && (
              <Body style={{ fontSize: 11, marginTop: 4 }}>{SKIN_TYPE_TIPS[skinType]}</Body>
            )}
          </View>
        </Card>

        <Body style={{ marginTop: 24, marginBottom: 10, fontFamily: fonts.heading, fontSize: 17, color: colors.ink }}>
          Vos points clés
        </Body>
        <View style={{ flexDirection: "row", gap: 10 }}>
          {featured.map((c) => (
            <Pressable key={c.id} onPress={() => goAskAbout(c.label)} style={{ flex: 1 }}>
              <Card style={{ alignItems: "center", paddingVertical: 16, paddingHorizontal: 6 }}>
                <RingGauge value={c.severity} size={58} strokeWidth={5} color={concernColor(c.id)} />
                <Body style={{ fontSize: 11, marginTop: 8, textAlign: "center" }}>{c.label}</Body>
              </Card>
            </Pressable>
          ))}
        </View>

        {rest.length > 0 && (
          <ScrollView horizontal showsHorizontalScrollIndicator={false} style={{ marginTop: 14 }}>
            <View style={{ flexDirection: "row", gap: 14, paddingRight: 8 }}>
              {rest.map((c) => (
                <RingGauge key={c.id} value={c.severity} size={56} strokeWidth={5} color={concernColor(c.id)} label={c.label} />
              ))}
            </View>
          </ScrollView>
        )}

        <Body style={{ marginTop: 24, marginBottom: 10, fontFamily: fonts.heading, fontSize: 17, color: colors.ink }}>
          Carte de clarté
        </Body>
        <Card style={{ alignItems: "center" }}>
          <RadarChart data={dashboard.radar.map((r) => ({ label: r.label, value: r.clarity }))} size={290} />
          <Body style={{ marginTop: 8, fontSize: 11, textAlign: "center" }}>
            Plus la valeur est élevée, moins le signe est marqué.
          </Body>
        </Card>

        {dashboard.analysis.length > 0 && (
          <>
            <Body style={{ marginTop: 24, marginBottom: 10, fontFamily: fonts.heading, fontSize: 17, color: colors.ink }}>
              Analyse détaillée
            </Body>
            <Card>
              {dashboard.analysis.map((a, i) => {
                const open = expandedId === a.id;
                return (
                  <View key={a.id} style={{ marginTop: i === 0 ? 0 : 10 }}>
                    <Pressable
                      onPress={() => setExpandedId(open ? null : a.id)}
                      style={{ flexDirection: "row", alignItems: "center" }}
                    >
                      <View style={{ width: 8, height: 8, borderRadius: 4, backgroundColor: concernColor(a.id), marginRight: 10 }} />
                      <Body color={colors.ink} style={{ fontFamily: fonts.bodyBold, fontSize: 13, flex: 1 }}>{a.label}</Body>
                      <Body style={{ fontSize: 11, marginRight: 6 }}>{a.severity}%</Body>
                      <Text style={{ color: colors.inkSoft, fontSize: 12 }}>{open ? "▲" : "▼"}</Text>
                    </Pressable>
                    {open && (
                      <View style={{ marginTop: 8, marginLeft: 18 }}>
                        {!!a.symptoms && <Body style={{ fontSize: 11, marginTop: 4 }}>Symptômes : {a.symptoms}</Body>}
                        {!!a.causes && <Body style={{ fontSize: 11, marginTop: 4 }}>Causes probables : {a.causes}</Body>}
                        {!!a.care_general && <Body style={{ fontSize: 11, marginTop: 4, fontFamily: fonts.bodyMedium, color: colors.ink }}>Conseil : {a.care_general}</Body>}
                      </View>
                    )}
                    {i < dashboard.analysis.length - 1 && <View style={{ height: 1, backgroundColor: colors.creamDark, marginTop: 10 }} />}
                  </View>
                );
              })}
            </Card>
          </>
        )}

        <Pressable onPress={() => navigation.navigate("Routine")} style={{ marginTop: 24 }}>
          <Card style={{ backgroundColor: colors.clayDark, flexDirection: "row", alignItems: "center" }}>
            <View style={{ width: 44, height: 44, borderRadius: 22, backgroundColor: "rgba(255,255,255,0.18)", alignItems: "center", justifyContent: "center" }}>
              <SparkleIcon color={colors.white} size={20} />
            </View>
            <View style={{ flex: 1, paddingHorizontal: 14 }}>
              <Text style={{ fontFamily: fonts.bodyBold, fontSize: 15, color: colors.white }}>Votre routine du jour</Text>
              <Text style={{ fontFamily: fonts.body, fontSize: 12, color: colors.white, opacity: 0.85, marginTop: 2 }}>
                {routine ? `${routine.products.length} produits · ${routine.total_tnd} TND` : "Voir les produits recommandés"}
              </Text>
            </View>
            <Text style={{ fontFamily: fonts.bodyBold, fontSize: 18, color: colors.white }}>→</Text>
          </Card>
        </Pressable>

        <PrimaryButton
          title="Discuter avec l'assistant"
          variant="ghost"
          onPress={() => navigation.navigate("Main", { screen: "Assistant" })}
          style={{ marginTop: 12 }}
        />
      </ScrollView>
    </Screen>
  );
}
