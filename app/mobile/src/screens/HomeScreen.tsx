import React, { useCallback, useState } from "react";
import { View, Text, ScrollView, Pressable, RefreshControl } from "react-native";
import { useFocusEffect } from "@react-navigation/native";
import Svg, { Path } from "react-native-svg";
import { Screen, Heading, Body, Card, Input, PrimaryButton } from "../components";
import GradientHeader from "../GradientHeader";
import { RingGauge, RadarChart } from "../charts";
import { ProductIcon } from "../productIcons";
import { useAuth } from "../AuthContext";
import * as api from "../api";
import { colors, fonts } from "../theme";

const SKIN_TYPE_LABEL: Record<string, string> = {
  normale: "Normale", seche: "Sèche", grasse: "Grasse", mixte: "Mixte", sensible: "Sensible",
};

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

function severityColor(value: number) {
  if (value < 33) return colors.sage;
  if (value < 66) return colors.gold;
  return colors.danger;
}

export default function HomeScreen({ navigation }: any) {
  const { displayName } = useAuth();
  const [scans, setScans] = useState<any[]>([]);
  const [skinType, setSkinType] = useState<string | null>(null);
  const [dashboard, setDashboard] = useState<api.Dashboard | null>(null);
  const [routine, setRoutine] = useState<api.Routine | null>(null);
  const [unreadCount, setUnreadCount] = useState(0);
  const [budget, setBudget] = useState("");
  const [maxProducts, setMaxProducts] = useState("");
  const [recomputing, setRecomputing] = useState(false);
  const [refreshing, setRefreshing] = useState(false);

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
  }, []);

  useFocusEffect(useCallback(() => { load(); }, [load]));

  async function applyConstraints() {
    setRecomputing(true);
    try {
      const next = await api.recomputeRoutine({
        budget_tnd: budget.trim() ? Number(budget) : null,
        max_products: maxProducts.trim() ? Number(maxProducts) : null,
      });
      setRoutine(next);
    } catch {}
    setRecomputing(false);
  }

  const last = scans[0];

  const header = (
    <GradientHeader height={168}>
      <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "flex-end" }}>
        <View>
          <Text style={{ fontFamily: fonts.body, fontSize: 13, color: colors.white, opacity: 0.85, marginBottom: 2 }}>
            Bonjour, {displayName}
          </Text>
          <Text style={{ fontFamily: fonts.heading, fontSize: 24, color: colors.white }}>Votre peau aujourd'hui</Text>
        </View>
        <BellButton unreadCount={unreadCount} onPress={() => navigation.navigate("Notifications")} />
      </View>
    </GradientHeader>
  );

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

  return (
    <Screen>
      {header}
      <ScrollView
        contentContainerStyle={{ padding: 24, paddingTop: 0, paddingBottom: 40 }}
        refreshControl={<RefreshControl refreshing={refreshing} onRefresh={async () => { setRefreshing(true); await load(); setRefreshing(false); }} />}
      >
        <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 12, marginTop: -36 }}>
          <Card style={{ flexBasis: "47%", flexGrow: 1 }}>
            <Body style={{ fontSize: 11 }}>Scans effectués</Body>
            <Heading size={22} style={{ marginTop: 6 }}>{scans.length}</Heading>
          </Card>
          <Card style={{ flexBasis: "47%", flexGrow: 1 }}>
            <Body style={{ fontSize: 11 }}>Type de peau</Body>
            <Body color={colors.ink} style={{ fontFamily: fonts.bodyBold, fontSize: 15, marginTop: 8 }}>
              {skinType ? SKIN_TYPE_LABEL[skinType] || skinType : "Non renseigné"}
            </Body>
          </Card>
        </View>

        {last && (
          <Card style={{ marginTop: 12, flexDirection: "row", alignItems: "center", gap: 14 }}>
            <View style={{ width: 56, height: 56, borderRadius: 14, backgroundColor: colors.creamDark }} />
            <View>
              <Body style={{ fontSize: 12 }}>Dernier scan</Body>
              <Body color={colors.ink} style={{ fontFamily: fonts.bodyMedium, fontSize: 15, marginTop: 2 }}>
                {new Date(last.created_at).toLocaleDateString("fr-FR", { day: "numeric", month: "long", hour: "2-digit", minute: "2-digit" })}
              </Body>
            </View>
          </Card>
        )}

        <View style={{ alignItems: "center", marginTop: 20 }}>
          <Card style={{ alignItems: "center", paddingVertical: 24, width: "100%" }}>
            <Body style={{ fontSize: 12 }}>Santé de la peau</Body>
            <View style={{ marginTop: 10 }}>
              <RingGauge value={dashboard.health_score} size={120} strokeWidth={10} color={colors.sage} />
            </View>
          </Card>
        </View>

        <Body style={{ marginTop: 24, marginBottom: 10, fontFamily: fonts.heading, fontSize: 17, color: colors.ink }}>
          Par préoccupation
        </Body>
        <ScrollView horizontal showsHorizontalScrollIndicator={false}>
          <View style={{ flexDirection: "row", gap: 16, paddingRight: 8 }}>
            {dashboard.concern_scores.map((c) => (
              <RingGauge key={c.id} value={c.severity} size={78} strokeWidth={6} color={severityColor(c.severity)} label={c.label} />
            ))}
          </View>
        </ScrollView>

        <Body style={{ marginTop: 24, marginBottom: 10, fontFamily: fonts.heading, fontSize: 17, color: colors.ink }}>
          Carte de clarté
        </Body>
        <Card style={{ alignItems: "center" }}>
          <RadarChart data={dashboard.radar.map((r) => ({ label: r.label, value: r.clarity }))} size={300} />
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
              {dashboard.analysis.map((a, i) => (
                <View key={a.id} style={{ flexDirection: "row", marginTop: i === 0 ? 0 : 18 }}>
                  <View style={{ width: 4, borderRadius: 2, backgroundColor: severityColor(a.severity), marginRight: 12 }} />
                  <View style={{ flex: 1 }}>
                    <View style={{ flexDirection: "row", alignItems: "center", gap: 8 }}>
                      <Body color={colors.ink} style={{ fontFamily: fonts.bodyBold, fontSize: 13 }}>{a.label}</Body>
                      <Body style={{ fontSize: 11 }}>{a.severity}%</Body>
                    </View>
                    {!!a.symptoms && <Body style={{ fontSize: 11, marginTop: 4 }}>Symptômes : {a.symptoms}</Body>}
                    {!!a.causes && <Body style={{ fontSize: 11, marginTop: 4 }}>Causes probables : {a.causes}</Body>}
                    {!!a.care_general && <Body style={{ fontSize: 11, marginTop: 4, fontFamily: fonts.bodyMedium, color: colors.ink }}>Conseil : {a.care_general}</Body>}
                  </View>
                </View>
              ))}
            </Card>
          </>
        )}

        <Body style={{ marginTop: 24, marginBottom: 2, fontFamily: fonts.heading, fontSize: 17, color: colors.ink }}>
          Routine recommandée
        </Body>
        <Body style={{ marginBottom: 10, fontSize: 11 }}>
          Produits réels en vente en Tunisie, choisis d'après l'analyse ci-dessus (prix indicatifs, à vérifier en pharmacie).
        </Body>
        <Card>
          {routine?.products.map((p, i) => {
            const tierColor = p.tier === "premium" ? colors.gold : colors.sage;
            const tierBg = p.tier === "premium" ? colors.goldLight : colors.sageLight;
            return (
              <View key={p.id} style={{ flexDirection: "row", alignItems: "center", marginTop: i === 0 ? 0 : 14 }}>
                <View style={{ width: 46, height: 46, borderRadius: 14, backgroundColor: tierBg, alignItems: "center", justifyContent: "center" }}>
                  <ProductIcon kind={p.kind} color={tierColor} size={26} />
                </View>
                <View style={{ flex: 1, paddingHorizontal: 12 }}>
                  <Body color={colors.ink} style={{ fontFamily: fonts.bodyMedium, fontSize: 13 }}>{p.label}</Body>
                  <View style={{ flexDirection: "row", alignItems: "center", gap: 6, marginTop: 3 }}>
                    <View style={{ paddingHorizontal: 7, paddingVertical: 1.5, borderRadius: 999, backgroundColor: tierBg }}>
                      <Text style={{ fontFamily: fonts.bodyBold, fontSize: 9, color: tierColor, textTransform: "uppercase" }}>
                        {p.tier === "premium" ? "Premium" : "Économique"}
                      </Text>
                    </View>
                    <Body style={{ fontSize: 11 }}>{p.reason}</Body>
                  </View>
                </View>
                <Body color={colors.ink} style={{ fontFamily: fonts.bodyBold, fontSize: 13 }}>{p.price_tnd} TND</Body>
              </View>
            );
          })}
          <View style={{ height: 1, backgroundColor: colors.creamDark, marginVertical: 14 }} />
          <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
            <Body color={colors.ink} style={{ fontFamily: fonts.bodyBold, fontSize: 14 }}>Total</Body>
            <Body color={colors.ink} style={{ fontFamily: fonts.bodyBold, fontSize: 14 }}>{routine?.total_tnd} TND</Body>
          </View>
          {!!routine?.skipped.length && (
            <Body style={{ marginTop: 10, fontSize: 11, color: colors.danger }}>
              Non inclus (budget/limite dépassé) : {routine.skipped.map((s) => s.label).join(", ")}
            </Body>
          )}

          <Body style={{ marginTop: 18, marginBottom: 8, fontSize: 12 }}>
            Changer les suggestions de l'assistant :
          </Body>
          <View style={{ flexDirection: "row", gap: 10 }}>
            <Input style={{ flex: 1 }} placeholder="Budget (TND)" keyboardType="numeric" value={budget} onChangeText={setBudget} />
            <Input style={{ flex: 1 }} placeholder="Nb. produits" keyboardType="numeric" value={maxProducts} onChangeText={setMaxProducts} />
          </View>
          <PrimaryButton title="Recalculer" onPress={applyConstraints} loading={recomputing} style={{ marginTop: 12 }} />
        </Card>

        <PrimaryButton title="Discuter avec l'assistant" onPress={() => navigation.navigate("Assistant")} style={{ marginTop: 24 }} />
      </ScrollView>
    </Screen>
  );
}
