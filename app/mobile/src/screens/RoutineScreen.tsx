import React, { useCallback, useState } from "react";
import { View, Text, ScrollView } from "react-native";
import { useFocusEffect } from "@react-navigation/native";
import { Screen, Heading, Body, Card, Input, PrimaryButton } from "../components";
import { ProductIcon } from "../productIcons";
import * as api from "../api";
import { colors, fonts } from "../theme";

export default function RoutineScreen() {
  const [routine, setRoutine] = useState<api.Routine | null>(null);
  const [budget, setBudget] = useState("");
  const [maxProducts, setMaxProducts] = useState("");
  const [loading, setLoading] = useState(true);
  const [recomputing, setRecomputing] = useState(false);

  const load = useCallback(async () => {
    try {
      const data = await api.getDashboard();
      if (data.has_scan) setRoutine(data.routine);
    } catch {}
    setLoading(false);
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

  return (
    <Screen>
      <ScrollView contentContainerStyle={{ padding: 24, paddingBottom: 40 }}>
        <Heading>Votre routine</Heading>
        <Body style={{ marginTop: 6, marginBottom: 16 }}>
          Produits réels en vente en Tunisie, choisis d'après votre dernière analyse (prix indicatifs, à vérifier en pharmacie).
        </Body>

        {loading ? (
          <Body>Chargement...</Body>
        ) : !routine ? (
          <Card><Body>Aucune routine disponible pour le moment.</Body></Card>
        ) : (
          <Card>
            {routine.products.map((p, i) => {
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
              <Body color={colors.ink} style={{ fontFamily: fonts.bodyBold, fontSize: 14 }}>{routine.total_tnd} TND</Body>
            </View>
            {!!routine.skipped.length && (
              <Body style={{ marginTop: 10, fontSize: 11, color: colors.danger }}>
                Non inclus (budget/limite dépassé) : {routine.skipped.map((s) => s.label).join(", ")}
              </Body>
            )}

            <Body style={{ marginTop: 18, marginBottom: 8, fontSize: 12 }}>
              Changer les suggestions :
            </Body>
            <View style={{ flexDirection: "row", gap: 10 }}>
              <Input style={{ flex: 1 }} placeholder="Budget (TND)" keyboardType="numeric" value={budget} onChangeText={setBudget} />
              <Input style={{ flex: 1 }} placeholder="Nb. produits" keyboardType="numeric" value={maxProducts} onChangeText={setMaxProducts} />
            </View>
            <PrimaryButton title="Recalculer" onPress={applyConstraints} loading={recomputing} style={{ marginTop: 12 }} />
          </Card>
        )}
      </ScrollView>
    </Screen>
  );
}
