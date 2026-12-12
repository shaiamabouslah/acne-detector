import React, { useState } from "react";
import { View, FlatList, Pressable } from "react-native";
import { Screen, Heading, Body, Card, StatusBadge, PrimaryButton } from "../components";
import AnnotatedPhoto from "../AnnotatedPhoto";
import * as api from "../api";
import { colors, fonts } from "../theme";

const LABELS: Record<string, string> = {
  acne: "Acné", dark_spots: "Taches", wrinkles: "Rides", blackhead: "Points noirs",
  whitehead: "Points blancs", eye_bag: "Poches", dark_circle: "Cernes",
  pores_dilates: "Pores dilatés", rougeurs_sensibilite: "Rougeurs",
};

export default function ResultsScreen({ route, navigation }: any) {
  const { scanId, result, uri } = route.params;
  const [opening, setOpening] = useState(false);
  const detected = result.filter((c: any) => c.detected).sort((a: any, b: any) => b.confidence - a.confidence);
  const notDetected = result.filter((c: any) => !c.detected);
  const located = detected.filter((c: any) => c.boxes && c.boxes.length);

  async function askAssistant() {
    setOpening(true);
    try {
      const { conversation_id } = await api.openChatForScan(scanId);
      // Results lives in the root stack, outside the tab navigator - navigating
      // straight to "Assistant" (a tab) with params silently no-ops there, so we
      // have to address it through the tab navigator's own route, "Main".
      navigation.navigate("Main", { screen: "Assistant", params: { scanId, conversationId: conversation_id } });
    } catch {
      navigation.navigate("Main", { screen: "Assistant", params: { scanId } });
    } finally {
      setOpening(false);
    }
  }

  return (
    <Screen>
      <FlatList
        data={detected}
        keyExtractor={(i) => i.id}
        contentContainerStyle={{ padding: 24, paddingBottom: 40 }}
        ListHeaderComponent={
          <View style={{ marginBottom: 16 }}>
            {uri && (
              <View style={{ marginBottom: 20 }}>
                <AnnotatedPhoto uri={uri} result={result} />
                {located.length > 0 && (
                  <Body style={{ fontSize: 11, marginTop: 8 }}>
                    Zones localisées par la détection : {located.map((c: any) => LABELS[c.id]).join(", ")}.
                  </Body>
                )}
              </View>
            )}
            <Heading>Résultats du scan</Heading>
            <Body style={{ marginTop: 6 }}>
              {detected.length
                ? `${detected.length} point${detected.length > 1 ? "s" : ""} d'attention repéré${detected.length > 1 ? "s" : ""}.`
                : "Rien de particulier repéré sur cette photo."}
            </Body>
          </View>
        }
        renderItem={({ item }) => (
          <Pressable
            onPress={() => navigation.navigate("Main", { screen: "Assistant", params: { scanId, prefill: `Explique-moi ce que signifie "${LABELS[item.id]}" sur mon scan.` } })}
          >
            <Card style={{ marginBottom: 12, flexDirection: "row", alignItems: "center", justifyContent: "space-between" }}>
              <View>
                <Body color={colors.ink} style={{ fontFamily: fonts.bodyBold, fontSize: 15 }}>{LABELS[item.id]}</Body>
                <StatusBadge status={item.status} />
              </View>
              <Heading size={24}>{Math.round(item.confidence * 100)}%</Heading>
            </Card>
          </Pressable>
        )}
        ListFooterComponent={
          <View style={{ marginTop: 8 }}>
            {notDetected.length > 0 && (
              <Body style={{ fontSize: 12, marginBottom: 20 }}>
                Non détecté sur cette photo : {notDetected.map((c: any) => LABELS[c.id]).join(", ")}.
              </Body>
            )}
            <PrimaryButton title="Demander des conseils à l'assistant" onPress={askAssistant} loading={opening} />
          </View>
        }
      />
    </Screen>
  );
}
