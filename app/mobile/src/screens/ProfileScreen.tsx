import React, { useEffect, useState } from "react";
import { View, Text, Pressable, ScrollView } from "react-native";
import { Screen, Body, Card, PrimaryButton, Input } from "../components";
import GradientHeader from "../GradientHeader";
import { useAuth } from "../AuthContext";
import * as api from "../api";
import { colors, fonts, radii } from "../theme";

const SKIN_TYPES = [
  { id: "normale", label: "Normale" },
  { id: "seche", label: "Sèche" },
  { id: "grasse", label: "Grasse" },
  { id: "mixte", label: "Mixte" },
  { id: "sensible", label: "Sensible" },
];

export default function ProfileScreen() {
  const { displayName, signOut } = useAuth();
  const [email, setEmail] = useState("");
  const [age, setAge] = useState("");
  const [weight, setWeight] = useState("");
  const [skinType, setSkinType] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    api.me().then((u) => {
      setEmail(u.email);
      setAge(u.age ? String(u.age) : "");
      setWeight(u.weight_kg ? String(u.weight_kg) : "");
      setSkinType(u.skin_type);
    }).catch(() => {});
  }, []);

  async function save() {
    setSaving(true);
    setSaved(false);
    try {
      await api.updateMe({
        age: age ? parseInt(age, 10) : undefined,
        weight_kg: weight ? parseFloat(weight) : undefined,
        skin_type: skinType || undefined,
      });
      setSaved(true);
    } catch {
    } finally {
      setSaving(false);
    }
  }

  return (
    <Screen>
      <GradientHeader height={150}>
        <Text style={{ fontFamily: fonts.heading, fontSize: 24, color: colors.white }}>Profil</Text>
      </GradientHeader>
      <ScrollView contentContainerStyle={{ padding: 24, marginTop: -36, paddingBottom: 40 }}>
        <Card style={{ flexDirection: "row", alignItems: "center", gap: 14 }}>
          <View style={{ width: 52, height: 52, borderRadius: 26, backgroundColor: colors.sageLight, alignItems: "center", justifyContent: "center" }}>
            <Body color={colors.sage} style={{ fontFamily: fonts.bodyBold, fontSize: 18 }}>
              {(displayName || "?").charAt(0).toUpperCase()}
            </Body>
          </View>
          <View>
            <Body color={colors.ink} style={{ fontFamily: fonts.bodyMedium, fontSize: 16 }}>{displayName}</Body>
            <Body style={{ fontSize: 13, marginTop: 2 }}>{email}</Body>
          </View>
        </Card>

        <Card style={{ marginTop: 16 }}>
          <Body color={colors.ink} style={{ fontFamily: fonts.bodyMedium, fontSize: 15 }}>Informations santé</Body>
          <Body style={{ fontSize: 12, marginTop: 4, marginBottom: 16 }}>
            Ces informations aident l'assistant IA à mieux adapter ses conseils à votre peau.
          </Body>

          <View style={{ flexDirection: "row", gap: 12 }}>
            <View style={{ flex: 1 }}>
              <Body style={{ fontSize: 12, marginBottom: 6 }}>Âge</Body>
              <Input placeholder="25" keyboardType="number-pad" value={age} onChangeText={setAge} />
            </View>
            <View style={{ flex: 1 }}>
              <Body style={{ fontSize: 12, marginBottom: 6 }}>Poids (kg)</Body>
              <Input placeholder="60" keyboardType="decimal-pad" value={weight} onChangeText={setWeight} />
            </View>
          </View>

          <Body style={{ fontSize: 12, marginTop: 16, marginBottom: 8 }}>Type de peau</Body>
          <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 8 }}>
            {SKIN_TYPES.map((t) => {
              const active = skinType === t.id;
              return (
                <Pressable
                  key={t.id}
                  onPress={() => setSkinType(t.id)}
                  style={{
                    paddingHorizontal: 14,
                    paddingVertical: 8,
                    borderRadius: radii.pill,
                    backgroundColor: active ? colors.clay : colors.cream,
                    borderWidth: 1,
                    borderColor: active ? colors.clay : "#E8DDCD",
                  }}
                >
                  <Text style={{ fontFamily: fonts.bodyMedium, fontSize: 13, color: active ? colors.white : colors.ink }}>
                    {t.label}
                  </Text>
                </Pressable>
              );
            })}
          </View>

          <PrimaryButton
            title={saved ? "Enregistré ✓" : "Enregistrer"}
            onPress={save}
            loading={saving}
            style={{ marginTop: 18 }}
          />
        </Card>

        <Card style={{ marginTop: 16 }}>
          <Body style={{ fontSize: 12 }}>
            Cette application ne pose pas de diagnostic médical. Les résultats et explications sont généraux et à
            titre informatif. En cas de doute, consultez un dermatologue.
          </Body>
        </Card>

        <PrimaryButton title="Se déconnecter" onPress={signOut} variant="ghost" style={{ marginTop: 24 }} />
      </ScrollView>
    </Screen>
  );
}
