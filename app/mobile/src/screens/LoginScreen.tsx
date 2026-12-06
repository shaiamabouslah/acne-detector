import React, { useState } from "react";
import { Text, View } from "react-native";
import { useAuth } from "../AuthContext";
import { Body, PrimaryButton, Input } from "../components";
import { colors, fonts } from "../theme";
import AuthLayout from "./AuthLayout";

export default function LoginScreen({ navigation }: any) {
  const { signIn } = useAuth();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function onSubmit() {
    if (!email || !password) {
      setError("Entrez votre email et votre mot de passe.");
      return;
    }
    setError("");
    setLoading(true);
    try {
      await signIn(email, password);
    } catch (e: any) {
      setError(e.message || "Connexion impossible.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <AuthLayout title="Bon retour" subtitle="Connectez-vous pour retrouver votre suivi de peau.">
      <Input placeholder="email@exemple.com" autoCapitalize="none" keyboardType="email-address" value={email} onChangeText={setEmail} style={{ marginBottom: 12 }} />
      <Input placeholder="Mot de passe" secureTextEntry value={password} onChangeText={setPassword} style={{ marginBottom: 8 }} />

      {error ? <Text style={{ color: colors.danger, fontFamily: fonts.body, fontSize: 13, marginBottom: 8 }}>{error}</Text> : null}

      <PrimaryButton title="Se connecter" onPress={onSubmit} loading={loading} style={{ marginTop: 8 }} />

      <View style={{ flexDirection: "row", justifyContent: "center", marginTop: 22 }}>
        <Body>Pas encore de compte ? </Body>
        <Text onPress={() => navigation.navigate("Register")} style={{ fontFamily: fonts.bodyBold, color: colors.clay, fontSize: 14 }}>
          Créer un compte
        </Text>
      </View>
    </AuthLayout>
  );
}
