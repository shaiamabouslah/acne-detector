import React, { useState } from "react";
import { Text, View } from "react-native";
import { useAuth } from "../AuthContext";
import { Body, PrimaryButton, Input } from "../components";
import { colors, fonts } from "../theme";
import AuthLayout from "./AuthLayout";

export default function RegisterScreen({ navigation }: any) {
  const { signUp } = useAuth();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function onSubmit() {
    if (!name || !email || !password) {
      setError("Remplissez tous les champs.");
      return;
    }
    if (password.length < 6) {
      setError("Le mot de passe doit contenir au moins 6 caractères.");
      return;
    }
    setError("");
    setLoading(true);
    try {
      await signUp(email, password, name);
    } catch (e: any) {
      setError(e.message || "Inscription impossible.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <AuthLayout title="Créer un compte" subtitle="Votre historique de peau vous suivra d'une session à l'autre.">
      <Input placeholder="Votre prénom" value={name} onChangeText={setName} style={{ marginBottom: 12 }} />
      <Input placeholder="email@exemple.com" autoCapitalize="none" keyboardType="email-address" value={email} onChangeText={setEmail} style={{ marginBottom: 12 }} />
      <Input placeholder="Mot de passe" secureTextEntry value={password} onChangeText={setPassword} style={{ marginBottom: 8 }} />

      {error ? <Text style={{ color: colors.danger, fontFamily: fonts.body, fontSize: 13, marginBottom: 8 }}>{error}</Text> : null}

      <PrimaryButton title="Créer mon compte" onPress={onSubmit} loading={loading} style={{ marginTop: 8 }} />

      <View style={{ flexDirection: "row", justifyContent: "center", marginTop: 22 }}>
        <Body>Déjà un compte ? </Body>
        <Text onPress={() => navigation.navigate("Login")} style={{ fontFamily: fonts.bodyBold, color: colors.clay, fontSize: 14 }}>
          Se connecter
        </Text>
      </View>
    </AuthLayout>
  );
}
