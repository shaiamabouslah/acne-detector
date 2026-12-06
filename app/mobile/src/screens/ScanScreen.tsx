import React, { useState } from "react";
import { View, Image, Alert } from "react-native";
import * as ImagePicker from "expo-image-picker";
import Svg, { Circle, Path } from "react-native-svg";
import { Screen, Heading, Body, PrimaryButton, Card } from "../components";
import * as api from "../api";
import { colors, radii } from "../theme";

function CameraIcon() {
  return (
    <Svg width={30} height={30} viewBox="0 0 24 24" fill="none">
      <Path
        d="M4 8.5C4 7.67 4.67 7 5.5 7H7.8L8.6 5.4C8.86 4.86 9.4 4.5 10 4.5H14C14.6 4.5 15.14 4.86 15.4 5.4L16.2 7H18.5C19.33 7 20 7.67 20 8.5V17C20 17.83 19.33 18.5 18.5 18.5H5.5C4.67 18.5 4 17.83 4 17V8.5Z"
        stroke={colors.sage}
        strokeWidth={1.6}
      />
      <Circle cx={12} cy={12.5} r={3.4} stroke={colors.sage} strokeWidth={1.6} />
    </Svg>
  );
}

export default function ScanScreen({ navigation }: any) {
  const [uri, setUri] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function pick(fromCamera: boolean) {
    const perm = fromCamera
      ? await ImagePicker.requestCameraPermissionsAsync()
      : await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (!perm.granted) {
      Alert.alert("Autorisation requise", "L'accès à la caméra ou aux photos est nécessaire pour scanner votre visage.");
      return;
    }
    const result = fromCamera
      ? await ImagePicker.launchCameraAsync({ quality: 0.9, allowsEditing: true, aspect: [1, 1] })
      : await ImagePicker.launchImageLibraryAsync({ quality: 0.9, allowsEditing: true, aspect: [1, 1] });
    if (!result.canceled) setUri(result.assets[0].uri);
  }

  async function submit() {
    if (!uri) return;
    setLoading(true);
    try {
      const res = await api.uploadScan(uri);
      navigation.navigate("Results", { scanId: res.scan_id, result: res.result, uri });
      setUri(null);
    } catch (e: any) {
      Alert.alert("Échec de l'analyse", e.message || "Réessayez.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <Screen>
      <View style={{ padding: 24, flex: 1 }}>
        <Heading>Scanner votre visage</Heading>
        <Body style={{ marginTop: 6, marginBottom: 24 }}>
          Prenez une photo de face, bien éclairée, sans maquillage pour un résultat plus fiable.
        </Body>

        {uri ? (
          <Card style={{ padding: 0, overflow: "hidden", marginBottom: 20, height: 260 }}>
            <Image source={{ uri }} style={{ width: "100%", height: "100%" }} resizeMode="cover" />
          </Card>
        ) : (
          <View style={styles.dropzone}>
            <View style={styles.iconBadge}>
              <CameraIcon />
            </View>
            <Body color={colors.ink} style={{ fontFamily: "Manrope_500Medium", fontSize: 15, marginTop: 14 }}>
              Ajoutez une photo de votre visage
            </Body>
            <Body style={{ fontSize: 12, marginTop: 4, textAlign: "center", paddingHorizontal: 20 }}>
              Format carré, visage centré, lumière naturelle de préférence
            </Body>
          </View>
        )}

        <PrimaryButton title="Prendre une photo" onPress={() => pick(true)} variant="clay" />
        <View style={{ height: 12 }} />
        <PrimaryButton title="Choisir dans la galerie" onPress={() => pick(false)} variant="ghost" />

        <View style={{ flex: 1 }} />

        <PrimaryButton title="Analyser" onPress={submit} loading={loading} disabled={!uri} />
      </View>
    </Screen>
  );
}

const styles = {
  dropzone: {
    height: 260,
    marginBottom: 20,
    borderRadius: radii.md,
    borderWidth: 1.5,
    borderStyle: "dashed" as const,
    borderColor: colors.sage,
    backgroundColor: colors.sageLight,
    alignItems: "center" as const,
    justifyContent: "center" as const,
  },
  iconBadge: {
    width: 56,
    height: 56,
    borderRadius: 28,
    backgroundColor: colors.white,
    alignItems: "center" as const,
    justifyContent: "center" as const,
  },
};
