import React, { useEffect, useRef } from "react";
import { View, Text, ImageBackground, KeyboardAvoidingView, Platform, ScrollView, StyleSheet, Animated, Easing } from "react-native";
import { LinearGradient } from "expo-linear-gradient";
import { Heading, Body } from "../components";
import { colors, fonts } from "../theme";

const HERO_IMAGE =
  "https://images.unsplash.com/photo-1730288951113-9cc087c14b83?auto=format&fit=crop&w=900&q=80";

const FEATURES = [
  "Scannez votre visage et identifiez vos problèmes de peau",
  "Posez vos questions à l'assistant IA, en toute confidentialité",
  "Recevez une routine de soin adaptée, jour après jour",
];
const TICKER_ITEM_HEIGHT = 46;

function FeatureTicker() {
  const translateY = useRef(new Animated.Value(-FEATURES.length * TICKER_ITEM_HEIGHT)).current;

  useEffect(() => {
    const loop = Animated.loop(
      Animated.timing(translateY, {
        toValue: 0,
        duration: FEATURES.length * 2800,
        easing: Easing.linear,
        useNativeDriver: true,
      })
    );
    loop.start();
    return () => loop.stop();
  }, [translateY]);

  const items = [...FEATURES, ...FEATURES];

  return (
    <View style={styles.ticker}>
      <Animated.View style={{ transform: [{ translateY }] }}>
        {items.map((text, i) => (
          <View key={i} style={styles.tickerRow}>
            <Text style={styles.tickerText}>{text}</Text>
          </View>
        ))}
      </Animated.View>
    </View>
  );
}

export default function AuthLayout({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle: string;
  children: React.ReactNode;
}) {
  return (
    <View style={{ flex: 1, backgroundColor: colors.clayDark }}>
      <KeyboardAvoidingView behavior={Platform.OS === "ios" ? "padding" : undefined} style={{ flex: 1 }}>
        <ScrollView contentContainerStyle={{ flexGrow: 1 }} bounces={false} keyboardShouldPersistTaps="handled">
          <ImageBackground source={{ uri: HERO_IMAGE }} style={styles.hero} imageStyle={{ resizeMode: "cover" }}>
            <LinearGradient
              colors={["rgba(43,36,32,0.55)", "rgba(43,36,32,0.08)", "rgba(250,246,240,0.98)"]}
              locations={[0, 0.45, 1]}
              style={StyleSheet.absoluteFill}
            />
            <View style={styles.brandRow}>
              <View style={styles.brandDot} />
              <Text style={styles.brandText}>SKIN SCAN</Text>
            </View>
          </ImageBackground>

          <View style={styles.card}>
            <Heading size={28}>{title}</Heading>
            <Body style={{ marginTop: 6, marginBottom: 28 }}>{subtitle}</Body>
            {children}

            <View style={styles.footer}>
              <View style={styles.footerDivider} />
              <Text style={styles.footerLabel}>Avec Skin Scan</Text>
              <FeatureTicker />
            </View>
          </View>
        </ScrollView>
      </KeyboardAvoidingView>
    </View>
  );
}

const styles = StyleSheet.create({
  hero: {
    height: 360,
    paddingTop: 54,
    paddingHorizontal: 28,
  },
  brandRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
    alignSelf: "flex-start",
  },
  brandDot: {
    width: 7,
    height: 7,
    borderRadius: 4,
    backgroundColor: colors.white,
  },
  brandText: {
    fontFamily: fonts.bodyBold,
    letterSpacing: 2,
    fontSize: 12,
    color: colors.white,
    opacity: 0.92,
  },
  card: {
    flex: 1,
    backgroundColor: colors.white,
    borderTopLeftRadius: 32,
    borderTopRightRadius: 32,
    marginTop: -26,
    paddingHorizontal: 28,
    paddingTop: 32,
    paddingBottom: 28,
  },
  footer: {
    marginTop: 32,
    alignItems: "center",
  },
  footerDivider: {
    width: 36,
    height: 2,
    borderRadius: 1,
    backgroundColor: colors.creamDark,
    marginBottom: 14,
  },
  footerLabel: {
    fontFamily: fonts.bodyBold,
    fontSize: 11,
    letterSpacing: 1.5,
    textTransform: "uppercase",
    color: colors.inkSoft,
    marginBottom: 10,
  },
  ticker: {
    height: TICKER_ITEM_HEIGHT,
    width: "100%",
    overflow: "hidden",
  },
  tickerRow: {
    height: TICKER_ITEM_HEIGHT,
    alignItems: "center",
    justifyContent: "center",
    paddingHorizontal: 12,
  },
  tickerText: {
    fontFamily: fonts.body,
    fontSize: 13,
    color: colors.ink,
    textAlign: "center",
    lineHeight: 18,
  },
});
