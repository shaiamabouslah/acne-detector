import React, { useCallback, useState } from "react";
import { FlatList, Pressable, View } from "react-native";
import { useFocusEffect } from "@react-navigation/native";
import { Screen, Body, Card } from "../components";
import * as api from "../api";
import { colors, fonts } from "../theme";

export default function NotificationsScreen() {
  const [notifications, setNotifications] = useState<api.Notification[]>([]);

  const load = useCallback(async () => {
    try {
      const data = await api.listNotifications();
      setNotifications(data.notifications);
    } catch {}
  }, []);

  useFocusEffect(useCallback(() => { load(); }, [load]));

  async function onOpen(n: api.Notification) {
    if (!n.read) {
      await api.markNotificationRead(n.id).catch(() => {});
      setNotifications((prev) => prev.map((x) => (x.id === n.id ? { ...x, read: true } : x)));
    }
  }

  return (
    <Screen style={{ padding: 24 }}>
      <FlatList
        data={notifications}
        keyExtractor={(n) => String(n.id)}
        ItemSeparatorComponent={() => <View style={{ height: 10 }} />}
        ListEmptyComponent={
          <Card>
            <Body color={colors.ink} style={{ fontFamily: fonts.bodyMedium, fontSize: 15 }}>Rien pour l'instant</Body>
            <Body style={{ marginTop: 4 }}>Vous serez prévenu ici dès qu'un nouveau signe est détecté lors d'un scan.</Body>
          </Card>
        }
        renderItem={({ item }) => (
          <Pressable onPress={() => onOpen(item)}>
            <Card style={!item.read ? { borderWidth: 1.5, borderColor: colors.clay } : undefined}>
              <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                <Body style={{ fontSize: 11 }}>{new Date(item.created_at).toLocaleDateString("fr-FR", { day: "numeric", month: "long" })}</Body>
                {!item.read && <View style={{ width: 8, height: 8, borderRadius: 4, backgroundColor: colors.clay }} />}
              </View>
              <Body color={colors.ink} style={{ fontFamily: fonts.bodyMedium, fontSize: 14, marginTop: 6 }}>{item.message}</Body>
            </Card>
          </Pressable>
        )}
      />
    </Screen>
  );
}
