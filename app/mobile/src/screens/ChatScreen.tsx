import React, { useRef, useState, useCallback } from "react";
import { View, Text, FlatList, KeyboardAvoidingView, Platform, ActivityIndicator, Pressable, StyleSheet } from "react-native";
import { useFocusEffect } from "@react-navigation/native";
import Svg, { Path, Circle, Line } from "react-native-svg";
import { Screen, Heading, Body, Input, PrimaryButton } from "../components";
import * as api from "../api";
import { colors, fonts, radii } from "../theme";

type Msg = { role: "user" | "assistant"; content: string };

function MenuIcon() {
  return (
    <Svg width={22} height={22} viewBox="0 0 24 24" fill="none">
      <Line x1={4} y1={7} x2={20} y2={7} stroke={colors.ink} strokeWidth={1.8} strokeLinecap="round" />
      <Line x1={4} y1={12} x2={20} y2={12} stroke={colors.ink} strokeWidth={1.8} strokeLinecap="round" />
      <Line x1={4} y1={17} x2={14} y2={17} stroke={colors.ink} strokeWidth={1.8} strokeLinecap="round" />
    </Svg>
  );
}

function PlusIcon() {
  return (
    <Svg width={22} height={22} viewBox="0 0 24 24" fill="none">
      <Circle cx={12} cy={12} r={9} stroke={colors.clay} strokeWidth={1.8} />
      <Line x1={12} y1={8} x2={12} y2={16} stroke={colors.clay} strokeWidth={1.8} strokeLinecap="round" />
      <Line x1={8} y1={12} x2={16} y2={12} stroke={colors.clay} strokeWidth={1.8} strokeLinecap="round" />
    </Svg>
  );
}

function TrashIcon() {
  return (
    <Svg width={17} height={17} viewBox="0 0 24 24" fill="none">
      <Path d="M5 7H19" stroke={colors.inkSoft} strokeWidth={1.7} strokeLinecap="round" />
      <Path d="M9 7V5A1 1 0 0 1 10 4H14A1 1 0 0 1 15 5V7" stroke={colors.inkSoft} strokeWidth={1.7} strokeLinecap="round" />
      <Path d="M7 7L7.6 19A1 1 0 0 0 8.6 20H15.4A1 1 0 0 0 16.4 19L17 7" stroke={colors.inkSoft} strokeWidth={1.7} strokeLinecap="round" />
    </Svg>
  );
}

export default function ChatScreen({ route }: any) {
  const [assistantName, setAssistantName] = useState("Sasha");
  const [conversations, setConversations] = useState<api.Conversation[]>([]);
  const [conversationId, setConversationId] = useState<number | null>(null);
  const [messages, setMessages] = useState<Msg[]>([]);
  const [text, setText] = useState("");
  const [sending, setSending] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const scanId = route?.params?.scanId;
  const listRef = useRef<FlatList>(null);

  async function refreshConversations() {
    try {
      const rows = await api.listConversations();
      setConversations(rows);
      return rows;
    } catch {
      return [];
    }
  }

  async function openConversation(id: number) {
    setConversationId(id);
    setSidebarOpen(false);
    try {
      setMessages(await api.chatHistory(id));
    } catch {
      setMessages([]);
    }
  }

  function startNewChat(prefill?: string) {
    setConversationId(null);
    setMessages([]);
    setSidebarOpen(false);
    setText(prefill || "");
  }

  useFocusEffect(
    useCallback(() => {
      api.assistantInfo().then((r) => setAssistantName(r.name)).catch(() => {});
      (async () => {
        const rows = await refreshConversations();
        if (route?.params?.prefill) {
          startNewChat(route.params.prefill);
        } else if (route?.params?.conversationId) {
          openConversation(route.params.conversationId);
        } else if (conversationId == null && rows.length) {
          openConversation(rows[0].id);
        }
      })();
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [route?.params?.prefill, route?.params?.conversationId])
  );

  async function send(message?: string) {
    const content = message ?? text;
    if (!content.trim()) return;
    setText("");
    setMessages((m) => [...m, { role: "user", content }]);
    setSending(true);
    try {
      const res = await api.sendChat(content, conversationId ?? undefined, scanId);
      setMessages((m) => [...m, { role: "assistant", content: res.reply }]);
      if (res.conversation_id !== conversationId) setConversationId(res.conversation_id);
      refreshConversations();
    } catch (e: any) {
      setMessages((m) => [...m, { role: "assistant", content: "Désolé, une erreur est survenue. Réessayez." }]);
    } finally {
      setSending(false);
      setTimeout(() => listRef.current?.scrollToEnd({ animated: true }), 100);
    }
  }

  async function removeConversation(id: number) {
    await api.deleteConversation(id).catch(() => {});
    const rows = await refreshConversations();
    if (id === conversationId) {
      if (rows.length) openConversation(rows[0].id);
      else startNewChat();
    }
  }

  return (
    <Screen>
      <KeyboardAvoidingView behavior={Platform.OS === "ios" ? "padding" : undefined} style={{ flex: 1 }} keyboardVerticalOffset={90}>
        <View style={styles.header}>
          <Pressable onPress={() => setSidebarOpen(true)} hitSlop={10}>
            <MenuIcon />
          </Pressable>
          <View style={{ alignItems: "center" }}>
            <Heading size={20}>{assistantName}</Heading>
            <Body style={{ fontSize: 12, marginTop: 0 }}>Votre assistante peau</Body>
          </View>
          <Pressable onPress={() => startNewChat()} hitSlop={10}>
            <PlusIcon />
          </Pressable>
        </View>

        {messages.length === 0 && (
          <View style={{ paddingHorizontal: 24 }}>
            <Body style={{ fontSize: 13 }}>
              Décrivez ce que vous observez, {assistantName} vous explique les causes possibles.
            </Body>
          </View>
        )}

        <FlatList
          ref={listRef}
          data={messages}
          keyExtractor={(_, i) => String(i)}
          contentContainerStyle={{ padding: 24, paddingTop: 12, gap: 10 }}
          onContentSizeChange={() => listRef.current?.scrollToEnd({ animated: false })}
          renderItem={({ item }) => (
            <View
              style={{
                alignSelf: item.role === "user" ? "flex-end" : "flex-start",
                backgroundColor: item.role === "user" ? colors.clay : colors.white,
                borderRadius: radii.md,
                borderBottomRightRadius: item.role === "user" ? 4 : radii.md,
                borderBottomLeftRadius: item.role === "assistant" ? 4 : radii.md,
                padding: 12,
                maxWidth: "85%",
              }}
            >
              <Body color={item.role === "user" ? colors.white : colors.ink} style={{ fontSize: 14, lineHeight: 20 }}>
                {item.content}
              </Body>
            </View>
          )}
        />

        {sending && (
          <View style={{ paddingHorizontal: 24, paddingBottom: 8 }}>
            <ActivityIndicator color={colors.clay} />
          </View>
        )}

        <View style={{ flexDirection: "row", padding: 16, gap: 10, alignItems: "center" }}>
          <Input
            placeholder="Décrivez votre problème de peau..."
            value={text}
            onChangeText={setText}
            style={{ flex: 1 }}
            onSubmitEditing={() => send()}
          />
          <PrimaryButton title="Envoyer" onPress={() => send()} loading={sending} disabled={!text.trim()} style={{ paddingHorizontal: 20 }} />
        </View>
      </KeyboardAvoidingView>

      {sidebarOpen && (
        <>
          <Pressable style={StyleSheet.absoluteFill} onPress={() => setSidebarOpen(false)}>
            <View style={styles.backdrop} />
          </Pressable>
          <View style={styles.sidebar}>
            <Body style={{ fontSize: 11, fontFamily: fonts.bodyBold, letterSpacing: 1, textTransform: "uppercase", marginBottom: 14 }}>
              Historique
            </Body>
            <Pressable style={styles.newChatRow} onPress={() => startNewChat()}>
              <PlusIcon />
              <Text style={{ fontFamily: fonts.bodyMedium, fontSize: 14, color: colors.clay }}>Nouvelle discussion</Text>
            </Pressable>

            <FlatList
              data={conversations}
              keyExtractor={(c) => String(c.id)}
              style={{ marginTop: 10 }}
              ItemSeparatorComponent={() => <View style={{ height: 4 }} />}
              renderItem={({ item }) => (
                <Pressable
                  onPress={() => openConversation(item.id)}
                  style={[styles.convRow, item.id === conversationId && styles.convRowActive]}
                >
                  <Text numberOfLines={1} style={{ flex: 1, fontFamily: fonts.body, fontSize: 13.5, color: colors.ink }}>
                    {item.title}
                  </Text>
                  <Pressable onPress={() => removeConversation(item.id)} hitSlop={8}>
                    <TrashIcon />
                  </Pressable>
                </Pressable>
              )}
              ListEmptyComponent={<Body style={{ fontSize: 12, marginTop: 8 }}>Aucune discussion pour l'instant.</Body>}
            />
          </View>
        </>
      )}
    </Screen>
  );
}

const styles = StyleSheet.create({
  header: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingHorizontal: 24,
    paddingTop: 20,
    paddingBottom: 10,
  },
  backdrop: {
    flex: 1,
    backgroundColor: "rgba(43,36,32,0.35)",
  },
  sidebar: {
    position: "absolute",
    top: 0,
    bottom: 0,
    left: 0,
    width: 270,
    backgroundColor: colors.white,
    paddingTop: 54,
    paddingHorizontal: 18,
    shadowColor: "#2B2420",
    shadowOpacity: 0.12,
    shadowRadius: 16,
    shadowOffset: { width: 4, height: 0 },
    elevation: 6,
  },
  newChatRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 10,
    paddingVertical: 10,
    paddingHorizontal: 10,
    borderRadius: radii.sm,
    backgroundColor: colors.goldLight,
  },
  convRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
    paddingVertical: 11,
    paddingHorizontal: 10,
    borderRadius: radii.sm,
  },
  convRowActive: {
    backgroundColor: colors.sageLight,
  },
});
