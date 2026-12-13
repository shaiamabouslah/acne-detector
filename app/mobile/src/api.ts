import { Platform } from "react-native";
import * as SecureStore from "expo-secure-store";

// localhost works for the web preview; Expo Go on a phone needs the computer's LAN IP
// (same Wi-Fi network as the phone). Set EXPO_PUBLIC_API_HOST in app/mobile/.env to
// your current LAN IP if it changes - no code edit needed. See .env.example.
const LAN_HOST = process.env.EXPO_PUBLIC_API_HOST || "192.168.0.136";
const API_PORT = process.env.EXPO_PUBLIC_API_PORT || "8000";
export const API_BASE = Platform.OS === "web" ? `http://localhost:${API_PORT}` : `http://${LAN_HOST}:${API_PORT}`;

const TOKEN_KEY = "skinapp_token";

// expo-secure-store has no web implementation; fall back to localStorage there.
export async function saveToken(token: string) {
  if (Platform.OS === "web") {
    window.localStorage.setItem(TOKEN_KEY, token);
  } else {
    await SecureStore.setItemAsync(TOKEN_KEY, token);
  }
}
export async function getToken() {
  if (Platform.OS === "web") {
    return window.localStorage.getItem(TOKEN_KEY);
  }
  return SecureStore.getItemAsync(TOKEN_KEY);
}
export async function clearToken() {
  if (Platform.OS === "web") {
    window.localStorage.removeItem(TOKEN_KEY);
  } else {
    await SecureStore.deleteItemAsync(TOKEN_KEY);
  }
}

// Small local-only key/value store, for state that doesn't need the backend
// (e.g. today's routine checklist) — same web/native split as the token.
export async function getLocal(key: string) {
  if (Platform.OS === "web") return window.localStorage.getItem(key);
  return SecureStore.getItemAsync(key);
}
export async function setLocal(key: string, value: string) {
  if (Platform.OS === "web") {
    window.localStorage.setItem(key, value);
  } else {
    await SecureStore.setItemAsync(key, value);
  }
}

async function authHeaders(): Promise<Record<string, string>> {
  const token = await getToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function handle(res: Response) {
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(body.detail || "Une erreur est survenue.");
  }
  return res.json();
}

export async function register(email: string, password: string, display_name: string) {
  const res = await fetch(`${API_BASE}/auth/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password, display_name }),
  });
  return handle(res);
}

export async function login(email: string, password: string) {
  const res = await fetch(`${API_BASE}/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  return handle(res);
}

export type Profile = {
  email: string;
  display_name: string;
  age: number | null;
  weight_kg: number | null;
  skin_type: string | null;
};

export async function me(): Promise<Profile> {
  const res = await fetch(`${API_BASE}/me`, { headers: await authHeaders() });
  return handle(res);
}

export async function updateMe(fields: Partial<Pick<Profile, "display_name" | "age" | "weight_kg" | "skin_type">>): Promise<Profile> {
  const res = await fetch(`${API_BASE}/me`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json", ...(await authHeaders()) },
    body: JSON.stringify(fields),
  });
  return handle(res);
}

export type Concern = {
  id: string;
  detected: boolean;
  confidence: number;
  near_miss?: number;
  status: string;
  source: string;
  boxes: number[][];
};

export async function uploadScan(uri: string): Promise<{ scan_id: number; result: Concern[] }> {
  const form = new FormData();
  if (Platform.OS === "web") {
    // the RN {uri, name, type} shape below only works with RN's native fetch
    // polyfill - a real browser needs an actual Blob/File appended instead.
    const blob = await (await fetch(uri)).blob();
    form.append("file", blob, "photo.jpg");
  } else {
    // @ts-ignore - React Native's fetch accepts this file-like shape
    form.append("file", { uri, name: "photo.jpg", type: "image/jpeg" });
  }
  const res = await fetch(`${API_BASE}/scan`, {
    method: "POST",
    headers: await authHeaders(),
    body: form,
  });
  return handle(res);
}

export async function openChatForScan(scanId: number): Promise<{ conversation_id: number; reply: string; assistant_name: string }> {
  const res = await fetch(`${API_BASE}/scan/${scanId}/open-chat`, { method: "POST", headers: await authHeaders() });
  return handle(res);
}

export async function listScans() {
  const res = await fetch(`${API_BASE}/scans`, { headers: await authHeaders() });
  return handle(res);
}

export type Conversation = { id: number; title: string; created_at: string };

export async function listConversations(): Promise<Conversation[]> {
  const res = await fetch(`${API_BASE}/conversations`, { headers: await authHeaders() });
  return handle(res);
}

export async function createConversation(): Promise<Conversation> {
  const res = await fetch(`${API_BASE}/conversations`, { method: "POST", headers: await authHeaders() });
  return handle(res);
}

export async function deleteConversation(id: number) {
  const res = await fetch(`${API_BASE}/conversations/${id}`, { method: "DELETE", headers: await authHeaders() });
  return handle(res);
}

export async function assistantInfo(): Promise<{ name: string }> {
  const res = await fetch(`${API_BASE}/assistant-info`);
  return handle(res);
}

export async function sendChat(message: string, conversationId?: number, scan_id?: number) {
  const res = await fetch(`${API_BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...(await authHeaders()) },
    body: JSON.stringify({ message, scan_id, conversation_id: conversationId }),
  });
  return handle(res);
}

export async function chatHistory(conversationId: number) {
  const res = await fetch(`${API_BASE}/chat/history?conversation_id=${conversationId}`, { headers: await authHeaders() });
  return handle(res);
}

export async function concernsScope(): Promise<Record<string, { label_fr: string; status: string }>> {
  const res = await fetch(`${API_BASE}/concerns-scope`);
  return handle(res);
}

export type RoutineProduct = { id: string; label: string; price_tnd: number; tier: string; kind: string; reason: string };
export type RoutineSkipped = { id: string; label: string; skip_cause: string };
export type Routine = {
  products: RoutineProduct[];
  skipped: RoutineSkipped[];
  total_tnd: number;
  budget_tnd: number | null;
  max_products: number | null;
};

export type ConcernScore = { id: string; label: string; severity: number; detected: boolean };
export type RadarPoint = { id: string; label: string; clarity: number };
export type ConcernAnalysis = { id: string; label: string; severity: number; symptoms: string; causes: string; care_general: string };

export type Dashboard =
  | { has_scan: false }
  | {
      has_scan: true;
      last_scan_at: string;
      health_score: number;
      concern_scores: ConcernScore[];
      radar: RadarPoint[];
      history: { created_at: string; health_score: number }[];
      analysis: ConcernAnalysis[];
      routine: Routine;
    };

export async function getDashboard(): Promise<Dashboard> {
  const res = await fetch(`${API_BASE}/dashboard`, { headers: await authHeaders() });
  return handle(res);
}

export async function recomputeRoutine(opts: { scan_id?: number; budget_tnd?: number | null; max_products?: number | null }): Promise<Routine> {
  const res = await fetch(`${API_BASE}/routine`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...(await authHeaders()) },
    body: JSON.stringify(opts),
  });
  return handle(res);
}

export type Notification = {
  id: number; scan_id: number | null; concern_id: string; severity: number;
  message: string; created_at: string; read: boolean;
};

export async function listNotifications(): Promise<{ unread_count: number; notifications: Notification[] }> {
  const res = await fetch(`${API_BASE}/notifications`, { headers: await authHeaders() });
  return handle(res);
}

export async function markNotificationRead(id: number) {
  const res = await fetch(`${API_BASE}/notifications/${id}/read`, { method: "POST", headers: await authHeaders() });
  return handle(res);
}
