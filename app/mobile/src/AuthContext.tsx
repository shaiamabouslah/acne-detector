import React, { createContext, useContext, useEffect, useState } from "react";
import * as api from "./api";

type AuthState = {
  loading: boolean;
  signedIn: boolean;
  displayName: string | null;
  signIn: (email: string, password: string) => Promise<void>;
  signUp: (email: string, password: string, displayName: string) => Promise<void>;
  signOut: () => Promise<void>;
};

const AuthContext = createContext<AuthState | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [loading, setLoading] = useState(true);
  const [signedIn, setSignedIn] = useState(false);
  const [displayName, setDisplayName] = useState<string | null>(null);

  useEffect(() => {
    (async () => {
      const token = await api.getToken();
      if (token) {
        try {
          const user = await api.me();
          setDisplayName(user.display_name);
          setSignedIn(true);
        } catch {
          await api.clearToken();
        }
      }
      setLoading(false);
    })();
  }, []);

  async function signIn(email: string, password: string) {
    const res = await api.login(email, password);
    await api.saveToken(res.access_token);
    setDisplayName(res.display_name);
    setSignedIn(true);
  }

  async function signUp(email: string, password: string, displayName: string) {
    const res = await api.register(email, password, displayName);
    await api.saveToken(res.access_token);
    setDisplayName(res.display_name);
    setSignedIn(true);
  }

  async function signOut() {
    await api.clearToken();
    setSignedIn(false);
    setDisplayName(null);
  }

  return (
    <AuthContext.Provider value={{ loading, signedIn, displayName, signIn, signUp, signOut }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used within AuthProvider");
  return ctx;
}
