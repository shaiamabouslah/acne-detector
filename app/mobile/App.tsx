import React from "react";
import { View, ActivityIndicator } from "react-native";
import { NavigationContainer } from "@react-navigation/native";
import { createNativeStackNavigator } from "@react-navigation/native-stack";
import { createBottomTabNavigator } from "@react-navigation/bottom-tabs";
import { useFonts, Fraunces_500Medium, Fraunces_600SemiBold } from "@expo-google-fonts/fraunces";
import { Manrope_400Regular, Manrope_500Medium, Manrope_700Bold } from "@expo-google-fonts/manrope";

import { AuthProvider, useAuth } from "./src/AuthContext";
import { colors, fonts } from "./src/theme";
import LoginScreen from "./src/screens/LoginScreen";
import RegisterScreen from "./src/screens/RegisterScreen";
import HomeScreen from "./src/screens/HomeScreen";
import ScanScreen from "./src/screens/ScanScreen";
import ResultsScreen from "./src/screens/ResultsScreen";
import ChatScreen from "./src/screens/ChatScreen";
import ProfileScreen from "./src/screens/ProfileScreen";
import DashboardScreen from "./src/screens/DashboardScreen";
import NotificationsScreen from "./src/screens/NotificationsScreen";
import TabIcon from "./src/TabIcons";

const AuthStack = createNativeStackNavigator();
const RootStack = createNativeStackNavigator();
const Tab = createBottomTabNavigator();

function AuthNavigator() {
  return (
    <AuthStack.Navigator screenOptions={{ headerShown: false }}>
      <AuthStack.Screen name="Login" component={LoginScreen} />
      <AuthStack.Screen name="Register" component={RegisterScreen} />
    </AuthStack.Navigator>
  );
}

function MainTabs() {
  return (
    <Tab.Navigator screenOptions={{ headerShown: false, tabBarShowLabel: false, tabBarStyle: { backgroundColor: colors.white, borderTopColor: colors.creamDark, height: 80, paddingTop: 10 } }}>
      <Tab.Screen name="Accueil" component={HomeScreen} options={{ tabBarIcon: ({ focused }) => <TabIcon name="home" label="Accueil" focused={focused} /> }} />
      <Tab.Screen name="Scanner" component={ScanScreen} options={{ tabBarIcon: ({ focused }) => <TabIcon name="scan" label="Scanner" focused={focused} /> }} />
      <Tab.Screen name="Bilan" component={DashboardScreen} options={{ tabBarIcon: ({ focused }) => <TabIcon name="dashboard" label="Bilan" focused={focused} /> }} />
      <Tab.Screen name="Assistant" component={ChatScreen} options={{ tabBarIcon: ({ focused }) => <TabIcon name="chat" label="Assistant" focused={focused} /> }} />
      <Tab.Screen name="Profil" component={ProfileScreen} options={{ tabBarIcon: ({ focused }) => <TabIcon name="profile" label="Profil" focused={focused} /> }} />
    </Tab.Navigator>
  );
}

function AppNavigator() {
  return (
    <RootStack.Navigator screenOptions={{ headerShown: false }}>
      <RootStack.Screen name="Main" component={MainTabs} />
      <RootStack.Screen
        name="Results"
        component={ResultsScreen}
        options={{ headerShown: true, title: "Résultats", headerStyle: { backgroundColor: colors.cream }, headerTitleStyle: { fontFamily: fonts.heading } }}
      />
      <RootStack.Screen
        name="Notifications"
        component={NotificationsScreen}
        options={{ headerShown: true, title: "Notifications", headerStyle: { backgroundColor: colors.cream }, headerTitleStyle: { fontFamily: fonts.heading } }}
      />
    </RootStack.Navigator>
  );
}

function Root() {
  const { loading, signedIn } = useAuth();
  if (loading) {
    return (
      <View style={{ flex: 1, alignItems: "center", justifyContent: "center", backgroundColor: colors.cream }}>
        <ActivityIndicator color={colors.clay} size="large" />
      </View>
    );
  }
  return <NavigationContainer>{signedIn ? <AppNavigator /> : <AuthNavigator />}</NavigationContainer>;
}

export default function App() {
  const [fontsLoaded] = useFonts({ Fraunces_500Medium, Fraunces_600SemiBold, Manrope_400Regular, Manrope_500Medium, Manrope_700Bold });
  if (!fontsLoaded) {
    return (
      <View style={{ flex: 1, alignItems: "center", justifyContent: "center", backgroundColor: colors.cream }}>
        <ActivityIndicator color={colors.clay} size="large" />
      </View>
    );
  }
  return (
    <AuthProvider>
      <Root />
    </AuthProvider>
  );
}
