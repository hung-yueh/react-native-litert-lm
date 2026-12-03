# Proguard rules for react-native-litert-lm

# Keep our Nitro JSI wrappers and HybridObjects
-keep class com.margelo.nitro.dev.litert.litertlm.** { *; }

# Keep Google's LiteRT-LM SDK classes and JNI hooks
-keep class com.google.ai.edge.litertlm.** { *; }
-keep class dev.litert.litertlm.** { *; }

# WorkManager, which LiteRT-LM 0.20.0 brings in through Play asset delivery,
# creates its Room database by reflection when the app starts. Room 2.5.0's
# rule keeps the generated class but not its constructor, so R8 removes the
# constructor and a minified release build crashes at launch. Room 2.7.0
# ships this rule.
-keep class * extends androidx.room.RoomDatabase { void <init>(); }
