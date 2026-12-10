plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.jeevapulse.spamdetector"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.jeevapulse.spamdetector"
        minSdk = 24
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
    }
}
