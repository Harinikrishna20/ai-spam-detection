# SentinelAI Android app

This Android app wraps the existing Flask interface in a WebView. Predictions
still run on the Flask server; the app is not an offline model.

## Run with the Android emulator

1. Start the Flask server from the project root:

   ```powershell
   .venv\Scripts\Activate.ps1
   flask --app src.app run --host 127.0.0.1 --port 5000 --no-debugger --no-reload
   ```

2. Open the `android` folder in Android Studio and run the `app` configuration
   on an emulator. The app's default server URL is `http://10.0.2.2:5000`,
   which routes from the Android emulator to the computer running Flask.

## Run on a physical phone

1. Connect the phone and computer to the same trusted Wi-Fi network.
2. Find the computer's private IPv4 address with `ipconfig`.
3. Start Flask from the project root so it listens on the local network:

   ```powershell
   .venv\Scripts\Activate.ps1
   flask --app src.app run --host 0.0.0.0 --port 5000 --no-debugger --no-reload
   ```

4. In the app, tap **Server** and enter `http://<computer-ip>:5000`, replacing
   `<computer-ip>` with the computer's private IPv4 address.

Only expose this development server on a trusted private network. Do not use
the `0.0.0.0` command on public Wi-Fi or expose port 5000 to the internet.

## Build an APK

Use JDK 17 for Gradle. In Android Studio, set **Settings > Build, Execution,
Deployment > Build Tools > Gradle > Gradle JDK** to an installed JDK 17.

Open the `android` folder in Android Studio, allow Gradle sync to finish, then
select **Build > Build Bundle(s) / APK(s) > Build APK(s)**. Or, from this
folder, run:

```powershell
.\gradlew.bat assembleDebug
```

The generated APK is under `app/build/outputs/apk/debug/app-debug.apk`.
