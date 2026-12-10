package com.jeevapulse.spamdetector

import android.app.Activity
import android.content.res.ColorStateList
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.text.InputType
import android.view.Gravity
import android.view.ViewGroup
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast

class MainActivity : Activity() {
    private val preferences by lazy {
        getSharedPreferences("sentinel_android", MODE_PRIVATE)
    }
    private var webView: WebView? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val savedUrl = preferences.getString(KEY_SERVER_URL, null)
        if (savedUrl.isNullOrBlank()) {
            showServerSettings()
        } else {
            showWebApp(savedUrl)
        }
    }

    private fun showServerSettings() {
        destroyWebView()

        val savedUrl = preferences.getString(KEY_SERVER_URL, DEFAULT_SERVER_URL)
            ?: DEFAULT_SERVER_URL
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(24), dp(28), dp(24), dp(28))
            setBackgroundColor(BACKGROUND)
            fitsSystemWindows = true
        }

        root.addView(
            TextView(this).apply {
                text = "SentinelAI"
                textSize = 30f
                setTextColor(ACCENT)
            },
            matchWidth()
        )
        root.addView(
            TextView(this).apply {
                text = "Connect to the computer running the spam detector."
                textSize = 16f
                setTextColor(Color.WHITE)
                setPadding(0, dp(12), 0, dp(20))
            },
            matchWidth()
        )

        val serverInput = EditText(this).apply {
            hint = "http://10.0.2.2:5000"
            setSingleLine(true)
            setText(savedUrl)
            setTextColor(Color.WHITE)
            setHintTextColor(Color.LTGRAY)
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI
        }
        root.addView(serverInput, matchWidth())

        root.addView(
            Button(this).apply {
                text = "Connect"
                setTextColor(Color.WHITE)
                backgroundTintList = ColorStateList.valueOf(ACCENT_DARK)
                setOnClickListener {
                    val serverUrl = normalizeServerUrl(serverInput.text.toString())
                    if (serverUrl == null) {
                        Toast.makeText(
                            this@MainActivity,
                            "Enter a valid server URL, such as http://10.0.2.2:5000",
                            Toast.LENGTH_LONG
                        ).show()
                    } else {
                        preferences.edit().putString(KEY_SERVER_URL, serverUrl).apply()
                        showWebApp(serverUrl)
                    }
                }
            },
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                topMargin = dp(16)
            }
        )

        root.addView(
            TextView(this).apply {
                text = "Android emulator: http://10.0.2.2:5000\n" +
                    "Physical phone: use your computer's Wi-Fi IP and keep both devices " +
                    "on the same trusted network."
                textSize = 14f
                setTextColor(Color.LTGRAY)
                setPadding(0, dp(20), 0, 0)
            },
            matchWidth()
        )

        setContentView(root)
    }

    private fun showWebApp(serverUrl: String) {
        destroyWebView()

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(BACKGROUND)
            fitsSystemWindows = true
        }
        val toolbar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), dp(4), dp(8), dp(4))
        }
        toolbar.addView(
            TextView(this).apply {
                text = "SentinelAI"
                textSize = 20f
                setTextColor(ACCENT)
            },
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        )
        toolbar.addView(
            Button(this).apply {
                text = "Server"
                setOnClickListener { showServerSettings() }
            }
        )
        root.addView(
            toolbar,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            )
        )

        val configuredUri = Uri.parse(serverUrl)
        val browser = WebView(this).apply {
            settings.javaScriptEnabled = true
            settings.domStorageEnabled = true
            settings.allowFileAccess = false
            settings.allowContentAccess = false
            settings.cacheMode = WebSettings.LOAD_DEFAULT
            webViewClient = object : WebViewClient() {
                override fun shouldOverrideUrlLoading(
                    view: WebView?,
                    request: WebResourceRequest?
                ): Boolean {
                    val destination = request?.url ?: return true
                    return destination.scheme != configuredUri.scheme ||
                        destination.host != configuredUri.host ||
                        destination.port != configuredUri.port
                }

                override fun onReceivedError(
                    view: WebView?,
                    request: WebResourceRequest?,
                    error: WebResourceError?
                ) {
                    if (request?.isForMainFrame == true) {
                        Toast.makeText(
                            this@MainActivity,
                            "Can't reach the server. Check the URL and Wi-Fi connection.",
                            Toast.LENGTH_LONG
                        ).show()
                    }
                }
            }
        }
        webView = browser
        root.addView(
            browser,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                0,
                1f
            )
        )
        setContentView(root)
        browser.loadUrl("$serverUrl/")
    }

    private fun normalizeServerUrl(value: String): String? {
        val candidate = value.trim().trimEnd('/')
        val uri = Uri.parse(candidate)
        if (uri.scheme !in setOf("http", "https") ||
            uri.host.isNullOrBlank() ||
            uri.userInfo != null ||
            uri.encodedPath !in setOf(null, "", "/") ||
            uri.query != null ||
            uri.fragment != null
        ) {
            return null
        }
        return candidate
    }

    @Suppress("DEPRECATION")
    override fun onBackPressed() {
        val browser = webView
        if (browser?.canGoBack() == true) {
            browser.goBack()
        } else {
            super.onBackPressed()
        }
    }

    override fun onDestroy() {
        destroyWebView()
        super.onDestroy()
    }

    private fun destroyWebView() {
        webView?.apply {
            stopLoading()
            loadUrl("about:blank")
            clearHistory()
            destroy()
        }
        webView = null
    }

    private fun matchWidth() = LinearLayout.LayoutParams(
        ViewGroup.LayoutParams.MATCH_PARENT,
        ViewGroup.LayoutParams.WRAP_CONTENT
    )

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    companion object {
        private const val KEY_SERVER_URL = "server_url"
        private const val DEFAULT_SERVER_URL = "http://10.0.2.2:5000"
        private const val BACKGROUND = 0xFF111613.toInt()
        private const val ACCENT = 0xFF4FE0A0.toInt()
        private const val ACCENT_DARK = 0xFF147A56.toInt()
    }
}
