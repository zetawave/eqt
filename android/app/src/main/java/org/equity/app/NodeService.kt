package org.equity.app

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors

/** This phone serving part of a model to another of the owner's devices, as the Devices screen shows it. */
data class NodeState(
    val running: Boolean = false,
    val starting: Boolean = false,
    /** The pairing code's content; a successful pairing replaces it. */
    val offer: String? = null,
    val name: String = "",
    /** (kind, address) pairs the offer lists. */
    val endpoints: List<Pair<String, String>> = emptyList(),
    val coordinator: String? = null,
    val loading: Boolean = false,
    val loadPercent: Int? = null,
    val window: Pair<Int, Int>? = null,
    val cacheMiB: Int? = null,
    val paired: List<Pair<String, String>> = emptyList(),
    val error: String? = null,
)

/**
 * Starts and stops this phone's node (native NodeServer) from the foreground service that keeps it alive with the
 * screen off: a coordinator can connect only to devices that are serving, and Android stops the network of an app
 * without a foreground service in the background.
 */
object NodeMode {
    private val flow = MutableStateFlow(NodeState())
    val state: StateFlow<NodeState> = flow.asStateFlow()
    // Native lifetime calls are serialized; the service's thread and the UI's stop never overlap them.
    private val worker = Executors.newSingleThreadExecutor()
    const val PORT = 47823

    fun start(context: Context) {
        flow.update { it.copy(starting = true, error = null) }
        ContextCompat.startForegroundService(context, Intent(context, NodeService::class.java))
    }

    fun stop(context: Context) {
        context.stopService(Intent(context, NodeService::class.java))
    }

    fun forget(id: String) = worker.execute {
        NativeBridge.nodeForget(id.toByteArray())
        refresh()
    }

    internal fun startNative(context: Context, onChange: () -> Unit) = worker.execute {
        try {
            val app = context.applicationContext
            val models = JSONArray()
            for (model in Catalog.models.filter { it.streamed && ModelFiles.installed(app, it.artifact) }) {
                val path = ModelFiles.final(app, model.artifact)
                val pack = File(path.path.removeSuffix(".gguf") + ".eqtpack")
                models.put(JSONObject().put("sha256", model.sha256).put("path", path.path).put("bytes", path.length())
                    .apply { if (pack.isFile) put("expert_pack", pack.path) })
            }
            val threads = performanceCores().takeIf { it > 0 } ?: SettingsStore.state.value.threads
            val config = JSONObject()
                .put("state", File(app.filesDir, "cluster-node").path)
                .put("name", Cluster.deviceName(app))
                .put("port", PORT)
                .put("threads", threads)
                .put("models", models)
                .put("endpoints", localEndpoints(PORT))
                .put("device", JSONObject().put("platform", "android").put("kind", "phone").put("model", Build.MODEL)
                    .put("manufacturer", Build.MANUFACTURER).put("android", Build.VERSION.RELEASE)
                    .apply { if (Build.VERSION.SDK_INT >= 31) put("soc", Build.SOC_MODEL) })
            NativeBridge.nodeStart(config.toString().toByteArray(), ByteSink { bytes ->
                event(JSONObject(bytes.decodeToString()))
                onChange()
            })
            flow.update { it.copy(running = true, starting = false, name = Cluster.deviceName(app)) }
            refresh()
        } catch (error: Exception) {
            flow.update { NodeState(error = error.message ?: error.javaClass.simpleName) }
        }
        onChange()
    }

    internal fun stopNative() = worker.execute {
        NativeBridge.nodeStop()
        flow.update { NodeState(error = it.error) }
    }

    private fun refresh() {
        val offer = NativeBridge.nodeOffer()?.decodeToString()
        val status = runCatching { JSONObject(NativeBridge.nodeStatus().decodeToString()) }.getOrNull()
        val coordinators = status?.optJSONArray("coordinators") ?: JSONArray()
        val endpoints = offer?.let { uri ->
            Regex("[?&]e=([^&]*)").find(uri)?.groupValues?.get(1)?.let { java.net.URLDecoder.decode(it, "UTF-8") }
                ?.split(',')?.mapNotNull { item ->
                    val parts = item.split(':')
                    if (parts.size == 3) parts[2] to parts[0] else null
                }
        } ?: emptyList()
        flow.update {
            it.copy(offer = offer, endpoints = endpoints,
                paired = List(coordinators.length()) { i -> coordinators.getJSONObject(i).let { c -> c.getString("id") to c.optString("name") } })
        }
    }

    private fun event(event: JSONObject) {
        when (event.optString("event")) {
            "connected" -> flow.update { it.copy(coordinator = event.optString("coordinator").ifEmpty { null }) }
            "loading" -> flow.update { it.copy(loading = true, loadPercent = null, window = event.optInt("begin") to event.optInt("end")) }
            "loaded" -> flow.update {
                it.copy(loading = false, loadPercent = null, window = event.optInt("begin") to event.optInt("end"),
                    cacheMiB = if (event.has("expert_cache_mib")) event.optInt("expert_cache_mib") else it.cacheMiB)
            }
            "disconnected" -> flow.update { it.copy(coordinator = null, loading = false) }
            "released" -> flow.update { it.copy(window = null, cacheMiB = null) }
            "error" -> flow.update { it.copy(error = event.optString("message"), loading = false) }
        }
        // A pairing spends the shown code; the next one needs the new code.
        worker.execute { refresh() }
    }
}

/**
 * Keeps this phone serving while the Devices screen is closed or the screen is off: a foreground service with a
 * partial wake lock and a Wi-Fi lock, so links stay responsive. Stopping it releases the window and its memory.
 */
class NodeService : Service() {
    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(NotificationChannel(CHANNEL, getString(R.string.sharing_this_phone),
            NotificationManager.IMPORTANCE_LOW).apply { description = getString(R.string.shown_while_this_phone_serves_another_device) })
        wakeLock = getSystemService(PowerManager::class.java).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "Equity:node").apply {
            setReferenceCounted(false)
            acquire(LOCK_LIMIT_MS)
        }
        val wifi = applicationContext.getSystemService(WifiManager::class.java)
        @Suppress("DEPRECATION")
        val mode = if (Build.VERSION.SDK_INT >= 29) WifiManager.WIFI_MODE_FULL_LOW_LATENCY else WifiManager.WIFI_MODE_FULL_HIGH_PERF
        wifiLock = wifi?.createWifiLock(mode, "Equity:node")?.apply {
            setReferenceCounted(false)
            acquire()
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }
        val type = if (Build.VERSION.SDK_INT >= 29) ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE else 0
        ServiceCompat.startForeground(this, NOTIFICATION_ID, notification(NodeMode.state.value), type)
        if (!NodeMode.state.value.running) {
            NodeMode.startNative(this) { update() }
        }
        return START_NOT_STICKY
    }

    private fun update() {
        val state = NodeMode.state.value
        if (state.error != null && !state.running) {
            stopSelf()
            return
        }
        Notifications.post(this, NOTIFICATION_ID, notification(state))
    }

    private fun notification(state: NodeState): android.app.Notification {
        val text = when {
            state.coordinator != null && state.loading -> getString(R.string.loading_layers_for_1_s, state.coordinator)
            state.coordinator != null && state.window != null -> getString(R.string.working_for_1_s_layers_2_d_3_d, state.coordinator,
                state.window.first, state.window.second - 1)
            state.coordinator != null -> getString(R.string.connected_to_1_s, state.coordinator)
            else -> getString(R.string.waiting_for_your_devices)
        }
        val open = PendingIntent.getActivity(this, 7, Intent(this, MainActivity::class.java)
            .putExtra(EXTRA_DEVICES, true)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)
        return NotificationCompat.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_notification)
            .setContentTitle(getString(R.string.sharing_this_phone))
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setCategory(NotificationCompat.CATEGORY_SERVICE)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .setContentIntent(open)
            .addAction(0, getString(R.string.stop_sharing), PendingIntent.getService(this, 8,
                Intent(this, NodeService::class.java).setAction(ACTION_STOP), PendingIntent.FLAG_IMMUTABLE))
            .build()
    }

    override fun onDestroy() {
        NodeMode.stopNative()
        wifiLock?.takeIf { it.isHeld }?.release()
        wakeLock?.takeIf { it.isHeld }?.release()
        super.onDestroy()
    }

    companion object {
        const val ACTION_STOP = "org.equity.app.action.STOP_NODE"
        const val EXTRA_DEVICES = "org.equity.app.extra.DEVICES"
        private const val CHANNEL = "node"
        private const val NOTIFICATION_ID = 4002
        private const val LOCK_LIMIT_MS = 12 * 60 * 60 * 1000L
    }
}
