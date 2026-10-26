package org.equity.app

import android.content.Context
import android.os.Build
import android.provider.Settings as AndroidSettings
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.Inet4Address
import java.net.NetworkInterface
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * What a linked device added to the last answer it took part in. Measured on this phone: its share of every answer
 * token (its own evaluation plus the link), against this phone's own time per layer in the same answer.
 */
data class Contribution(
    val modelId: String,
    val begin: Int,
    val end: Int,
    val msPerToken: Double,
    val computeMsPerToken: Double,
    val linkMsPerToken: Double,
    val localMsPerLayer: Double,
    val at: Long,
) {
    val layers get() = end - begin
    val computeMsPerLayer get() = computeMsPerToken / max(1, layers)
    /**
     * Its layers at this phone's measured cost per layer, less what they cost there. An estimate: with those layers
     * this phone would also spread its expert cache thinner, so the real saving is usually larger.
     */
    val savedMsPerToken get() = layers * localMsPerLayer - msPerToken
    val helps get() = savedMsPerToken > 0

    fun toJson(): JSONObject = JSONObject().put("model", modelId).put("begin", begin).put("end", end)
        .put("ms_per_token", msPerToken).put("compute_ms_per_token", computeMsPerToken)
        .put("link_ms_per_token", linkMsPerToken).put("local_ms_per_layer", localMsPerLayer).put("at", at)

    companion object {
        fun fromJson(json: JSONObject) = Contribution(json.getString("model"), json.getInt("begin"), json.getInt("end"),
            json.getDouble("ms_per_token"), json.getDouble("compute_ms_per_token"), json.getDouble("link_ms_per_token"),
            json.getDouble("local_ms_per_layer"), json.getLong("at"))
    }
}

/** A device this phone paired with, as this phone (the coordinator) remembers it. */
data class LinkedDevice(
    val id: String,
    val name: String,
    /** The native peer record: its public key, the pairing key and its addresses. Never shown. */
    val peer: String,
    val platform: String = "",
    val kind: String = "phone",
    val model: String = "",
    val memoryTotal: Long = 0,
    val memoryAvailable: Long = 0,
    val threads: Int = 0,
    /** A computer node's GPU, which holds its layers' shared weights and KV cache (eqt-node --gpu); null without. */
    val gpu: String? = null,
    val gpuMemoryFree: Long = 0,
    val gpuMemoryTotal: Long = 0,
    val models: List<String> = emptyList(),
    val engine: String? = null,
    val enabled: Boolean = true,
    /** null until checked. */
    val reachable: Boolean? = null,
    val link: String? = null,
    val rttMs: Double? = null,
    val checkedAt: Long = 0,
    val error: String? = null,
    /** Reached, but serving another coordinator when last checked. */
    val busy: Boolean = false,
    val contribution: Contribution? = null,
) {
    val computer get() = kind == "computer"
    fun holds(sha256: String) = sha256 in models

    fun toJson(): JSONObject = JSONObject().put("id", id).put("name", name).put("peer", peer).put("platform", platform)
        .put("kind", kind).put("model", model).put("memory_total", memoryTotal).put("memory_available", memoryAvailable)
        .put("threads", threads).put("gpu", gpu ?: JSONObject.NULL).put("gpu_memory_free", gpuMemoryFree)
        .put("gpu_memory_total", gpuMemoryTotal).put("models", JSONArray(models)).put("engine", engine ?: JSONObject.NULL)
        .put("enabled", enabled).put("reachable", reachable ?: JSONObject.NULL).put("link", link ?: JSONObject.NULL)
        .put("rtt_ms", rttMs ?: JSONObject.NULL).put("checked_at", checkedAt).put("error", error ?: JSONObject.NULL)
        .put("busy", busy)
        .put("contribution", contribution?.toJson() ?: JSONObject.NULL)

    companion object {
        fun fromJson(json: JSONObject): LinkedDevice {
            val models = json.optJSONArray("models")
            return LinkedDevice(
                id = json.getString("id"), name = json.getString("name"), peer = json.getString("peer"),
                platform = json.optString("platform"), kind = json.optString("kind", "phone"), model = json.optString("model"),
                memoryTotal = json.optLong("memory_total"), memoryAvailable = json.optLong("memory_available"),
                threads = json.optInt("threads"),
                gpu = json.optString("gpu").takeIf { !json.isNull("gpu") && it.isNotEmpty() },
                gpuMemoryFree = json.optLong("gpu_memory_free"), gpuMemoryTotal = json.optLong("gpu_memory_total"),
                models = if (models == null) emptyList() else List(models.length()) { models.getString(it) },
                engine = json.optString("engine").takeIf { !json.isNull("engine") && it.isNotEmpty() },
                enabled = json.optBoolean("enabled", true),
                reachable = if (json.isNull("reachable")) null else json.optBoolean("reachable"),
                link = json.optString("link").takeIf { !json.isNull("link") && it.isNotEmpty() },
                rttMs = if (json.isNull("rtt_ms")) null else json.optDouble("rtt_ms"),
                checkedAt = json.optLong("checked_at"),
                error = json.optString("error").takeIf { !json.isNull("error") && it.isNotEmpty() },
                busy = json.optBoolean("busy"),
                contribution = json.optJSONObject("contribution")?.let { Contribution.fromJson(it) },
            )
        }
    }
}

/** Layers a device takes before it has been measured on a model. */
private const val TRIAL_LAYERS = 8

/** GPU memory a node keeps for CUDA's context and the compute buffers beside its layers (Engine gpu_weights). */
private const val GPU_RESERVE_MIB = 768.0

/** One device's layers in a load: this phone runs [0, localEnd), each stage the next window. */
data class ClusterStage(val device: LinkedDevice, val begin: Int, val end: Int)

data class ClusterPlan(val layers: Int, val localEnd: Int, val stages: List<ClusterStage>, val excluded: List<Pair<LinkedDevice, String>>)

/**
 * This phone as the coordinator of a cluster: the devices it paired with, their reachability, the split of a model's
 * layers among them and what each one added to the answers it served. Pairing, checks and loads run off the main
 * thread; every native call here blocks.
 */
object Cluster {
    private val flow = MutableStateFlow<List<LinkedDevice>>(emptyList())
    val devices: StateFlow<List<LinkedDevice>> = flow.asStateFlow()
    /** Devices being checked right now. */
    val checking = MutableStateFlow<Set<String>>(emptySet())
    /** Devices running layers of the loaded model, by id: their window. A check would only find them busy. */
    val inUse = MutableStateFlow<Map<String, Pair<Int, Int>>>(emptyMap())
    private lateinit var file: File
    private lateinit var aloneFile: File
    // This phone's own decode speed per model, from answers without linked devices: the baseline the cluster is
    // compared with.
    private val alone = mutableMapOf<String, Double>()
    private val footprints = mutableMapOf<String, Footprint>()

    // Per-layer and head bytes of a model, from its header (window_footprint).
    private data class Footprint(val layers: Int, val sharedPerLayer: Long, val headBytes: Long, val layerExperts: Long,
                                 val lookaheadPerLayer: Long)

    fun init(context: Context) {
        file = File(stateDir(context), "devices.json")
        aloneFile = File(stateDir(context), "alone.json")
        flow.value = runCatching {
            val list = JSONObject(file.readText()).getJSONArray("devices")
            List(list.length()) { LinkedDevice.fromJson(list.getJSONObject(it)) }
        }.getOrDefault(emptyList())
        runCatching {
            val json = JSONObject(aloneFile.readText())
            json.keys().forEach { alone[it] = json.getDouble(it) }
        }
        aloneSpeeds.value = alone.toMap()
    }

    fun stateDir(context: Context) = File(context.filesDir, "cluster").apply { mkdirs() }

    /** The name other devices show for this phone: the one the owner gave it, else its model. */
    fun deviceName(context: Context): String =
        AndroidSettings.Global.getString(context.contentResolver, AndroidSettings.Global.DEVICE_NAME)?.takeIf { it.isNotBlank() }
            ?: Build.MODEL

    private fun save() {
        val list = JSONArray()
        flow.value.forEach { list.put(it.toJson()) }
        file.writeText(JSONObject().put("devices", list).toString())
    }

    private fun change(id: String, update: (LinkedDevice) -> LinkedDevice) {
        flow.update { list -> list.map { if (it.id == id) update(it) else it } }
        save()
    }

    /** Pairs with the device whose code was scanned; returns it once linked. */
    suspend fun pair(context: Context, uri: String): LinkedDevice = withContext(Dispatchers.IO) {
        val result = JSONObject(NativeBridge.clusterPair(stateDir(context).path.toByteArray(), deviceName(context).toByteArray(),
            uri.trim().toByteArray()).decodeToString())
        val id = result.getString("id")
        val previous = flow.value.firstOrNull { it.id == id }
        val device = described(LinkedDevice(id = id, name = result.getJSONObject("peer").optString("name", "Device"),
            peer = result.getJSONObject("peer").toString(), enabled = previous?.enabled ?: true,
            contribution = previous?.contribution), result.getJSONObject("hello"))
            .copy(reachable = true, checkedAt = System.currentTimeMillis())
        flow.update { list -> list.filter { it.id != id } + device }
        save()
        device
    }

    /** Reaches a linked device over each of its addresses and keeps the fastest one's latency. */
    suspend fun check(context: Context, id: String) {
        val device = flow.value.firstOrNull { it.id == id } ?: return
        if (id in inUse.value) return
        checking.update { it + id }
        try {
            val probe = withContext(Dispatchers.IO) {
                runCatching {
                    JSONObject(NativeBridge.clusterProbe(stateDir(context).path.toByteArray(), deviceName(context).toByteArray(),
                        device.peer.toByteArray()).decodeToString())
                }.getOrElse { JSONObject().put("reachable", false).put("error", it.message) }
            }
            change(id) { current ->
                val error = probe.optString("error")
                when {
                    probe.optBoolean("reachable") -> described(current, probe.getJSONObject("hello")).copy(reachable = true,
                        link = probe.optJSONObject("endpoint")?.optString("kind"), rttMs = probe.optDouble("rtt_ms"),
                        checkedAt = System.currentTimeMillis(), error = null, busy = false)
                    // The node answered, but another coordinator is using it.
                    "serving another device" in error -> current.copy(reachable = true, busy = true,
                        checkedAt = System.currentTimeMillis(), error = null)
                    else -> current.copy(reachable = false, busy = false, checkedAt = System.currentTimeMillis(), error = error)
                }
            }
        } finally {
            checking.update { it - id }
        }
    }

    suspend fun checkAll(context: Context) = flow.value.forEach { check(context, it.id) }

    fun setEnabled(id: String, enabled: Boolean) = change(id) { it.copy(enabled = enabled) }

    fun forget(id: String) {
        flow.update { list -> list.filter { it.id != id } }
        save()
    }

    // The node's hello: name, device facts, the models it holds and its engine build.
    private fun described(device: LinkedDevice, hello: JSONObject): LinkedDevice {
        val about = hello.optJSONObject("device") ?: JSONObject()
        val models = hello.optJSONArray("models") ?: JSONArray()
        return device.copy(
            name = hello.optString("name", device.name),
            platform = about.optString("platform", device.platform),
            kind = about.optString("kind", device.kind),
            model = about.optString("model", device.model),
            memoryTotal = about.optLong("memory_total_bytes", device.memoryTotal),
            memoryAvailable = about.optLong("memory_available_bytes", device.memoryAvailable),
            threads = about.optInt("threads", device.threads),
            gpu = about.optJSONObject("gpu")?.optString("name")?.takeIf { it.isNotEmpty() },
            gpuMemoryFree = about.optJSONObject("gpu")?.optLong("memory_free_bytes") ?: 0,
            gpuMemoryTotal = about.optJSONObject("gpu")?.optLong("memory_total_bytes") ?: 0,
            models = List(models.length()) { models.getJSONObject(it).getString("sha256") },
            engine = hello.optJSONObject("engine")?.optString("revision") ?: device.engine,
        )
    }

    /**
     * The linked devices a load of [model] would use now: usable ones, less those measured slower than this phone
     * unless this phone lacks the memory for the whole model ([relief]).
     */
    fun planned(model: CatalogModel, relief: Boolean): List<LinkedDevice> = usable(model).filter { device ->
        relief || device.contribution?.takeIf { it.modelId == model.id }?.helps != false
    }

    /** Linked devices this model could use now: enabled, reachable when last checked, holding the same file. */
    fun usable(model: CatalogModel): List<LinkedDevice> =
        flow.value.filter { it.enabled && it.reachable != false && !(it.busy && it.id !in inUse.value) && it.holds(model.sha256) }

    fun aloneSpeed(modelId: String): Double? = alone[modelId]

    /** The last answer's decode speed with linked devices, per model: shown beside this phone's own. */
    val clusterSpeed = MutableStateFlow<Map<String, Double>>(emptyMap())
    val aloneSpeeds = MutableStateFlow<Map<String, Double>>(emptyMap())

    private fun footprint(path: String, sha256: String): Footprint = footprints.getOrPut(sha256) {
        val whole = JSONObject(NativeBridge.windowFootprint(path.toByteArray(), 0, -1).decodeToString())
        val layers = whole.getInt("layers")
        val trunk = JSONObject(NativeBridge.windowFootprint(path.toByteArray(), 0, layers - 1).decodeToString())
        Footprint(layers, trunk.getLong("shared_bytes") / (layers - 1),
            whole.getLong("shared_bytes") - trunk.getLong("shared_bytes"), whole.getLong("largest_layer_routed_bytes"),
            trunk.optLong("lookahead_bytes") / (layers - 1))
    }

    /** Shared weights in MiB of layers [0, end) of a model, as this phone loads them. */
    fun localSharedMiB(path: String, sha256: String, end: Int): Int {
        val f = footprint(path, sha256)
        return ((f.sharedPerLayer * end) shr 20).toInt()
    }

    /**
     * How a model's layers go to this phone and the usable linked devices. Before any measurement each device gets
     * layers in proportion to the memory it has left for its expert cache, so every one keeps about the same share of
     * its layers' experts in memory. Once answers have run, layers follow the measured time per layer (evaluation and
     * link), and a device that costs more per layer than this phone gets none. This phone keeps the first layers
     * (the n-gram layer reads the token history held here); the device that last holds layers also computes the head.
     */
    fun plan(model: CatalogModel, path: String, localFreeMiB: Int, batch: Int, contextTokens: Int, fullSpeedMiB: Int): ClusterPlan? {
        val candidates = usable(model)
        // Without the memory to run the whole model at full speed, this phone alone would thrash or be stopped by
        // Android: linked devices then take layers even when they are slower per layer.
        val relief = localFreeMiB < fullSpeedMiB
        if (candidates.isEmpty()) return null
        val f = footprint(path, model.sha256)
        val mib = 1L shl 20
        val layerMiB = f.sharedPerLayer.toDouble() / mib
        val headMiB = f.headBytes.toDouble() / mib
        // A GPU node keeps the lookahead's copies of its layers' routers and mixers in memory.
        val lookaheadMiB = f.lookaheadPerLayer.toDouble() / mib
        val computeMiB = model.stream.computeMiBPer512 * batch / 512.0
        val kvMiB = (if (model.kvStorageMiBPer1k > 0) model.kvMemoryMiBPer1k else model.contextMiBPer1k) * contextTokens / 1024.0
        // A prompt batch keeps almost a whole layer's experts in memory at once: every device needs that much cache.
        val workingMiB = model.stream.layerWorkingSetMiB(batch).toDouble()
        val reserveMiB = 384.0 + 256.0
        val excluded = mutableListOf<Pair<LinkedDevice, String>>()
        // gpuFreeMiB > 0: the device's GPU holds its layers' shared weights and KV cache, its memory the expert cache.
        data class Member(val device: LinkedDevice?, val freeMiB: Double, val msPerLayer: Double?, val gpuFreeMiB: Double = 0.0)
        val members = mutableListOf(Member(null, localFreeMiB.toDouble(), null))
        val localMs = candidates.mapNotNull { it.contribution?.takeIf { c -> c.modelId == model.id }?.localMsPerLayer }.maxOrNull()
        for (device in candidates) {
            val free = device.memoryAvailable.toDouble() / mib
            val gpuFree = device.gpuMemoryFree.toDouble() / mib
            val fits = if (gpuFree > 0) {
                free >= computeMiB + reserveMiB + workingMiB + 2 * lookaheadMiB && gpuFree >= GPU_RESERVE_MIB + kvMiB + 2 * layerMiB
            } else {
                free >= computeMiB + reserveMiB + workingMiB + 2 * layerMiB
            }
            if (!fits) {
                excluded += device to "memory"
                continue
            }
            val measured = device.contribution?.takeIf { it.modelId == model.id }
            val perLayer = measured?.let { it.msPerToken / max(1, it.layers) }
            // Measured slower per layer than this phone, link included: its layers cost more there than here.
            if (!relief && perLayer != null && localMs != null && perLayer > localMs) {
                excluded += device to "slower"
                continue
            }
            members += Member(device, free, perLayer, gpuFree)
        }
        if (members.size < 2) return ClusterPlan(f.layers, f.layers, emptyList(), excluded)
        // The head goes to the last member: the one with the most memory among the linked devices.
        val ordered = listOf(members.first()) + members.drop(1).sortedBy { it.freeMiB }
        // Measured speed once every member has been measured on this model; memory left for the cache before (and
        // whenever memory is what the linked devices add).
        val measuredAll = !relief && localMs != null && localMs > 0 && ordered.drop(1).all { (it.msPerLayer ?: 0.0) > 0 }
        val weights = ordered.mapIndexed { index, member ->
            if (measuredAll) {
                1.0 / (member.msPerLayer ?: localMs!!)
            } else if (member.gpuFreeMiB > 0) {
                max(0.0, member.freeMiB - computeMiB - reserveMiB - workingMiB)
            } else {
                val head = if (index == ordered.lastIndex) headMiB else 0.0
                max(0.0, member.freeMiB - computeMiB - kvMiB - reserveMiB - workingMiB - head)
            }
        }
        val total = weights.sum().takeIf { it > 0 } ?: return ClusterPlan(f.layers, f.layers, emptyList(), excluded)
        val counts = weights.map { (it / total * f.layers).roundToInt() }.toMutableList()
        // Memory caps: shared weights of the layers plus a working set must fit beside the fixed costs. A device never
        // measured on this model takes at most a trial share: its first answer measures it without risking a slow one.
        ordered.forEachIndexed { index, member ->
            val head = if (index == ordered.lastIndex) headMiB else 0.0
            var cap = if (member.gpuFreeMiB > 0) {
                minOf(((member.gpuFreeMiB - GPU_RESERVE_MIB - kvMiB - head) / layerMiB).toInt(),
                    ((member.freeMiB - computeMiB - reserveMiB - workingMiB) / (lookaheadMiB + 16)).toInt())
            } else {
                ((member.freeMiB - computeMiB - kvMiB - reserveMiB - workingMiB - head) / (layerMiB + 16)).toInt()
            }
            if (!relief && member.device != null && member.msPerLayer == null) cap = minOf(cap, TRIAL_LAYERS)
            counts[index] = counts[index].coerceIn(if (index == 0) 2 else 1, max(if (index == 0) 2 else 1, cap))
        }
        // Rounding and caps: what is left goes to this phone, or is taken from the largest shares.
        var difference = f.layers - counts.sum()
        if (difference > 0) {
            counts[0] += difference
            difference = 0
        }
        val byWeight = weights.indices.sortedByDescending { weights[it] }
        while (difference < 0) {
            var moved = false
            for (index in byWeight) {
                if (difference == 0) break
                if (counts[index] > (if (index == 0) 2 else 1)) { counts[index]--; difference++; moved = true }
            }
            if (!moved) break
        }
        if (counts.sum() != f.layers) return ClusterPlan(f.layers, f.layers, emptyList(), excluded)
        var at = counts[0]
        val stages = ordered.drop(1).mapIndexed { i, member ->
            val begin = at
            at += counts[i + 1]
            ClusterStage(member.device!!, begin, at)
        }.filter { it.end > it.begin }
        return ClusterPlan(f.layers, counts[0], stages, excluded)
    }

    /** After an answer: this phone's baseline when it ran alone, or each linked device's measured contribution. */
    fun record(modelId: String, result: JSONObject, plan: ClusterPlan?) {
        val tokens = result.optInt("generated_tokens")
        if (tokens < 4) return
        val cluster = result.optJSONObject("cluster")
        if (cluster == null || plan == null) {
            alone[modelId] = result.optDouble("decode_tokens_per_second")
            aloneSpeeds.value = alone.toMap()
            runCatching { aloneFile.writeText(JSONObject(alone as Map<*, *>).toString()) }
            return
        }
        clusterSpeed.update { it + (modelId to result.optDouble("decode_tokens_per_second")) }
        val stages = cluster.optJSONArray("stages") ?: return
        var remoteMs = 0.0
        for (i in 0 until stages.length()) remoteMs += stages.getJSONObject(i).getJSONObject("answer").optDouble("round_trip_ms")
        // Answer tokens: every sampled token after the first came from one decode evaluation through every stage.
        val evaluations = max(1, tokens - 1)
        val localMsPerLayer = (result.optDouble("decode_ms") - remoteMs) / evaluations / max(1, plan.localEnd)
        val now = System.currentTimeMillis()
        for (i in 0 until stages.length()) {
            val stage = stages.getJSONObject(i)
            val answer = stage.getJSONObject("answer")
            val count = max(1, answer.optInt("tokens"))
            val device = plan.stages.getOrNull(i)?.device ?: continue
            val contribution = Contribution(modelId, stage.getInt("begin"), stage.getInt("end"),
                msPerToken = answer.optDouble("round_trip_ms") / count,
                computeMsPerToken = answer.optDouble("compute_ms") / count,
                linkMsPerToken = (answer.optDouble("round_trip_ms") - answer.optDouble("node_ms")) / count,
                localMsPerLayer = localMsPerLayer, at = now)
            change(device.id) { it.copy(contribution = contribution, reachable = true) }
        }
    }
}

/** The addresses other devices can reach this phone at: Wi-Fi (also its own hotspot), USB tethering, Ethernet. */
fun localEndpoints(port: Int): JSONArray {
    val list = JSONArray()
    runCatching {
        for (network in NetworkInterface.getNetworkInterfaces()) {
            if (!network.isUp || network.isLoopback) continue
            val name = network.name
            val kind = when {
                name.startsWith("wlan") || name.startsWith("swlan") || name.startsWith("ap") -> "wifi"
                name.startsWith("rndis") || name.startsWith("usb") || name.startsWith("ncm") -> "usb"
                name.startsWith("eth") -> "lan"
                else -> continue // mobile data, VPNs and virtual links reach none of the owner's devices
            }
            for (address in network.inetAddresses) {
                if (address is Inet4Address && !address.isLinkLocalAddress) {
                    list.put(JSONObject().put("host", address.hostAddress).put("port", port).put("kind", kind))
                }
            }
        }
    }
    return list
}

/** CPUs of the big and middle clusters (capacity at least half the largest); 0 when the kernel does not say. */
fun performanceCores(): Int {
    val capacities = (0 until 16).mapNotNull { cpu ->
        runCatching { File("/sys/devices/system/cpu/cpu$cpu/cpu_capacity").readText().trim().toInt() }.getOrNull()
    }
    val largest = capacities.maxOrNull() ?: return 0
    return capacities.count { it * 2 >= largest }
}
