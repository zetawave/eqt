package org.equity.app.ui

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.CheckCircle
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.Computer
import androidx.compose.material.icons.outlined.ContentPaste
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material.icons.outlined.Devices
import androidx.compose.material.icons.outlined.ErrorOutline
import androidx.compose.material.icons.outlined.FlashlightOff
import androidx.compose.material.icons.outlined.FlashlightOn
import androidx.compose.material.icons.outlined.Lock
import androidx.compose.material.icons.outlined.MoreVert
import androidx.compose.material.icons.outlined.QrCodeScanner
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Share
import androidx.compose.material.icons.outlined.Smartphone
import androidx.compose.material.icons.outlined.Usb
import androidx.compose.material.icons.outlined.Wifi
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.BlendMode
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.CompositingStrategy
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import org.equity.app.AppNavigation
import org.equity.app.Catalog
import org.equity.app.Cluster
import org.equity.app.EngineController
import org.equity.app.EngineState
import org.equity.app.LinkedDevice
import org.equity.app.NodeMode
import org.equity.app.NodeState
import org.equity.app.Phase
import org.equity.app.R
import org.equity.app.SettingsStore
import org.equity.app.formatBytes
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToInt

@Composable
fun DevicesScreen(engine: EngineState) {
    val strings = LocalContext.current.resources
    val context = LocalContext.current
    val devices by Cluster.devices.collectAsStateWithLifecycle()
    val checking by Cluster.checking.collectAsStateWithLifecycle()
    val inUse by Cluster.inUse.collectAsStateWithLifecycle()
    val node by NodeMode.state.collectAsStateWithLifecycle()
    val settings by SettingsStore.state.collectAsStateWithLifecycle()
    var pairing by rememberSaveable { mutableStateOf(false) }
    val linkToPair by AppNavigation.pairUri.collectAsStateWithLifecycle()
    val scope = rememberCoroutineScope()
    // Opening the screen refreshes every device's reachability, off the main thread.
    LaunchedEffect(devices.size) { if (devices.isNotEmpty() && !node.running) Cluster.checkAll(context) }

    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(start = 16.dp, end = 16.dp, bottom = 24.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        item {
            Column(Modifier.statusBarsPadding().padding(top = 20.dp, start = 4.dp, bottom = 2.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(strings.getString(R.string.devices), style = MaterialTheme.typography.headlineMedium, modifier = Modifier.weight(1f))
                    HelpButton(strings.getString(R.string.how_linked_devices_work), strings.getString(R.string.linked_devices_help))
                }
                Text(strings.getString(R.string.devices_subtitle), style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
        item {
            LinkedDevicesCard(
                devices = devices, checking = checking, inUse = inUse, useThem = settings.useLinkedDevices, engine = engine,
                onUse = { use -> SettingsStore.update(context) { it.copy(useLinkedDevices = use) } },
                onAdd = { pairing = true },
                onCheck = { scope.launch { Cluster.checkAll(context) } },
                onCheckOne = { id -> scope.launch { Cluster.check(context, id) } },
            )
        }
        item { ShareThisPhoneCard(node, engine) }
        item {
            Row(Modifier.fillMaxWidth().padding(horizontal = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Outlined.Lock, contentDescription = null, tint = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(8.dp))
                Text(strings.getString(R.string.devices_privacy_note), style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
    if (pairing || linkToPair != null) PairingDialog(opened = linkToPair, onDismiss = {
        pairing = false
        AppNavigation.pairUri.value = null
    })
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun LinkedDevicesCard(
    devices: List<LinkedDevice>, checking: Set<String>, inUse: Map<String, Pair<Int, Int>>, useThem: Boolean, engine: EngineState,
    onUse: (Boolean) -> Unit, onAdd: () -> Unit, onCheck: () -> Unit, onCheckOne: (String) -> Unit,
) {
    val strings = LocalContext.current.resources
    val colors = MaterialTheme.colorScheme
    PremiumCard(tint = devices.isNotEmpty()) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(strings.getString(R.string.linked_devices), style = MaterialTheme.typography.titleMedium)
                Text(
                    if (devices.isEmpty()) strings.getString(R.string.linked_devices_empty_summary)
                    else strings.getString(R.string.linked_devices_summary),
                    style = MaterialTheme.typography.bodySmall, color = colors.onSurfaceVariant,
                )
            }
            if (devices.isNotEmpty()) Switch(checked = useThem, onCheckedChange = onUse)
        }
        if (devices.isNotEmpty()) {
            Spacer(Modifier.height(4.dp))
            Text(if (useThem) strings.getString(R.string.used_when_a_large_model_loads) else strings.getString(R.string.not_used_large_models_load_on_this_phone),
                style = MaterialTheme.typography.labelMedium, color = if (useThem) colors.primary else colors.onSurfaceVariant)
            SpeedComparison()
        }
        Spacer(Modifier.height(14.dp))
        if (devices.isEmpty()) {
            EmptyDevices()
        } else {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                devices.forEach { device ->
                    DeviceRow(device, checking = device.id in checking, window = inUse[device.id], engine = engine,
                        onCheck = { onCheckOne(device.id) })
                }
            }
        }
        Spacer(Modifier.height(16.dp))
        FlowRow(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End),
            verticalArrangement = Arrangement.spacedBy(8.dp)) {
            if (devices.isNotEmpty()) {
                TextButton(onClick = onCheck, enabled = checking.isEmpty()) {
                    Icon(Icons.Outlined.Refresh, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text(strings.getString(R.string.check_again))
                }
            }
            GradientButton(onClick = onAdd, icon = Icons.Outlined.QrCodeScanner, compact = true) {
                Text(strings.getString(R.string.add_a_device), style = MaterialTheme.typography.labelLarge)
            }
        }
    }
}

/** The last answer with linked devices against this phone alone, per model: the plain answer to "does it help?". */
@Composable
private fun SpeedComparison() {
    val strings = LocalContext.current.resources
    val colors = MaterialTheme.colorScheme
    val withDevices by Cluster.clusterSpeed.collectAsStateWithLifecycle()
    val alone by Cluster.aloneSpeeds.collectAsStateWithLifecycle()
    withDevices.forEach { (modelId, together) ->
        val model = Catalog.byId(modelId) ?: return@forEach
        val single = alone[modelId]
        Spacer(Modifier.height(10.dp))
        Row(Modifier.fillMaxWidth().background(colors.surfaceContainerHighest.copy(alpha = 0.6f), RoundedCornerShape(14.dp))
            .padding(horizontal = 12.dp, vertical = 10.dp), verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(model.name.substringBefore(" ·"), style = MaterialTheme.typography.labelMedium, color = colors.onSurfaceVariant)
                Text(
                    if (single != null) strings.getString(R.string.speed_with_devices_1_s_alone_2_s, formatSpeed(together), formatSpeed(single))
                    else strings.getString(R.string.speed_with_devices_1_s, formatSpeed(together)),
                    style = MaterialTheme.typography.bodySmall,
                )
            }
            if (single != null) {
                val faster = together >= single
                val change = ((together / single - 1) * 100).roundToInt()
                Pill(if (faster) "+$change%" else "$change%", if (faster) colors.primaryContainer else colors.errorContainer,
                    if (faster) colors.onPrimaryContainer else colors.onErrorContainer)
            }
        }
    }
}

private fun formatSpeed(tokensPerSecond: Double) = String.format(Locale.getDefault(), "%.1f", tokensPerSecond)

@Composable
private fun EmptyDevices() {
    val strings = LocalContext.current.resources
    val colors = MaterialTheme.colorScheme
    Row(verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(52.dp).background(colors.surfaceContainerHighest, CircleShape), contentAlignment = Alignment.Center) {
            Icon(Icons.Outlined.Devices, contentDescription = null, tint = colors.primary, modifier = Modifier.size(26.dp))
        }
        Spacer(Modifier.width(14.dp))
        Text(strings.getString(R.string.linked_devices_empty), style = MaterialTheme.typography.bodyMedium, color = colors.onSurfaceVariant)
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun DeviceRow(device: LinkedDevice, checking: Boolean, window: Pair<Int, Int>?, engine: EngineState, onCheck: () -> Unit) {
    val strings = LocalContext.current.resources
    val colors = MaterialTheme.colorScheme
    var menu by remember { mutableStateOf(false) }
    var confirmForget by remember { mutableStateOf(false) }
    val online = device.reachable == true || window != null
    Box(
        Modifier.fillMaxWidth().background(colors.surfaceContainer.copy(alpha = 0.7f), RoundedCornerShape(18.dp))
            .border(1.dp, colors.outlineVariant, RoundedCornerShape(18.dp)).padding(start = 14.dp, end = 4.dp, top = 12.dp, bottom = 12.dp),
    ) {
        Column {
            Row(verticalAlignment = Alignment.CenterVertically) {
                DeviceAvatar(if (device.computer) Icons.Outlined.Computer else Icons.Outlined.Smartphone,
                    status = when { checking -> Status.Checking; online -> Status.Online; device.reachable == false -> Status.Offline; else -> Status.Unknown })
                Spacer(Modifier.width(12.dp))
                Column(Modifier.weight(1f)) {
                    Text(device.name, style = MaterialTheme.typography.titleSmall, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        if (online && device.link != null && !checking) {
                            Icon(if (device.link == "usb") Icons.Outlined.Usb else Icons.Outlined.Wifi, contentDescription = null,
                                tint = colors.onSurfaceVariant, modifier = Modifier.size(14.dp))
                            Spacer(Modifier.width(4.dp))
                        }
                        Text(statusLine(device, checking, window), style = MaterialTheme.typography.bodySmall,
                            color = when {
                                window != null -> colors.primary
                                device.reachable == false && !checking -> colors.error
                                else -> colors.onSurfaceVariant
                            },
                            maxLines = 2, overflow = TextOverflow.Ellipsis)
                    }
                }
                Switch(checked = device.enabled, onCheckedChange = { Cluster.setEnabled(device.id, it) },
                    enabled = engine.phase != Phase.Loading)
                Box {
                    IconButton(onClick = { menu = true }) {
                        Icon(Icons.Outlined.MoreVert, contentDescription = strings.getString(R.string.options_for_1_s, device.name),
                            tint = colors.onSurfaceVariant)
                    }
                    DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                        DropdownMenuItem(text = { Text(strings.getString(R.string.check_again)) },
                            leadingIcon = { Icon(Icons.Outlined.Refresh, contentDescription = null) },
                            onClick = { menu = false; onCheck() })
                        DropdownMenuItem(text = { Text(strings.getString(R.string.forget_device), color = colors.error) },
                            leadingIcon = { Icon(Icons.Outlined.Delete, contentDescription = null, tint = colors.error) },
                            onClick = { menu = false; confirmForget = true })
                    }
                }
            }
            Spacer(Modifier.height(8.dp))
            FlowRow(Modifier.padding(start = 52.dp, end = 10.dp), horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp)) {
                if (device.memoryTotal > 0) Pill(strings.getString(R.string.value_1_s_free_of_2_s, formatBytes(device.memoryAvailable),
                    formatBytes(device.memoryTotal)), colors.surfaceContainerHighest, colors.onSurface)
                device.gpu?.let { gpu ->
                    Pill(strings.getString(R.string.gpu_1_s_2_s_free, gpu, formatBytes(device.gpuMemoryFree)),
                        colors.tertiaryContainer, colors.onTertiaryContainer)
                }
                val held = Catalog.models.filter { device.holds(it.sha256) }
                if (held.isEmpty()) Pill(strings.getString(R.string.no_catalog_model), colors.surfaceContainerHighest, colors.onSurfaceVariant)
                held.forEach { Pill(it.name.substringBefore(" ·"), colors.secondaryContainer, colors.onSecondaryContainer) }
            }
            device.contribution?.let { contribution ->
                val model = Catalog.byId(contribution.modelId)
                Spacer(Modifier.height(8.dp))
                Row(Modifier.padding(start = 52.dp, end = 10.dp), verticalAlignment = Alignment.Top) {
                    Icon(if (contribution.helps) Icons.Outlined.CheckCircle else Icons.Outlined.ErrorOutline, contentDescription = null,
                        tint = if (contribution.helps) colors.primary else colors.tertiary, modifier = Modifier.size(16.dp).padding(top = 1.dp))
                    Spacer(Modifier.width(6.dp))
                    Text(
                        strings.getString(if (contribution.helps) R.string.contribution_helps else R.string.contribution_slows,
                            model?.name?.substringBefore(" ·") ?: "", contribution.begin, contribution.end - 1,
                            contribution.msPerToken.roundToInt(), contribution.linkMsPerToken.coerceAtLeast(0.0).roundToInt(),
                            abs(contribution.savedMsPerToken).roundToInt()),
                        style = MaterialTheme.typography.bodySmall,
                        color = if (contribution.helps) colors.onSurface else colors.tertiary,
                    )
                }
            }
        }
    }
    if (confirmForget) {
        AlertDialog(
            onDismissRequest = { confirmForget = false },
            title = { Text(strings.getString(R.string.forget_1_s, device.name)) },
            text = { Text(strings.getString(R.string.forget_device_explanation)) },
            confirmButton = {
                TextButton(onClick = { confirmForget = false; Cluster.forget(device.id) }) {
                    Text(strings.getString(R.string.forget_device), color = colors.error)
                }
            },
            dismissButton = { TextButton(onClick = { confirmForget = false }) { Text(strings.getString(R.string.keep)) } },
            containerColor = colors.surfaceContainerHigh,
        )
    }
}

private enum class Status { Online, Offline, Checking, Unknown }

@Composable
private fun DeviceAvatar(icon: ImageVector, status: Status) {
    val colors = MaterialTheme.colorScheme
    val dot = when (status) {
        Status.Online -> Teal
        Status.Offline -> colors.error
        Status.Checking -> colors.tertiary
        Status.Unknown -> colors.outline
    }
    val pulse = rememberInfiniteTransition(label = "statusPulse")
    val alpha by pulse.animateFloat(0.35f, 1f, infiniteRepeatable(tween(700), RepeatMode.Reverse), label = "dotAlpha")
    Box(Modifier.size(40.dp)) {
        Box(Modifier.size(40.dp).background(colors.surfaceContainerHighest, CircleShape), contentAlignment = Alignment.Center) {
            Icon(icon, contentDescription = null, tint = colors.onSurface, modifier = Modifier.size(22.dp))
        }
        Box(Modifier.align(Alignment.BottomEnd).size(12.dp).background(colors.surfaceContainer, CircleShape), contentAlignment = Alignment.Center) {
            Box(Modifier.size(8.dp).alpha(if (status == Status.Checking) alpha else 1f).background(dot, CircleShape))
        }
    }
}

@Composable
private fun statusLine(device: LinkedDevice, checking: Boolean, window: Pair<Int, Int>?): String {
    val strings = LocalContext.current.resources
    return when {
        window != null -> strings.getString(R.string.working_with_this_phone_layers_1_d_2_d, window.first, window.second - 1)
        checking -> strings.getString(R.string.checking)
        device.busy -> strings.getString(R.string.busy_with_another_device)
        device.reachable == true -> {
            val link = when (device.link) {
                "usb" -> strings.getString(R.string.link_usb)
                "lan" -> strings.getString(R.string.link_lan)
                else -> strings.getString(R.string.link_wifi)
            }
            device.rttMs?.let { strings.getString(R.string.online_1_s_2_s_ms, link, formatLatency(it)) }
                ?: strings.getString(R.string.online_1_s, link)
        }
        device.reachable == false -> strings.getString(R.string.not_reachable_open_sharing)
        else -> strings.getString(R.string.not_checked_yet)
    }
}

private fun formatLatency(ms: Double) = if (ms < 10) String.format(Locale.US, "%.1f", ms) else ms.roundToInt().toString()

@Composable
private fun ShareThisPhoneCard(node: NodeState, engine: EngineState) {
    val strings = LocalContext.current.resources
    val context = LocalContext.current
    val colors = MaterialTheme.colorScheme
    var confirmUnload by remember { mutableStateOf(false) }
    val start = {
        if (engine.phase != Phase.Empty) confirmUnload = true else NodeMode.start(context)
    }
    PremiumCard(tint = node.running) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Outlined.Share, contentDescription = null, tint = colors.primary, modifier = Modifier.size(22.dp))
            Spacer(Modifier.width(10.dp))
            Column(Modifier.weight(1f)) {
                Text(strings.getString(R.string.share_this_phone), style = MaterialTheme.typography.titleMedium)
                Text(strings.getString(if (node.running) R.string.share_this_phone_on else R.string.share_this_phone_summary),
                    style = MaterialTheme.typography.bodySmall, color = colors.onSurfaceVariant)
            }
        }
        AnimatedContent(targetState = node.running to node.starting, label = "shareState",
            transitionSpec = { fadeIn(tween(220)) togetherWith fadeOut(tween(160)) }) { (running, starting) ->
            Column(Modifier.fillMaxWidth()) {
                when {
                    running -> RunningNode(node)
                    starting -> {
                        Spacer(Modifier.height(18.dp))
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp)
                            Spacer(Modifier.width(10.dp))
                            Text(strings.getString(R.string.starting), style = MaterialTheme.typography.bodySmall, color = colors.onSurfaceVariant)
                        }
                    }
                    else -> {
                        node.error?.let {
                            Spacer(Modifier.height(10.dp))
                            Text(it, style = MaterialTheme.typography.bodySmall, color = colors.error)
                        }
                        Spacer(Modifier.height(16.dp))
                        PremiumOutlinedButton(onClick = start, modifier = Modifier.align(Alignment.End), compact = true) {
                            Text(strings.getString(R.string.start_sharing), style = MaterialTheme.typography.labelLarge)
                        }
                    }
                }
            }
        }
    }
    if (confirmUnload) {
        AlertDialog(
            onDismissRequest = { confirmUnload = false },
            title = { Text(strings.getString(R.string.share_this_phone)) },
            text = { Text(strings.getString(R.string.sharing_unloads_the_model_1_s, engine.modelName ?: "")) },
            confirmButton = {
                TextButton(onClick = {
                    confirmUnload = false
                    EngineController.unload()
                    NodeMode.start(context)
                }) { Text(strings.getString(R.string.unload_and_share)) }
            },
            dismissButton = { TextButton(onClick = { confirmUnload = false }) { Text(strings.getString(R.string.cancel)) } },
            containerColor = colors.surfaceContainerHigh,
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun RunningNode(node: NodeState) {
    val strings = LocalContext.current.resources
    val context = LocalContext.current
    val colors = MaterialTheme.colorScheme
    Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally) {
        Spacer(Modifier.height(18.dp))
        if (node.offer != null && node.endpoints.isNotEmpty()) {
            Box(Modifier.widthIn(max = 300.dp).fillMaxWidth().border(1.5.dp, BrandGradient, RoundedCornerShape(26.dp)).padding(6.dp)) {
                QrCode(node.offer, Modifier.fillMaxWidth())
            }
            Spacer(Modifier.height(12.dp))
            Text(strings.getString(R.string.scan_this_code_on_your_other_device), style = MaterialTheme.typography.bodySmall,
                color = colors.onSurfaceVariant, textAlign = TextAlign.Center)
        } else {
            Text(strings.getString(R.string.no_network_to_share_on), style = MaterialTheme.typography.bodySmall, color = colors.error,
                textAlign = TextAlign.Center)
        }
        Spacer(Modifier.height(14.dp))
        Text(node.name, style = MaterialTheme.typography.titleSmall)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally),
            verticalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.padding(top = 6.dp)) {
            node.endpoints.forEach { (kind, host) ->
                Pill("${if (kind == "usb") "USB" else if (kind == "lan") "LAN" else "Wi-Fi"} · $host", colors.surfaceContainerHighest, colors.onSurface)
            }
        }
    }
    Spacer(Modifier.height(16.dp))
    HorizontalDivider(color = colors.outlineVariant)
    Spacer(Modifier.height(12.dp))
    Row(verticalAlignment = Alignment.CenterVertically) {
        val active = node.coordinator != null
        val pulse = rememberInfiniteTransition(label = "nodePulse")
        val alpha by pulse.animateFloat(0.3f, 1f, infiniteRepeatable(tween(900), RepeatMode.Reverse), label = "nodeAlpha")
        Box(Modifier.size(9.dp).alpha(if (active) 1f else alpha).background(if (active) Teal else colors.tertiary, CircleShape))
        Spacer(Modifier.width(10.dp))
        Text(
            when {
                node.coordinator != null && node.loading -> strings.getString(R.string.loading_layers_for_1_s, node.coordinator)
                node.coordinator != null && node.window != null -> strings.getString(R.string.working_for_1_s_layers_2_d_3_d,
                    node.coordinator, node.window.first, node.window.second - 1) +
                    (node.cacheMiB?.let { " · " + strings.getString(R.string.value_1_s_expert_cache, formatBytes(it.toLong() shl 20)) } ?: "")
                node.coordinator != null -> strings.getString(R.string.connected_to_1_s, node.coordinator)
                node.window != null -> strings.getString(R.string.ready_layers_kept_1_d_2_d, node.window.first, node.window.second - 1)
                else -> strings.getString(R.string.waiting_for_your_devices)
            },
            style = MaterialTheme.typography.bodySmall, color = colors.onSurface, modifier = Modifier.weight(1f),
        )
    }
    if (node.loading) {
        Spacer(Modifier.height(8.dp))
        GradientProgress(node.loadPercent?.let { it / 100f })
    }
    node.error?.let {
        Spacer(Modifier.height(8.dp))
        Text(it, style = MaterialTheme.typography.bodySmall, color = colors.error)
    }
    if (node.paired.isNotEmpty()) {
        Spacer(Modifier.height(12.dp))
        Text(strings.getString(R.string.devices_that_can_use_this_phone), style = MaterialTheme.typography.labelMedium,
            color = colors.onSurfaceVariant)
        node.paired.forEach { (id, name) ->
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(name.ifEmpty { strings.getString(R.string.unnamed_device) }, style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.weight(1f))
                TextButton(onClick = { NodeMode.forget(id) }) { Text(strings.getString(R.string.remove)) }
            }
        }
    }
    Spacer(Modifier.height(10.dp))
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
        PremiumOutlinedButton(onClick = { NodeMode.stop(context) }, compact = true, contentColor = colors.error) {
            Text(strings.getString(R.string.stop_sharing), style = MaterialTheme.typography.labelLarge)
        }
    }
}

private sealed interface PairingStep {
    data object Scanning : PairingStep
    /** A code that arrived as a link: never paired without the owner's tap. */
    data class Confirm(val uri: String, val name: String) : PairingStep
    data class Pairing(val name: String) : PairingStep
    data class Paired(val device: LinkedDevice) : PairingStep
    data class Failed(val message: String) : PairingStep
}

/** Full-screen pairing: the camera finds the other device's code, then the link is made and checked. */
@Composable
private fun PairingDialog(opened: String?, onDismiss: () -> Unit) {
    val strings = LocalContext.current.resources
    val context = LocalContext.current
    val colors = MaterialTheme.colorScheme
    val haptics = LocalHapticFeedback.current
    val clipboard = LocalClipboardManager.current
    val scope = rememberCoroutineScope()
    var granted by remember {
        mutableStateOf(ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED)
    }
    var asked by rememberSaveable { mutableStateOf(false) }
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted = it; asked = true }
    // A link to confirm needs no camera; scanning asks for it once.
    LaunchedEffect(Unit) { if (!granted && opened == null) permission.launch(Manifest.permission.CAMERA) }
    val openedName = opened?.let { uri -> Regex("[?&]n=([^&]*)").find(uri)?.groupValues?.get(1)?.let { Uri.decode(it) } }
    var step by remember { mutableStateOf<PairingStep>(if (opened != null) PairingStep.Confirm(opened, openedName ?: "") else PairingStep.Scanning) }
    var torch by remember { mutableStateOf(false) }
    var pasting by remember { mutableStateOf(false) }
    var link by remember { mutableStateOf("") }
    val pair = { uri: String ->
        val name = Regex("[?&]n=([^&]*)").find(uri)?.groupValues?.get(1)?.let { Uri.decode(it) } ?: strings.getString(R.string.device)
        step = PairingStep.Pairing(name)
        scope.launch {
            step = try {
                PairingStep.Paired(Cluster.pair(context, uri))
            } catch (error: Exception) {
                PairingStep.Failed(error.message ?: strings.getString(R.string.pairing_failed))
            }
            if (step is PairingStep.Paired) {
                haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                delay(1400)
                onDismiss()
            }
        }
        Unit
    }
    Dialog(onDismissRequest = onDismiss, properties = DialogProperties(usePlatformDefaultWidth = false, decorFitsSystemWindows = false)) {
        Box(Modifier.fillMaxSize().background(Color.Black)) {
            if (granted && step is PairingStep.Scanning && !pasting) {
                QrScanner(torch = torch, accept = { it.startsWith("equity-node://") }, onCode = {
                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                    pair(it)
                }, modifier = Modifier.fillMaxSize())
                Viewfinder(Modifier.fillMaxSize())
            }
            Row(Modifier.fillMaxWidth().statusBarsPadding().padding(8.dp), verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = onDismiss) {
                    Icon(Icons.Outlined.Close, contentDescription = strings.getString(R.string.close), tint = Color.White)
                }
                Spacer(Modifier.weight(1f))
                if (granted && step is PairingStep.Scanning && !pasting) IconButton(onClick = { torch = !torch }) {
                    Icon(if (torch) Icons.Outlined.FlashlightOn else Icons.Outlined.FlashlightOff,
                        contentDescription = strings.getString(R.string.torch), tint = Color.White)
                }
            }
            Column(
                Modifier.align(Alignment.BottomCenter).fillMaxWidth().navigationBarsPadding().padding(16.dp)
                    .background(colors.surfaceContainerLow.copy(alpha = 0.94f), RoundedCornerShape(26.dp))
                    .border(1.dp, colors.outlineVariant, RoundedCornerShape(26.dp)).padding(20.dp),
            ) {
                AnimatedContent(targetState = step, label = "pairingStep",
                    transitionSpec = { fadeIn(tween(200)) togetherWith fadeOut(tween(140)) }) { current ->
                    Column {
                        when (current) {
                            PairingStep.Scanning -> {
                                Text(strings.getString(R.string.add_a_device), style = MaterialTheme.typography.titleMedium)
                                Spacer(Modifier.height(6.dp))
                                Text(
                                    if (!granted && asked) strings.getString(R.string.camera_needed_to_scan)
                                    else strings.getString(R.string.point_the_camera_at_the_code),
                                    style = MaterialTheme.typography.bodySmall, color = colors.onSurfaceVariant)
                                if (!granted && asked) {
                                    Spacer(Modifier.height(8.dp))
                                    TextButton(onClick = {
                                        context.startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                                            Uri.fromParts("package", context.packageName, null)))
                                    }) { Text(strings.getString(R.string.allow_the_camera)) }
                                }
                                AnimatedVisibility(pasting) {
                                    Column {
                                        Spacer(Modifier.height(12.dp))
                                        OutlinedTextField(value = link, onValueChange = { link = it }, singleLine = true,
                                            label = { Text(strings.getString(R.string.pairing_link)) },
                                            textStyle = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
                                            modifier = Modifier.fillMaxWidth())
                                    }
                                }
                                Spacer(Modifier.height(12.dp))
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    TextButton(onClick = {
                                        if (!pasting) {
                                            pasting = true
                                            clipboard.getText()?.text?.takeIf { it.startsWith("equity-node://") }?.let { link = it }
                                        } else pasting = false
                                    }) {
                                        Icon(if (pasting) Icons.Outlined.QrCodeScanner else Icons.Outlined.ContentPaste,
                                            contentDescription = null, modifier = Modifier.size(18.dp))
                                        Spacer(Modifier.width(6.dp))
                                        Text(strings.getString(if (pasting) R.string.scan_instead else R.string.paste_a_link))
                                    }
                                    Spacer(Modifier.weight(1f))
                                    if (pasting) GradientButton(onClick = { pair(link) }, enabled = link.startsWith("equity-node://"), compact = true) {
                                        Text(strings.getString(R.string.pair), style = MaterialTheme.typography.labelLarge)
                                    }
                                }
                            }
                            is PairingStep.Confirm -> Column {
                                Text(strings.getString(R.string.pair_with_1_s, current.name.ifEmpty { strings.getString(R.string.device) }),
                                    style = MaterialTheme.typography.titleMedium)
                                Spacer(Modifier.height(6.dp))
                                Text(strings.getString(R.string.pair_link_confirmation), style = MaterialTheme.typography.bodySmall,
                                    color = colors.onSurfaceVariant)
                                Spacer(Modifier.height(14.dp))
                                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End)) {
                                    TextButton(onClick = onDismiss) { Text(strings.getString(R.string.cancel)) }
                                    GradientButton(onClick = { pair(current.uri) }, compact = true) {
                                        Text(strings.getString(R.string.pair), style = MaterialTheme.typography.labelLarge)
                                    }
                                }
                            }
                            is PairingStep.Pairing -> Row(verticalAlignment = Alignment.CenterVertically) {
                                CircularProgressIndicator(Modifier.size(22.dp), strokeWidth = 2.5.dp)
                                Spacer(Modifier.width(14.dp))
                                Column {
                                    Text(strings.getString(R.string.pairing_with_1_s, current.name), style = MaterialTheme.typography.titleSmall)
                                    Text(strings.getString(R.string.pairing_explanation), style = MaterialTheme.typography.bodySmall,
                                        color = colors.onSurfaceVariant)
                                }
                            }
                            is PairingStep.Paired -> Row(verticalAlignment = Alignment.CenterVertically) {
                                Icon(Icons.Outlined.CheckCircle, contentDescription = null, tint = Teal, modifier = Modifier.size(28.dp))
                                Spacer(Modifier.width(12.dp))
                                Column {
                                    Text(strings.getString(R.string.value_1_s_is_linked, current.device.name), style = MaterialTheme.typography.titleSmall)
                                    Text(strings.getString(R.string.paired_explanation), style = MaterialTheme.typography.bodySmall,
                                        color = colors.onSurfaceVariant)
                                }
                            }
                            is PairingStep.Failed -> Column {
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    Icon(Icons.Outlined.ErrorOutline, contentDescription = null, tint = colors.error, modifier = Modifier.size(24.dp))
                                    Spacer(Modifier.width(10.dp))
                                    Text(strings.getString(R.string.pairing_failed), style = MaterialTheme.typography.titleSmall)
                                }
                                Spacer(Modifier.height(6.dp))
                                Text(current.message, style = MaterialTheme.typography.bodySmall, color = colors.onSurfaceVariant)
                                Spacer(Modifier.height(12.dp))
                                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
                                    GradientButton(onClick = { step = PairingStep.Scanning }, compact = true) {
                                        Text(strings.getString(R.string.try_again), style = MaterialTheme.typography.labelLarge)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/** A darkened frame with a rounded window and gradient corners where the code goes. */
@Composable
private fun Viewfinder(modifier: Modifier) {
    val transition = rememberInfiniteTransition(label = "viewfinder")
    val breathe by transition.animateFloat(0.96f, 1.02f, infiniteRepeatable(tween(1400), RepeatMode.Reverse), label = "breathe")
    BoxWithConstraints(modifier) {
        Canvas(Modifier.fillMaxSize().graphicsLayer { compositingStrategy = CompositingStrategy.Offscreen }) {
            val side = size.minDimension * 0.68f * breathe
            val topLeft = Offset((size.width - side) / 2, (size.height - side) / 2.4f)
            val radius = CornerRadius(34.dp.toPx())
            drawRect(Color.Black.copy(alpha = 0.55f))
            drawRoundRect(Color.Transparent, topLeft, Size(side, side), radius, blendMode = BlendMode.Clear)
            val arm = side * 0.16f
            val stroke = Stroke(4.dp.toPx(), cap = StrokeCap.Round)
            val corners = listOf(
                topLeft to Offset(1f, 1f), Offset(topLeft.x + side, topLeft.y) to Offset(-1f, 1f),
                Offset(topLeft.x, topLeft.y + side) to Offset(1f, -1f), Offset(topLeft.x + side, topLeft.y + side) to Offset(-1f, -1f),
            )
            for ((corner, direction) in corners) {
                val brush = androidx.compose.ui.graphics.Brush.linearGradient(listOf(Teal, Violet), corner,
                    Offset(corner.x + direction.x * arm, corner.y + direction.y * arm))
                drawLine(brush, corner, Offset(corner.x + direction.x * arm, corner.y), stroke.width, StrokeCap.Round)
                drawLine(brush, corner, Offset(corner.x, corner.y + direction.y * arm), stroke.width, StrokeCap.Round)
            }
        }
    }
}
