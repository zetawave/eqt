package org.equity.app.ui

import android.annotation.SuppressLint
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.google.zxing.BarcodeFormat
import com.google.zxing.BinaryBitmap
import com.google.zxing.DecodeHintType
import com.google.zxing.EncodeHintType
import com.google.zxing.MultiFormatReader
import com.google.zxing.NotFoundException
import com.google.zxing.PlanarYUVLuminanceSource
import com.google.zxing.common.HybridBinarizer
import com.google.zxing.qrcode.QRCodeWriter
import com.google.zxing.qrcode.decoder.ErrorCorrectionLevel
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/** A QR code drawn as dark square modules on a white card, the contrast every camera reads first time. */
@Composable
fun QrCode(content: String, modifier: Modifier = Modifier) {
    val modules = remember(content) {
        QRCodeWriter().encode(content, BarcodeFormat.QR_CODE, 0, 0,
            mapOf(EncodeHintType.ERROR_CORRECTION to ErrorCorrectionLevel.M, EncodeHintType.MARGIN to 0))
    }
    Box(modifier.aspectRatio(1f).clip(RoundedCornerShape(22.dp)).background(Color.White).padding(18.dp)) {
        Canvas(Modifier.fillMaxSize()) {
            val count = modules.width
            val cell = size.minDimension / count
            // One path for all modules; a hairline of overlap keeps neighbours from showing seams.
            val path = Path()
            for (y in 0 until count) for (x in 0 until count) {
                if (modules[x, y]) path.addRect(androidx.compose.ui.geometry.Rect(Offset(x * cell, y * cell), Size(cell + 0.6f, cell + 0.6f)))
            }
            drawPath(path, Color(0xFF0E1014))
        }
    }
}

/**
 * The rear camera's preview, decoding QR codes from the luminance plane of every frame (also inverted ones, as a
 * terminal with a light theme prints). [onCode] receives the first code [accept] admits, once.
 */
@SuppressLint("UnsafeOptInUsageError")
@Composable
fun QrScanner(torch: Boolean, accept: (String) -> Boolean, onCode: (String) -> Unit, modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val owner = LocalLifecycleOwner.current
    val latestAccept by rememberUpdatedState(accept)
    val latestOnCode by rememberUpdatedState(onCode)
    val preview = remember { PreviewView(context).apply { scaleType = PreviewView.ScaleType.FILL_CENTER } }
    val done = remember { AtomicBoolean(false) }
    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }
    val camera = remember { arrayOfNulls<androidx.camera.core.Camera>(1) }
    DisposableEffect(owner) {
        val future = ProcessCameraProvider.getInstance(context)
        val reader = MultiFormatReader().apply {
            setHints(mapOf(DecodeHintType.POSSIBLE_FORMATS to listOf(BarcodeFormat.QR_CODE),
                DecodeHintType.TRY_HARDER to true, DecodeHintType.ALSO_INVERTED to true))
        }
        future.addListener({
            val provider = future.get()
            val previewUse = Preview.Builder().build().also { it.setSurfaceProvider(preview.surfaceProvider) }
            val analysis = ImageAnalysis.Builder().setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build()
            analysis.setAnalyzer(analysisExecutor) { image ->
                try {
                    if (done.get()) return@setAnalyzer
                    val plane = image.planes[0]
                    val buffer = plane.buffer
                    val data = ByteArray(buffer.remaining()).also { buffer.get(it) }
                    val source = PlanarYUVLuminanceSource(data, plane.rowStride, image.height, 0, 0, image.width, image.height, false)
                    val text = reader.decodeWithState(BinaryBitmap(HybridBinarizer(source))).text
                    if (latestAccept(text) && done.compareAndSet(false, true)) {
                        ContextCompat.getMainExecutor(context).execute { latestOnCode(text) }
                    }
                } catch (_: NotFoundException) {
                } catch (_: Exception) {
                } finally {
                    reader.reset()
                    image.close()
                }
            }
            runCatching {
                provider.unbindAll()
                camera[0] = provider.bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA, previewUse, analysis)
            }
        }, ContextCompat.getMainExecutor(context))
        onDispose {
            runCatching { future.get().unbindAll() }
            analysisExecutor.shutdown()
        }
    }
    DisposableEffect(torch) {
        camera[0]?.cameraControl?.enableTorch(torch)
        onDispose { }
    }
    AndroidView(factory = { preview }, modifier = modifier)
}
