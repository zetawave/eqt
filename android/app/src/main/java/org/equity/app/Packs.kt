package org.equity.app

import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.content.pm.ServiceInfo
import android.os.Build
import androidx.core.app.NotificationCompat
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.ForegroundInfo
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkInfo
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map
import org.json.JSONObject
import java.io.File
import java.util.Collections

/**
 * Expert packs for downloaded streamed models (native/pack_ops.h, D032): the routed experts are moved, layer by
 * layer and checked, from the model file into a pack beside it where each expert is one contiguous read. Answers
 * are the same; the model file keeps its size but its expert blocks are released, so the move needs only about one
 * layer of free space. An interrupted move resumes, and "restore" writes the experts back into the original file.
 */
object Packs {
    const val KEY_ID = "id"
    const val KEY_OPERATION = "operation"
    const val KEY_DONE = "done"
    const val KEY_TOTAL = "total"
    const val KEY_LAYERS_DONE = "layers_done"
    const val KEY_LAYERS = "layers"
    const val KEY_ERROR = "error"
    const val MOVE = "move"
    const val RESTORE = "unpack"

    enum class State { NONE, MOVING, UNPACKING, PACKED, COPIED, FOREIGN }

    data class Status(val state: State, val layers: Int, val layersDone: Int, val packBytes: Long, val modelBytes: Long)

    /** Models whose operation is running in this process: loads of them wait until it ends. */
    private val active: MutableSet<String> = Collections.synchronizedSet(mutableSetOf())

    fun supported(model: CatalogModel) = model.streamed

    fun file(context: Context, model: CatalogModel) =
        File(ModelFiles.final(context, model.artifact).path.removeSuffix(".gguf") + ".eqtpack")

    fun workName(id: String) = "pack-$id"

    fun isActive(id: String?) = id != null && id in active

    /** True when a move or restore stopped part way: the model cannot load until it is resumed or restored. */
    fun interrupted(context: Context, model: CatalogModel): Boolean {
        val pack = file(context, model).path
        return File("$pack.move").exists() || File("$pack.unpack").exists()
    }

    /** Reads the model's header and the state files; blocking (call off the main thread). Null if unreadable. */
    fun status(context: Context, model: CatalogModel): Status? = runCatching {
        val json = JSONObject(NativeBridge.packStatus(ModelFiles.final(context, model.artifact).path.toByteArray(),
            file(context, model).path.toByteArray()).decodeToString())
        Status(State.valueOf(json.getString("state").uppercase()), json.getInt("layers"), json.getInt("layers_done"),
            json.getLong("pack_bytes"), json.getLong("model_bytes"))
    }.getOrNull()

    fun start(context: Context, model: CatalogModel, operation: String) {
        val request = OneTimeWorkRequestBuilder<PackWorker>()
            .setInputData(workDataOf(KEY_ID to model.id, KEY_OPERATION to operation))
            .addTag("model-pack")
            .build()
        WorkManager.getInstance(context).enqueueUniqueWork(workName(model.id), ExistingWorkPolicy.KEEP, request)
    }

    /** Stops the operation at its next chunk; what was recorded stays, and the operation can be resumed. */
    fun cancel(context: Context, model: CatalogModel) {
        WorkManager.getInstance(context).cancelUniqueWork(workName(model.id))
    }

    fun observe(context: Context, model: CatalogModel): Flow<WorkInfo?> =
        WorkManager.getInstance(context).getWorkInfosForUniqueWorkFlow(workName(model.id)).map { it.firstOrNull() }

    internal fun begin(id: String) = active.add(id)
    internal fun end(id: String) = active.remove(id)
}

/** Runs one expert-pack operation as a data-sync foreground job; it resumes where it stopped if run again. */
class PackWorker(context: Context, params: WorkerParameters) : CoroutineWorker(context, params) {
    override suspend fun doWork(): Result {
        val app = applicationContext
        val model = Catalog.byId(inputData.getString(Packs.KEY_ID))
            ?: return failure(app.getString(R.string.unknown_file))
        val operation = inputData.getString(Packs.KEY_OPERATION) ?: Packs.MOVE
        if (!Packs.supported(model) || !ModelFiles.installed(app, model.artifact)) {
            return failure(app.getString(R.string.value_1_s_is_not_downloaded, model.name))
        }
        // A shared phone serves this file to linked devices, which must not read it while its blocks move.
        if (NodeMode.state.value.running) return failure(app.getString(R.string.pack_stop_sharing_first))
        Packs.begin(model.id)
        try {
            EngineController.release(model.id)
            runCatching { setForeground(foregroundInfo(model, operation, 0, 0)) }
            val path = ModelFiles.final(app, model.artifact).path
            val pack = Packs.file(app, model).path
            coroutineScope {
                val run = async(Dispatchers.IO) {
                    NativeBridge.packRun(operation.toByteArray(), path.toByteArray(), pack.toByteArray(), ByteSink { bytes ->
                        val progress = JSONObject(bytes.decodeToString())
                        val done = progress.getLong("done")
                        val total = progress.getLong("total")
                        setProgressAsync(workDataOf(Packs.KEY_OPERATION to operation, Packs.KEY_DONE to done,
                            Packs.KEY_TOTAL to total, Packs.KEY_LAYERS_DONE to progress.getInt("layers_done"),
                            Packs.KEY_LAYERS to progress.getInt("layers")))
                        runCatching { setForegroundAsync(foregroundInfo(model, operation, done, total)) }
                    })
                }
                try {
                    run.await()
                } catch (error: CancellationException) {
                    // The worker was stopped: the native operation stops at its next chunk, then this rethrows.
                    NativeBridge.packCancel()
                    throw error
                }
            }
            return Result.success()
        } catch (error: CancellationException) {
            throw error
        } catch (error: PackCancelledException) {
            return failure(app.getString(R.string.pack_paused))
        } catch (error: Exception) {
            return failure(error.message ?: error.javaClass.simpleName)
        } finally {
            Packs.end(model.id)
        }
    }

    private fun failure(message: String) = Result.failure(workDataOf(Packs.KEY_ERROR to message))

    private fun foregroundInfo(model: CatalogModel, operation: String, done: Long, total: Long): ForegroundInfo {
        val app = applicationContext
        val manager = app.getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(NotificationChannel(CHANNEL, app.getString(R.string.model_storage), NotificationManager.IMPORTANCE_LOW))
        val percent = if (total > 0) (done * 100 / total).toInt() else 0
        val notification = NotificationCompat.Builder(app, CHANNEL)
            .setSmallIcon(R.drawable.ic_notification)
            .setContentTitle(app.getString(if (operation == Packs.RESTORE) R.string.pack_restoring_1_s else R.string.pack_optimizing_1_s, model.name))
            .setContentText(if (total > 0) app.getString(R.string.value_1_d_percent, percent) else app.getString(R.string.starting))
            .setProgress(100, percent, total <= 0)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .addAction(0, app.getString(R.string.pause), WorkManager.getInstance(app).createCancelPendingIntent(id))
            .build()
        val notificationId = NOTIFICATION_BASE + Catalog.models.indexOf(model)
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            ForegroundInfo(notificationId, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            ForegroundInfo(notificationId, notification)
        }
    }

    private companion object {
        const val CHANNEL = "model-storage"
        const val NOTIFICATION_BASE = 4300
    }
}
