package org.equity.app

fun interface ByteSink { fun onBytes(bytes: ByteArray) }

class ContextOverflowException(val promptTokens: Int, val outputTokens: Int, val contextTokens: Int) :
    IllegalStateException("Prompt plus output exceeds context: the message needs $promptTokens input tokens and $outputTokens output tokens, " +
        "but the loaded context holds $contextTokens. Increase the context or use a smaller attachment.")

/** An expert-pack operation stopped by [NativeBridge.packCancel]; what it recorded stays and it can be resumed. */
class PackCancelledException(message: String) : RuntimeException(message)

object NativeBridge {
    init { System.loadLibrary("eqt_jni") }
    external fun prepare()
    external fun cancel()
    external fun unload()
    external fun inspectSteering(path: ByteArray, metadata: ByteArray): ByteArray
    external fun load(path: ByteArray, options: ByteArray, callback: ByteSink): ByteArray
    external fun generate(request: ByteArray, callback: ByteSink): ByteArray

    // This phone as a cluster node (native/cluster.h): one coordinator at a time; events arrive as JSON.
    external fun nodeStart(config: ByteArray, events: ByteSink): ByteArray
    external fun nodeStop()
    external fun nodeOffer(): ByteArray?
    external fun nodeStatus(): ByteArray
    external fun nodeForget(id: ByteArray)

    // Coordinator: pairing from a scanned offer, reachability of a paired node, a layer window's memory. Blocking.
    external fun clusterPair(state: ByteArray, name: ByteArray, uri: ByteArray): ByteArray
    external fun clusterProbe(state: ByteArray, name: ByteArray, peer: ByteArray): ByteArray
    external fun windowFootprint(path: ByteArray, begin: Int, end: Int): ByteArray

    // Expert packs (native/pack_ops.h): one operation at a time, blocking; packCancel is safe from any thread.
    external fun packRun(operation: ByteArray, model: ByteArray, pack: ByteArray, progress: ByteSink): ByteArray
    external fun packCancel()
    external fun packStatus(model: ByteArray, pack: ByteArray): ByteArray
}
