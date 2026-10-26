# Linked devices: one model across the owner's phones and computers

Status (2026-10-26): implemented end to end for Qwen3.8-Flash-Next (`qwen4exp`). Exact on one machine
(bitwise checks below); device-to-device speed is not yet measured. Decision record: D042.

## What runs where

A model is split into contiguous **layer windows**. The coordinator (the phone the owner chats on) runs layers
`[0, a)`: the token embedding and the PLE n-gram layer, whose token history lives in this device's KV cells. Each
linked device runs the next window. The device with the last window also computes the output head and samples. Per
batch, only these cross the network:

| Direction | Content | Size per token (Flash-Next) |
|---|---|---|
| coordinator → node | token IDs, positions; the hyper-connection residual streams (4 × 2,560 F32) | 4 B + 40 KiB |
| node → next node | the streams after its window | 40 KiB |
| last node → coordinator | the sampled token (and, for diagnostics, the logits' SHA-256) | ~100 B |

Message text never leaves the coordinator, but intermediate states can reveal it. Every link is therefore
encrypted (below). Each device loads only its own window: tensors outside it are not created (patch 0008), and its
caches and recurrent states cover only its layers. Weights stay on the device that reads them; nothing is uploaded.

### Exactness

On one machine the split is **bit for bit** the whole model. Each layer runs the same kernels on the same batch
rows. Logits are produced only at the last window, which marks the same output rows as a single-device run.
`eqt-cluster-check` compares every pre-sampling logit vector (SHA-256) and the token IDs against the whole model on
the `qwen4exp` fixture. 12 cases pass: three splits (the PLE layer in the first or a middle window, one-layer
windows, an attention-only window); resident and streamed, with prefetch, speculative pool, two-layer lookahead and
read priority; prefix reuse across a conversation; recovery after a cancellation; and seeded sampling. The networked
path (`eqt-node` + `eqt-bench`, TCP and encryption) gives the same 24 tokens and 24 logit hashes.

Across different devices, kernels differ: the Exynos 2400 picks `armv9.2`, the Exynos 9820 `armv8.2`, a PC AVX2.
Results then differ by floating-point rounding, as between any two builds. The native router and sampling are
unchanged; no expert, layer or precision is dropped. Token agreement against a single device is reported per run,
never assumed.

## Link, pairing and security

Transport is TCP on any interface the devices share. Each node lists all its addresses in its offer:

- **Wi-Fi.**
- **USB tethering** (`rndis`/`usb`/`ncm` interfaces).
- **`adb reverse`** for a phone connected to a computer: `eqt-node --adb-reverse` adds `127.0.0.1`, which the phone
  reaches through its USB cable.

The coordinator measures the round trip on each address and keeps the fastest. Nodes accept only loopback, RFC 1918,
link-local and CGNAT addresses (USB tethering uses them). They never list mobile-data, VPN or virtual interfaces.

**Pairing.** A node shows an offer as a QR code (`equity-node://pair?v=1&n=…&k=…&s=…&e=…`):

- its name;
- its X25519 public key;
- a one-time 256-bit secret;
- its addresses.

The coordinator that scans it proves the secret. Both then keep the other's public key and a pairing key; the node
replaces the secret, so a photographed code is useless after one use. Later sessions need no secret.

**Handshake** (`native/cluster.h`). It runs in three messages, with the static keys pinned and fresh ephemeral keys
every session:

```
K = BLAKE2b(key = pairing secret | pairing key,
            "equity-cluster/1" | H(transcript) | DH(eC, eN) | DH(eC, sN) | DH(sC, eN))
```

- `DH(eC, sN)` needs the node's static secret, so the node's MAC proves the node.
- `DH(sC, eN)` needs the coordinator's static secret, so the coordinator's MAC proves the coordinator.
- MACs are compared in constant time, and all-zero Diffie-Hellman results are refused.

Each direction then uses a Monocypher XChaCha20-Poly1305 stream, whose key ratchets after every message. The frame
length is authenticated as associated data. Frames are capped at 96 MiB and refused unread above it.

## Robustness

- **Lifetime.** A node serves one coordinator at a time; others are told it is busy. Native lifetime calls are
  serialized. A cancellation reaches the node immediately: its reader thread cancels the engine while the session
  thread evaluates.
- **State.** Each request starts with `begin(reused)`. Every stage must hold exactly the coordinator's reused
  prefix; otherwise all of them clear their state and the prefix is rebuilt. A cancelled or failed request leaves the
  states invalid, and the next request rebuilds them.
- **Disconnects.** After a disconnect, a node keeps its window loaded for 10 minutes. A reconnecting coordinator that
  asks for the same model, window, context and batch gets it back immediately, with its state. A link that dropped is
  reconnected once, in `begin` or `forward`. The request continues only if the node's kept state ends exactly at that
  batch.
- **Load failure.** If a node fails to load or cannot be reached at load time, the app loads the model on the
  coordinator alone and says so.

## Planning and "does it help?"

`Cluster.plan` (app) splits the layers.

- **First split.** Before any measurement, each device gets layers in proportion to the memory it has left for its
  expert cache, after shared weights, compute buffers, KV state, a prompt batch's working set and a reserve. Every
  device then keeps a similar share of its layers' experts in memory.
- **Order.** The coordinator keeps at least the first two layers. The linked device with the most memory takes the
  last window and the output head (about 0.6 GiB of weights read every token).
- **Measurement.** After every answer, each node's share of each token is recorded: its evaluation plus the link.
  The same answer gives the coordinator's own time per layer.
- **Verdict.** A node "helps" when its layers would cost more on the coordinator than they cost there, link
  included. This estimate is conservative: with more layers the coordinator would also spread its expert cache
  thinner.
- **Later splits.** Once every member is measured, layers follow measured speed. A device measured slower per layer
  than the coordinator gets no layers, and the Devices screen says why.

## Android behaviour that matters

- **Background network.** Android 15+ and Samsung's Freecess block the network of an app's user when the app is in
  the background without a foreground service. Measured on 2026-10-26: `run-as` tools (same uid) could not connect
  (Galaxy S24+, Android 16); a node on the Galaxy S10 dropped even loopback connections once its screen turned off
  with Equity on top. In the app, the node is a `connectedDevice` foreground service with a partial wake lock and a
  low-latency Wi-Fi lock. The coordinator's loads and answers already run under `InferenceService`. CLI tests bring
  Equity to the foreground first (`tools/cluster_device.py`).
- **No double load.** A phone that shares cannot load a model for itself at the same time; starting to share
  unloads the local model after a confirmation.

## Tools

- `eqt-node --model M.gguf [--sha256 H] [--pack P] [--state DIR] [--name N] [--port 47823] [--adb-reverse]`. Serves
  windows, prints the pairing QR in the terminal, and with `--uri-file` writes the offer for scripts.
- `eqt-bench` with a request `cluster` section:
  `{"state", "name", "model_sha256", "stages": [{"pair_uri" | "node_id", "window": [b, e]}], "node_options"}`.
- `eqt-cluster-check MODEL REQUEST RESULT`: the in-process exactness gate above.
- `tools/cluster_device.py`. Runs coordinator and phone nodes through `run-as`, and optionally a PC node by its
  offer file.

## Not done

- **Prompt pipelining.** Batches traverse the windows one after another; stages do not overlap different chunks.
- **Only plain text decoding in a cluster.** No MTP, prompt lookup, saved sessions, steering or images.
- **A PC node runs on its CPU.** There is no CUDA path for `qwen4exp` yet.
- **No rediscovery.** When an address changes, the device is found again only by scanning a new code.
- **Device-to-device speed is unmeasured.** No energy measurement either.
