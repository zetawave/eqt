$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$lock = Get-Content "$root/dependencies.json" -Raw | ConvertFrom-Json
$dest = "$root/third_party/llama.cpp"
if (!(Test-Path "$dest/.git")) {
    git init $dest
    if ($LASTEXITCODE) { throw 'git init failed' }
    git -C $dest remote add origin $lock.llama_cpp.url
    git -C $dest fetch --depth 1 origin $lock.llama_cpp.revision
    if ($LASTEXITCODE) { throw 'Dependency fetch failed' }
    git -C $dest checkout --detach FETCH_HEAD
}
$actual = git -C $dest rev-parse HEAD
if ($actual -ne $lock.llama_cpp.revision) { throw 'Dependency revision mismatch; preserve local work and resolve manually.' }
$patches = @($lock.llama_cpp.patches | ForEach-Object {
    $path = Join-Path $root $_.file
    if ((Get-FileHash $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $_.sha256) { throw "Patch hash mismatch: $($_.file)" }
    $path
})
if (!(git -C $dest status --porcelain)) {
    foreach ($patch in $patches) {
        git -C $dest apply $patch
        if ($LASTEXITCODE) { throw "Cannot apply $patch" }
    }
}
# The working tree must equal the pinned revision plus exactly the recorded patches, applied in order. They are
# applied to a temporary index (later patches may change files earlier ones changed); the tree it describes is
# then compared with the working tree.
$index = Join-Path ([IO.Path]::GetTempPath()) "eqt-llama-index-$PID"
$env:GIT_INDEX_FILE = $index
try {
    git -C $dest read-tree HEAD
    if ($LASTEXITCODE) { throw 'Cannot read the pinned tree' }
    foreach ($patch in $patches) {
        git -c core.safecrlf=false -C $dest apply --cached $patch
        if ($LASTEXITCODE) { throw "Recorded patches do not apply in order: $patch" }
    }
    $expected_tree = git -C $dest write-tree
} finally {
    Remove-Item Env:GIT_INDEX_FILE
    Remove-Item $index -ErrorAction SilentlyContinue
}
# core.safecrlf: line-ending notices on stderr are not differences.
$mismatch = @(git -c core.safecrlf=false -C $dest diff --name-only $expected_tree)
if ($mismatch) { throw "Dependency differs from revision + recorded patches ($($mismatch -join '; ')); record or revert changes explicitly." }
if (git -C $dest ls-files --others --exclude-standard) { throw 'Dependency has untracked files.' }
Write-Output "llama.cpp $actual + $($patches.Count) patch(es)"

# Source dependencies at pinned revisions: headers of the GPU mode (GGML's Vulkan backend), and the cluster's
# encryption (Monocypher) and terminal pairing code (QR Code generator).
foreach ($name in 'vulkan_headers', 'spirv_headers', 'monocypher', 'qrcodegen') {
    $pin = $lock.$name
    $path = Join-Path $root $pin.path
    if (!(Test-Path "$path/.git")) {
        git init $path
        if ($LASTEXITCODE) { throw 'git init failed' }
        git -C $path remote add origin $pin.url
        git -C $path fetch --depth 1 origin $pin.revision
        if ($LASTEXITCODE) { throw "Dependency fetch failed: $name" }
        git -C $path checkout --detach FETCH_HEAD
    }
    if ((git -C $path rev-parse HEAD) -ne $pin.revision) { throw "Dependency revision mismatch: $name" }
    if (git -C $path status --porcelain) { throw "Dependency has local changes: $name" }
    Write-Output "$name $($pin.revision)"
}
