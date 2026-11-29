# Helpers for queueing, watching and downloading Kaggle kernels from this laptop.
# Load them (works even where running .ps1 files is blocked):
#   . ([ScriptBlock]::Create((Get-Content -Raw "D:\Major Project (Plant Dieases)\kaggle\kaggle_tools.ps1")))
# Only Kaggle's own KernelWorkerStatus values count as a kernel state. Network or API errors
# return UNKNOWN and are simply retried, so a Wi-Fi dropout cannot end a watch early.

function Log([string]$m) { [Console]::WriteLine("$(Get-Date -Format HH:mm) $m") }

function Get-KStatus([string]$id) {
    $o = (python -m kaggle kernels status $id 2>&1) -join " "
    if ($o -cmatch 'KernelWorkerStatus\.(\w+)') { return $Matches[1] }
    if ($o -match 'Permission|not found|404') { return "NOT_PUSHED" }
    return "UNKNOWN"
}

# Wait until the kernel reaches COMPLETE / ERROR / CANCEL_ACKNOWLEDGED; returns that state.
function Wait-Kernel([string]$id, [double]$maxHours = 14) {
    $end = (Get-Date).AddHours($maxHours)
    $last = ""
    while ((Get-Date) -lt $end) {
        $s = Get-KStatus $id
        if ($s -ne $last) { Log "$id -> $s"; $last = $s }
        if ($s -in "COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED") { return $s }
        Start-Sleep -Seconds 300
    }
    Log "${id}: gave up waiting after $maxHours h"
    return "TIMEOUT"
}

# Download a finished kernel's output; retries after network errors.
function Save-KernelOutput([string]$id, [string]$out) {
    New-Item -ItemType Directory -Force $out | Out-Null
    for ($i = 0; $i -lt 6; $i++) {
        python -m kaggle kernels output $id -p $out 2>&1 | Out-Null
        $n = (Get-ChildItem $out -Recurse -File -ErrorAction SilentlyContinue).Count
        if ($n -gt 0) { Log "downloaded $n files of $id to $out"; return $true }
        Start-Sleep -Seconds 120
    }
    Log "DOWNLOAD FAILED for $id"
    return $false
}

# Push a kernel folder, retrying every 5 min while GPU slots are full or the network is down.
function Push-WhenFree([string]$folder, [double]$maxHours = 12) {
    $end = (Get-Date).AddHours($maxHours)
    $last = ""
    while ((Get-Date) -lt $end) {
        $r = (python -m kaggle kernels push -p $folder 2>&1 | Select-String -NotMatch "KGAT") -join " "
        if ($r -match "successfully pushed") { Log "pushed $folder"; return $true }
        $why = if ($r -match "Maximum batch GPU session") { "GPU slots full" }
               elseif ($r -match "resolve|Connection|timed out") { "network error" }
               else { $r.Substring(0, [Math]::Min(150, $r.Length)) }
        if ($why -ne $last) { Log "not pushed yet ($folder): $why"; $last = $why }
        Start-Sleep -Seconds 300
    }
    Log "gave up pushing $folder after $maxHours h"
    return $false
}
