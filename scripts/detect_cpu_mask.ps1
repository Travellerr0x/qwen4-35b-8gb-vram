<#
.SYNOPSIS
    Auto-detect physical Performance-core CPU affinity mask for llama.cpp on Windows.
.DESCRIPTION
    Queries Win32 GetLogicalProcessorInformationEx (RelationProcessorCore) to identify
    all physical CPU cores and their EfficiencyClass (distinguishing Intel P-cores vs
    E-cores, and handling uniform AMD Ryzen / classic Intel CPUs cleanly).
    Outputs one logical thread per physical P-core while leaving Core 0 free for
    Windows WDDM / NVIDIA driver DPCs and GPU command dispatch.

    Output format (two lines for easy batch/PowerShell parsing):
      CPU_THREADS=<count>
      CPU_MASK=0x<hex>
#>
[CmdletBinding()]
param(
    [switch]$IncludeCore0,
    [int]$MaxThreads = 0,
    [switch]$VerboseInfo
)

$code = @"
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

public static class CpuTopoDetector {
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool GetLogicalProcessorInformationEx(
        int RelationshipType, IntPtr Buffer, ref uint ReturnedLength);

    public struct CoreInfo {
        public int Index;
        public byte EfficiencyClass;
        public ulong Mask;
        public int FirstLogicalCpu;
    }

    public static List<CoreInfo> GetCores() {
        uint len = 0;
        GetLogicalProcessorInformationEx(0, IntPtr.Zero, ref len);
        IntPtr buf = Marshal.AllocHGlobal((int)len);
        var cores = new List<CoreInfo>();
        try {
            if (!GetLogicalProcessorInformationEx(0, buf, ref len))
                return cores;
            int offset = 0;
            int idx = 0;
            while (offset < len) {
                int rel = Marshal.ReadInt32(buf, offset);
                int size = Marshal.ReadInt32(buf, offset + 4);
                if (rel == 0) { // RelationProcessorCore
                    byte effClass = Marshal.ReadByte(buf, offset + 9);
                    ushort groupCount = (ushort)Marshal.ReadInt16(buf, offset + 30);
                    // GroupMask starts at offset + 32 (KAFFINITY is 8 bytes on x64)
                    ulong mask = (ulong)Marshal.ReadInt64(buf, offset + 32);
                    int firstCpu = -1;
                    for (int b = 0; b < 64; b++) {
                        if (((mask >> b) & 1UL) != 0) { firstCpu = b; break; }
                    }
                    if (firstCpu >= 0) {
                        cores.Add(new CoreInfo {
                            Index = idx++,
                            EfficiencyClass = effClass,
                            Mask = mask,
                            FirstLogicalCpu = firstCpu
                        });
                    }
                }
                offset += size;
            }
        } finally {
            Marshal.FreeHGlobal(buf);
        }
        return cores;
    }
}
"@

Add-Type -TypeDefinition $code -Language CSharp -ErrorAction Stop
$cores = [CpuTopoDetector]::GetCores()

if ($cores.Count -eq 0) {
    $fallbackThreads = [Math]::Max(1, [Environment]::ProcessorCount / 2 - 1)
    Write-Output "CPU_THREADS=$fallbackThreads"
    Write-Output "CPU_MASK=0x0"
    exit 0
}

# Highest EfficiencyClass corresponds to Performance cores (P-cores) on hybrid CPUs;
# on uniform CPUs (e.g., AMD Ryzen, older Intel), all cores share EfficiencyClass = 0.
$maxEff = ($cores | Measure-Object -Property EfficiencyClass -Maximum).Maximum
$pCores = @($cores | Where-Object { $_.EfficiencyClass -eq $maxEff } | Sort-Object FirstLogicalCpu)

# Exclude Core 0 (logical CPU 0) to prevent spin-wait contention with Windows WDDM / CUDA DPCs
if (-not $IncludeCore0 -and $pCores.Count -gt 1) {
    $selected = @($pCores | Where-Object { $_.FirstLogicalCpu -ne 0 })
} else {
    $selected = $pCores
}

if ($MaxThreads -gt 0 -and $selected.Count -gt $MaxThreads) {
    $selected = @($selected | Select-Object -First $MaxThreads)
}

[uint64]$affinityMask = 0
foreach ($c in $selected) {
    $affinityMask = $affinityMask -bor ([uint64]1 -shl $c.FirstLogicalCpu)
}

if ($VerboseInfo) {
    Write-Host ("Detected {0} physical cores ({1} P-cores, max EfficiencyClass={2}); selected {3} threads (mask 0x{4:X})" -f `
        $cores.Count, $pCores.Count, $maxEff, $selected.Count, $affinityMask)
}

Write-Output ("CPU_THREADS={0}" -f $selected.Count)
Write-Output ("CPU_MASK=0x{0:X}" -f $affinityMask)
