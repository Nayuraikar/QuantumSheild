#!/usr/bin/env bash
set -u

echo "Operating system: $(uname -srm)"
for tool in cmake cc gcc clang nvcc mpicc mpirun nvidia-smi; do
    if command -v "$tool" >/dev/null 2>&1; then
        case "$tool" in
            nvidia-smi)
                echo "NVIDIA devices:"
                "$tool" --query-gpu=name,uuid --format=csv,noheader 2>&1 || true
                ;;
            mpicc|mpirun|nvcc|cmake|cc|gcc|clang)
                echo "$tool: $(command -v "$tool")"
                "$tool" --version 2>&1 | sed -n '1p' || true
                ;;
        esac
    else
        echo "$tool: not found"
    fi
done

if [ "$(uname -s)" = Darwin ]; then
    cpu_model="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || sysctl -n hw.model 2>/dev/null || true)"
    logical_cores="$(sysctl -n hw.logicalcpu 2>/dev/null || true)"
    if [ -n "$cpu_model" ]; then echo "CPU model: $cpu_model"; else echo "CPU model: unavailable"; fi
    if [ -n "$logical_cores" ]; then echo "Logical CPUs: $logical_cores"; else echo "Logical CPUs: unavailable"; fi
elif command -v lscpu >/dev/null 2>&1; then
    cpu_model="$(lscpu | awk -F: '/^Model name:/ {gsub(/^[ \t]+|[ \t]+$/, "", $2); print $2; exit}')"
    logical_cores="$(lscpu | awk -F: '/^CPU\(s\):/ {gsub(/^[ \t]+|[ \t]+$/, "", $2); print $2; exit}')"
    if [ -n "$cpu_model" ]; then echo "CPU model: $cpu_model"; else echo "CPU model: unavailable"; fi
    if [ -n "$logical_cores" ]; then echo "Logical CPUs: $logical_cores"; else echo "Logical CPUs: unavailable"; fi
elif [ -r /proc/cpuinfo ]; then
    awk -F: '/^model name[ \t]*:/ {gsub(/^[ \t]+|[ \t]+$/, "", $2); print "CPU model: " $2; exit} /^Hardware[ \t]*:/ {gsub(/^[ \t]+|[ \t]+$/, "", $2); print "CPU model: " $2; exit}' /proc/cpuinfo
    getconf _NPROCESSORS_ONLN 2>/dev/null | sed 's/^/Logical CPUs: /'
fi
