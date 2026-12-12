"""Optional live thermal readings for a paired RMX3852. Stops with the host process."""
import argparse
import re
import subprocess
import time

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adb", required=True)
    ap.add_argument("--serial", required=True)
    ap.add_argument("--package", choices=("cn.local.codebook", "cn.local.codebook.live"), required=True)
    ap.add_argument("--seconds", type=int, required=True)
    ap.add_argument("--period", type=int, required=True)
    args = ap.parse_args()
    if not re.fullmatch(r"[\w.-]+\._adb-tls-connect\._tcp", args.serial):
        ap.error("Specify the paired wireless service name")
    if not 3 <= args.period <= 10 or not args.period <= args.seconds <= 86400:
        ap.error("Use a 3 to 10 second period and a duration of at most one day")
    prefix = [args.adb, "-s", args.serial, "shell", "-T"]

    def remote(command):
        return subprocess.check_output(prefix + [command], timeout=15).decode("ascii").strip()

    if remote("getprop ro.product.model") != "RMX3852":
        raise SystemExit("Unexpected device")
    # Only the app-specific directory is used. The file contains no user identifiers.
    script = r"""
set -eu
[ "$(getprop ro.product.model)" = RMX3852 ] || exit 2
pidof PACKAGE >/dev/null || { echo idle; exit 0; }
cd /sdcard/Android/data/PACKAGE/files || exit 3
out=thermal-snapshot.txt
tmp=$(mktemp .thermal.XXXXXXXX) || exit 4
trap 'rm -f "$tmp"' EXIT
{
  read -r mono rest </proc/uptime
  printf 'sample %s\n' "$mono"
  dumpsys thermalservice | sed -n '/Current temperatures from HAL:/,$p' | grep -E 'Temperature\{|CoolingDevice\{'
  for d in /sys/class/thermal/thermal_zone*; do
    if read -r n < "$d/type" && read -r v < "$d/temp"; then printf 'zone %s %s\n' "$n" "$v"; fi
  done 2>/dev/null
  for k in 0 3 7; do
    d=/sys/devices/system/cpu/cpufreq/policy$k
    if read -r f < "$d/scaling_cur_freq" && read -r l < "$d/scaling_max_freq" && read -r m < "$d/cpuinfo_max_freq"; then
      printf 'clock %s %s %s %s\n' "$k" "$f" "$l" "$m"
    fi
  done 2>/dev/null
  echo done
} > "$tmp"
chmod 644 "$tmp"
mv -f "$tmp" "$out"
echo ok
""".replace("PACKAGE", args.package)
    stop = time.monotonic() + args.seconds
    count = 0
    last = ""
    while time.monotonic() < stop:
        start = time.monotonic()
        state = remote(script)
        if state not in ("idle", "ok"):
            raise RuntimeError("Unexpected device reply")
        count += int(state == "ok")
        if state != last:
            print(state, count, flush=True)
            last = state
        time.sleep(max(0.1, args.period - (time.monotonic() - start)))
    print("Snapshots:", count)

if __name__ == "__main__":
    main()
