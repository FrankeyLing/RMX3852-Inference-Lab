#!/system/bin/sh
# This full integrity pass warms the file cache. Do it during staging, not in a timed run.
set -eu
[ "$#" -eq 1 ] || { echo 'Usage: sh verify.sh MODEL_DIR' >&2; exit 2; }
cd "$1"
check_part() {
    [ "$(stat -c '%s' "$1")" = "$2" ] || { echo "FAIL $1 bytes" >&2; exit 3; }
    sum=$(sha256sum "$1")
    [ "${sum%% *}" = "$3" ] || { echo "FAIL $1 hash" >&2; exit 4; }
    echo "PASS $1"
}
check_part Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf 9752076384 4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee
check_part Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf 11520258240 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
