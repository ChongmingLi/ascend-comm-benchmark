set -u
run=/tmp/fusion-bench-950pr.eVGO1n
repo="$run/asc-comm"
echo '--- built host package contents ---'
find "$repo/build" "$repo/build_out" -type f \( -name '*.so' -o -name '*config.cmake' -o -name 'asc_ccu.h' -o -name '*.run' \) -print 2>/dev/null | head -32
pkg="$repo/build_out/cann-asc-comm_9.3.0_linux-x86_64.run"
if test -f "$pkg"; then
  bash "$pkg" --noexec --target "$run/asc-comm-host-payload" >"$run/logs/asccomm-host-extract.log" 2>&1
  echo "payload_extract_rc=$?"
  find "$run/asc-comm-host-payload" -maxdepth 6 -type f \( -name 'libasccomm*.so' -o -name 'lib*ccu*.so' -o -name 'asc_ccu.h' -o -name '*config.cmake' \) | head -40
fi
echo '--- native CCU ---'
if test -f "$run/ccu-smoke/stdout.log"; then tail -24 "$run/ccu-smoke/stdout.log"; fi
echo '--- prerequisites ---'
command -v ss || true
cat "$run/logs/smoke-v3-status.tsv"
