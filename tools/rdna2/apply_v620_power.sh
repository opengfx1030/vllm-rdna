#!/usr/bin/env bash
# Pin the V620 power cap and OD clock ceiling. Idempotent: reads back first, writes
# only what differs, so it is safe to run from a systemd oneshot at every boot.
#
#   sudo bash tools/rdna2/apply_v620_power.sh            # apply 200 W + 2449 MHz
#   sudo POWER_W=180 SCLK_MHZ=2400 bash ...              # other operating point
#   bash tools/rdna2/apply_v620_power.sh --check          # read-only, no sudo needed
#
# Why these values: decode saturates at 200 W and prefill is the only cap-scaling
# metric (1724 tok/s at 120 W -> 2351 at 200 W, +3 % per +25 W above 160); a higher
# clock ceiling (2475) only throttles harder under the same watts. Both settings are
# volatile — a reboot or driver reset restores 160 W / the stock ceiling.
set -euo pipefail

POWER_W=${POWER_W:-200}
SCLK_MHZ=${SCLK_MHZ:-2449}
# The four V620s are drm card1..card4; card0 is an AST VGA device with no hwmon and
# must never be indexed as a GPU.
CARDS=${CARDS:-1 2 3 4}
check_only=0
[[ ${1:-} == --check ]] && check_only=1

hwmon_dir() { find "/sys/class/drm/card$1/device/hwmon" -mindepth 1 -maxdepth 1 -type d -name 'hwmon[0-9]*' 2>/dev/null | head -1; }

fail=0
for card in $CARDS; do
  hw=$(hwmon_dir "$card")
  if [[ -z $hw ]]; then
    echo "card$card: no hwmon, skipping" >&2
    fail=1
    continue
  fi

  cap_uw=$(cat "$hw/power1_cap")
  cap_w=$((cap_uw / 1000000))
  od_cur=$(awk '/^1:/ {gsub(/[^0-9]/, "", $2); print $2; exit}' \
    "/sys/class/drm/card$card/device/pp_od_clk_voltage" 2>/dev/null || true)

  if [[ $cap_w == "$POWER_W" && $od_cur == "$SCLK_MHZ" ]]; then
    echo "card$card: ${cap_w} W, sclk ${od_cur} MHz (already set)"
    continue
  fi
  echo "card$card: ${cap_w} W -> ${POWER_W} W, sclk ${od_cur:-?} -> ${SCLK_MHZ} MHz"

  if [[ $check_only == 0 ]]; then
    rocm-smi --setpoweroverdrive "$POWER_W" >/dev/null
    echo "s 1 ${SCLK_MHZ}" > "/sys/class/drm/card$card/device/pp_od_clk_voltage"
    echo c > "/sys/class/drm/card$card/device/pp_od_clk_voltage"
    cap_now=$(($(cat "$hw/power1_cap") / 1000000))
    od_now=$(awk '/^1:/ {gsub(/[^0-9]/, "", $2); print $2; exit}' \
      "/sys/class/drm/card$card/device/pp_od_clk_voltage")
    [[ $cap_now == "$POWER_W" && $od_now == "$SCLK_MHZ" ]] || {
      echo "card$card: readback ${cap_now} W / ${od_now} MHz, expected ${POWER_W}/${SCLK_MHZ}" >&2
      fail=1
    }
  fi
done

if [[ $check_only == 0 ]]; then
  # The OD write applies to the whole device set, so re-read every card once more:
  # writes have been seen to drift between cards.
  for card in $CARDS; do
    hw=$(hwmon_dir "$card")
    [[ -n $hw ]] || continue
    cap_now=$(($(cat "$hw/power1_cap") / 1000000))
    [[ $cap_now == "$POWER_W" ]] || { echo "card$card drifted to ${cap_now} W" >&2; fail=1; }
  done
fi

[[ $fail == 0 ]] && echo "v620 power/OD: ok (${POWER_W} W, ${SCLK_MHZ} MHz, cards: ${CARDS})"
exit "$fail"
