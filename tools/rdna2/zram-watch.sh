#!/usr/bin/env bash
# Append one /dev/zram0 + swap line to /tmp/zram-watch.log (cron every 5 min).
#
# zram itself is durable through /etc/systemd/zram-generator.conf: the generator writes
# dev-zram0.swap (WantedBy=swap.target, Priority=100) which pulls systemd-zram-setup@zram0.service,
# so the device is recreated on every boot. This script only records what it does.
#
# What the ratio means here: the int4 PLE table is incompressible per 4K page (1.00-1.06 in the bulk),
# so `ratio` falling towards 1.00 means the swap population turned into PLE/heap bytes and zram is
# paying ~1:1 RAM for it -- that is the signal to lower zram-size to 4096. `ratio` near 2+ means it is
# holding zero/same-filled pages, which zram stores without allocating (the 2026-10-31 measurement:
# 2.6 GiB of pid 149069's 3.35 GiB VmSwap was 100% zero bytes).
set -u
dev=/dev/zram0
state=/tmp/.zram-watch.state
ts=$(date -Is)

if [ ! -e "$dev" ]; then
    echo "$ts zram0 absent (is systemd-zram-setup@zram0.service up?)"
    exit 0
fi

read -r data compr mem < <(zramctl --bytes --noheadings --output DATA,COMPR,MEM-USED "$dev" | tr -s ' ')
# mm_stat: orig compr mem_used mem_limit mem_used_max same_pages pages_compacted huge huge_since
# mem_used_max is the high-water mark (catches spikes between samples); same_pages are same-filled
# pages zram stores without allocating -- that is the part of `data` costing no RAM at all.
read -r _orig _csz _mu _ml mmax samep compacted _huge _hsince < <(cat /sys/block/zram0/mm_stat)
# Per-device split, so "did the swap files shrink?" is answerable from the log: zram vs the files.
read -r zused fused < <(awk 'NR>1 { if ($1 == "/dev/zram0") z += $4; else f += $4 } END { print z+0, f+0 }' /proc/swaps)
read -r in out < <(awk '/^pswpin/{i=$2} /^pswpout/{o=$2} END{print i, o}' /proc/vmstat)

din=0; dout=0
if [ -f "$state" ]; then
    read -r pin pout < "$state" || true
    # A reboot or a swap resize resets the counters; report 0 instead of a bogus delta.
    [ "${pin:-0}" -le "$in" ] 2>/dev/null && din=$(( (in - pin) * 4 / 1024 ))
    [ "${pout:-0}" -le "$out" ] 2>/dev/null && dout=$(( (out - pout) * 4 / 1024 ))
fi
printf '%s %s\n' "$in" "$out" > "$state"

awk -v ts="$ts" -v d="$data" -v c="$compr" -v m="$mem" -v z="$zused" -v f="$fused" -v i="$din" -v o="$dout" \
    -v mx="$mmax" -v sp="$samep" -v cp="$compacted" 'BEGIN{
    r = (d > 1048576 && c > 0) ? sprintf("%.2f", d/c) : "n/a";
    printf "%s data=%dMB compr=%dMB mem=%dMB ratio=%s peak=%dMB free_same=%dMB compacted=%d | zram_used=%dMB files_used=%dMB in=+%dMB out=+%dMB\n",
           ts, d/1048576, c/1048576, m/1048576, r, mx/1048576, sp*4/1024, cp, z/1024, f/1024, i, o }'
