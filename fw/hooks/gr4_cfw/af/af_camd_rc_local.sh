#!/bin/sh
# Clean-room Core 3 Linux (5.15.196 armv7l) conditional Tier-B af-camd launcher
# for Ricoh GR IV v1.21-gr4.1. Invoked from /etc/rc.local after /tmp/mounted.
#
# Fail-closed: reads the non-cached G4LX opt-in gate at 0x50AC1000..0x50AC1008
# (magic = 0x584C3447 "G4LX" LE, flags must have b31 master | b0 AF set).
# When disabled, exits 0 immediately without spawning a daemon. When enabled,
# af-camd re-verifies G4LX via O_SYNC mmap and sleeps at 0% NEON CPU (with its
# 2 ms hb_seq thread parked) whenever kCore3TxFlagWakeDemand == 0.
# Zero flash writes.

[ -e /tmp/mounted ] || exit 0

AF_CAMD="/usr/bin/af-camd"
AF_WEIGHTS="/usr/share/gr4-cfw/person_head_nano_v1.q7"
if [ -x /run/af-camd/af-camd ] && [ -r /run/af-camd/person_head_nano_v1.q7 ]; then
    AF_CAMD="/run/af-camd/af-camd"
    AF_WEIGHTS="/run/af-camd/person_head_nano_v1.q7"
fi

[ -x "$AF_CAMD" ] && [ -r "$AF_WEIGHTS" ] || exit 0

if command -v devmem >/dev/null 2>&1; then
    MAGIC="$(devmem 0x50AC1000 32 2>/dev/null || echo 0x0)"
    FLAGS="$(devmem 0x50AC1004 32 2>/dev/null || echo 0x0)"
    case "$MAGIC" in
        0x584C3447|0x584c3447) ;;
        *) exit 0 ;;
    esac
    # Check b31 (0x80000000) and b0 (0x1) via hex digits (avoids 32-bit signed sh overflow).
    case "$FLAGS" in
        0x[89a-fA-F]??????[13579bdfBDF]) ;;
        *) exit 0 ;;
    esac
fi

"$AF_CAMD" --tier-b --weights "$AF_WEIGHTS" --exit-if-disabled >/dev/null 2>&1 &
exit 0
