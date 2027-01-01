#!/bin/sh
# Clean-room Core 3 Linux (5.15.196 armv7l) conditional Tier-B af-camd launcher
# for Ricoh GR IV v1.21-gr4.2. Invoked from /etc/rc.local after /tmp/mounted.
#
# Strictly fail-closed: refuses to run in restrict/updater mode, requires
# /usr/bin/devmem2 (stock GR IV rootfs utility), and reads the non-cached G4LX
# opt-in gate at 0x50AC1000..0x50AC100C (magic = 0x584C3447 "G4LX" LE, flags
# must have b31 master | b0 AF set, and guard word 0x50AC1008 == ~flags). If
# /usr/bin/devmem2 is missing, returns non-zero, prints malformed output, or
# shows the gate disarmed/corrupt, exits 0 immediately without spawning af-camd.
# Zero flash writes.

[ -e /tmp/mounted ] || exit 0

if [ -r /tmp/startup_mode ]; then
    STARTUP_MODE="$(cat /tmp/startup_mode 2>/dev/null || true)"
    [ "$STARTUP_MODE" = "restrict" ] && exit 0
fi

AF_CAMD="/usr/bin/af-camd"
AF_WEIGHTS="/usr/share/gr4-cfw/person_head_nano_v1.q7"
if [ -x /run/af-camd/af-camd ] && [ -r /run/af-camd/person_head_nano_v1.q7 ]; then
    AF_CAMD="/run/af-camd/af-camd"
    AF_WEIGHTS="/run/af-camd/person_head_nano_v1.q7"
fi

[ -x "$AF_CAMD" ] && [ -r "$AF_WEIGHTS" ] || exit 0

DEVMEM2="/usr/bin/devmem2"
if [ ! -x "$DEVMEM2" ]; then
    DEVMEM2="$(command -v devmem2 2>/dev/null || true)"
fi
[ -n "$DEVMEM2" ] && [ -x "$DEVMEM2" ] || exit 0

RAW_MAGIC="$("$DEVMEM2" 0x50ac1000 w 2>/dev/null)" || exit 0
MAGIC="$(printf '%s\n' "$RAW_MAGIC" | sed -n 's/.*: \(0x[0-9A-Fa-f]\{8\}\)$/\1/p')"
case "$MAGIC" in
    0x584[Cc]3447) ;;
    *) exit 0 ;;
esac

RAW_FLAGS="$("$DEVMEM2" 0x50ac1004 w 2>/dev/null)" || exit 0
FLAGS="$(printf '%s\n' "$RAW_FLAGS" | sed -n 's/.*: \(0x[0-9A-Fa-f]\{8\}\)$/\1/p')"
# Check b31 (0x80000000) and b0 (0x1) via hex digits (avoids 32-bit signed sh overflow).
case "$FLAGS" in
    0x[89a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][13579bdfBDF]) ;;
    *) exit 0 ;;
esac

RAW_GUARD="$("$DEVMEM2" 0x50ac1008 w 2>/dev/null)" || exit 0
GUARD="$(printf '%s\n' "$RAW_GUARD" | sed -n 's/.*: \(0x[0-9A-Fa-f]\{8\}\)$/\1/p')"
case "$GUARD" in
    0x[0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f])
        _fh="0x${FLAGS#0x}"; _fh="${_fh%????}"; _fl="0x${FLAGS#0x????}"
        _gh="0x${GUARD#0x}"; _gh="${_gh%????}"; _gl="0x${GUARD#0x????}"
        if [ $((_fh ^ _gh)) -ne 65535 ] || [ $((_fl ^ _gl)) -ne 65535 ]; then
            exit 0
        fi
        ;;
    *) exit 0 ;;
esac

"$AF_CAMD" --tier-b --weights "$AF_WEIGHTS" --exit-if-disabled >/dev/null 2>&1 &
exit 0
