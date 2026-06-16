import struct


# ═══════════════════════════════════════════════════════════════════════════════
# Protocol
# ═══════════════════════════════════════════════════════════════════════════════

MAGIC        = 0xAA
TYPE_SCG     = 0x01
TYPE_BEAT    = 0x02
TYPE_PPG     = 0x03
SCG_PKT_LEN  = 13
BEAT_PKT_LEN = 7
PPG_PKT_LEN  = 11


def xor_checksum(data: bytes) -> int:
    c = 0
    for b in data:
        c ^= b
    return c


def parse_packets(buf: bytearray):
    scg_samples     = []
    ppg_samples     = []
    beat_timestamps = []
    parse_errors    = 0

    if len(buf) > 4096:
        last_magic = buf.rfind(bytes([MAGIC]))
        if last_magic > 0:
            del buf[:last_magic]
        else:
            buf.clear()
        parse_errors += 1

    while len(buf) >= BEAT_PKT_LEN:
        if buf[0] != MAGIC:
            buf.pop(0)
            parse_errors += 1
            continue

        if len(buf) < 2:
            break

        pkt_type = buf[1]

        if pkt_type == TYPE_SCG:
            if len(buf) < SCG_PKT_LEN:
                break
            pkt = bytes(buf[:SCG_PKT_LEN])
            if xor_checksum(pkt[:-1]) == pkt[-1]:
                ts, x, y, z = struct.unpack_from('<Ihhh', pkt, 2)
                scg_samples.append((ts, x, y, z))
                del buf[:SCG_PKT_LEN]
            else:
                buf.pop(0)
                parse_errors += 1

        elif pkt_type == TYPE_PPG:
            if len(buf) < PPG_PKT_LEN:
                break
            pkt = bytes(buf[:PPG_PKT_LEN])
            if xor_checksum(pkt[:-1]) == pkt[-1]:
                ts, ppg_raw = struct.unpack_from('<II', pkt, 2)
                ppg_samples.append((ts, ppg_raw))
                del buf[:PPG_PKT_LEN]
            else:
                buf.pop(0)
                parse_errors += 1

        elif pkt_type == TYPE_BEAT:
            if len(buf) < BEAT_PKT_LEN:
                break
            pkt = bytes(buf[:BEAT_PKT_LEN])
            if xor_checksum(pkt[:-1]) == pkt[-1]:
                (ts,) = struct.unpack_from('<I', pkt, 2)
                beat_timestamps.append(ts)
                del buf[:BEAT_PKT_LEN]
            else:
                buf.pop(0)
                parse_errors += 1

        else:
            buf.pop(0)
            parse_errors += 1

    return scg_samples, ppg_samples, beat_timestamps, parse_errors
