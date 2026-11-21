"""Standard JPEG that survives packet loss (research plan, Section 6C; contribution C1).

Three layouts of the same quantised image, all ordinary JPEG files that any decoder opens when complete:

    base     baseline JPEG.  An incomplete file shows the rows before the first missing byte.
    prog     progressive JPEG (libjpeg's standard ten scans; 2-7% smaller than baseline).  Any prefix decodes
             to the whole picture at reduced detail; the first scan (the DC image) is sent as critical data.
    slices   baseline JPEG with a restart marker every k MCU rows, so every interval ("slice") decodes on its
             own.  Slices travel in sequential or spread order; missing ones are reported as a row mask.

    encode(small_rgb, q, k, progressive)    the sender's file
    parse(data) / parse_progressive(data)   header, units and geometry
    packetise(parsed, payload, order)       stream bytes + packet plan + which fragments each packet carries
    receive(pkt, got)                       which units are complete, given the packets that arrived
    decode_partial(parsed, have)            slices: RGB with lost slices grey-filled + mask of lost pixel rows
    decode_prefix(parsed, n)                base: rows before the cut + mask of the rows below it
    decode_progressive(parsed, n)           prog: the whole picture from the first n bytes of the later scans

Record format inside a packet payload:  unit index (2 bytes, 0xFFFF = JPEG header), fragment number (2),
fragment count (2), length (2), bytes.  The complete file a receiver rebuilds is the sender's JPEG, byte for byte.
"""
from __future__ import annotations

import io
import re
import struct
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

REC_HDR = 8
_REC = ">HHHH"
HEADER_IDX = 0xFFFF


def encode(small_rgb: np.ndarray, q: int, k: int = 0, progressive: bool = False) -> bytes:
    """Same encoder settings as pipeline.transmit (Pillow, quality q, 4:2:0), plus either a restart marker every
    k rows of 16 x 16 MCUs (k > 0, standard Huffman tables) or progressive scans (optimised tables).  The
    quantised coefficients, and so the decoded pixels of a complete file, are the same in all three layouts."""
    buf = io.BytesIO()
    extra = {"progressive": True} if progressive else ({"restart_marker_rows": int(k)} if k else {})
    Image.fromarray(small_rgb).save(buf, format="JPEG", quality=int(q), subsampling=2, **extra)
    return buf.getvalue()


@dataclass
class Parsed:
    data: bytes
    header: bytes                 # SOI .. end of the SOS header
    slices: list                  # entropy-coded bytes of each restart interval, markers removed
    width: int
    height: int
    mcu_w: int
    mcu_h: int
    mcus_per_row: int
    mcu_rows: int
    rows_per_slice: int           # MCU rows per restart interval (all rows when there are no markers)
    mcu_bits: str = field(repr=False, default="")   # one all-zero (mid-grey) MCU, as a bit string

    @property
    def n(self) -> int:
        return len(self.slices)

    def slice_rows(self, i: int) -> tuple[int, int]:
        """Pixel rows [a, b) of slice i in the decoded image."""
        a = i * self.rows_per_slice * self.mcu_h
        return min(a, self.height), min((i + 1) * self.rows_per_slice * self.mcu_h, self.height)

    def slice_mcus(self, i: int) -> int:
        r0 = i * self.rows_per_slice
        return (min(r0 + self.rows_per_slice, self.mcu_rows) - r0) * self.mcus_per_row


def _huffman_codes(counts, symbols) -> dict:
    codes, code, k = {}, 0, 0
    for length in range(1, 17):
        for _ in range(counts[length - 1]):
            codes[symbols[k]] = format(code, f"0{length}b")
            code += 1
            k += 1
        code <<= 1
    return codes


def parse(data: bytes) -> Parsed:
    assert data[:2] == b"\xff\xd8", "not a JPEG"
    pos, dri, comps, tables, scan = 2, 0, {}, {}, None
    width = height = 0
    while pos < len(data):
        assert data[pos] == 0xFF, "marker expected"
        marker = data[pos + 1]
        (length,) = struct.unpack(">H", data[pos + 2:pos + 4])
        seg = data[pos + 4:pos + 2 + length]
        if marker == 0xC0:                                   # baseline SOF
            height, width, nc = struct.unpack(">HHB", seg[1:6])
            for c in range(nc):
                cid, hv, _tq = seg[6 + 3 * c:9 + 3 * c]
                comps[cid] = (hv >> 4, hv & 15)
        elif marker in (0xC1, 0xC2):
            raise ValueError("only baseline JPEG is supported")
        elif marker == 0xC4:                                 # Huffman tables
            p = 0
            while p < len(seg):
                tc_th = seg[p]
                counts = list(seg[p + 1:p + 17])
                n = sum(counts)
                tables[tc_th] = _huffman_codes(counts, list(seg[p + 17:p + 17 + n]))
                p += 17 + n
        elif marker == 0xDD:
            (dri,) = struct.unpack(">H", seg[:2])
        elif marker == 0xDA:                                 # start of scan
            ns = seg[0]
            scan = [(seg[1 + 2 * c], seg[2 + 2 * c] >> 4, seg[2 + 2 * c] & 15) for c in range(ns)]
            pos += 2 + length
            break
        pos += 2 + length
    assert scan is not None and width and height, "incomplete JPEG header"
    end = data.rfind(b"\xff\xd9")
    body = data[pos:end]
    slices = re.split(rb"\xff[\xd0-\xd7]", body) if dri else [body]
    hmax = max(h for h, _ in comps.values())
    vmax = max(v for _, v in comps.values())
    mcu_w, mcu_h = 8 * hmax, 8 * vmax
    mcus_per_row, mcu_rows = -(-width // mcu_w), -(-height // mcu_h)
    rows_per_slice = dri // mcus_per_row if dri else mcu_rows
    assert not dri or dri % mcus_per_row == 0, "restart interval is not a whole number of MCU rows"
    assert len(slices) == -(-mcu_rows // rows_per_slice), "unexpected number of restart intervals"
    bits = ""                                                # DC difference 0 + end of block, for every block
    for cid, td, ta in scan:
        h, v = comps[cid]
        bits += (tables[td][0] + tables[0x10 | ta][0]) * (h * v)
    return Parsed(data, data[:pos], slices, width, height, mcu_w, mcu_h, mcus_per_row, mcu_rows, rows_per_slice, bits)


@dataclass
class Progressive:
    """A progressive JPEG as two units: the header with the first scan (critical), and the remaining scans."""
    data: bytes
    header: bytes                 # SOI .. end of the first scan: decodes on its own to the DC image
    slices: list                  # [bytes of the remaining scans, without the final EOI]
    width: int
    height: int
    scans: list                   # (data start, data end) of every later scan, as offsets in slices[0]
    n: int = 1


_MARKER = re.compile(rb"\xff[^\x00\xd0-\xd7]")


def parse_progressive(data: bytes) -> Progressive:
    assert data[:2] == b"\xff\xd8", "not a JPEG"
    pos, scans, width, height = 2, [], 0, 0
    while pos < len(data) - 1:
        assert data[pos] == 0xFF, "marker expected"
        marker = data[pos + 1]
        if marker == 0xD9:
            break
        (length,) = struct.unpack(">H", data[pos + 2:pos + 4])
        if marker == 0xC2:
            height, width = struct.unpack(">HH", data[pos + 5:pos + 9])
        elif marker == 0xC0:
            raise ValueError("baseline JPEG: use parse()")
        if marker == 0xDA:
            start = pos + 2 + length
            nxt = _MARKER.search(data, start)
            end = nxt.start() if nxt else len(data)
            scans.append((start, end))
            pos = end
        else:
            pos += 2 + length
    assert len(scans) >= 2 and width and height, "not a multi-scan progressive JPEG"
    cut = scans[0][1]
    end = data.rfind(b"\xff\xd9")
    return Progressive(data, data[:cut], [data[cut:end]], width, height, [(a - cut, b - cut) for a, b in scans[1:]])


def decode_progressive(p: Progressive, n_bytes: int):
    """The picture from the header, the first scan and the first n_bytes of the later scans.  Complete scans are
    used whole and the scan that was cut is used up to the cut (its remaining blocks keep their coarser
    values); a cut inside the tables that precede a scan falls back to the end of the previous scan.
    Returns (rgb, complete)."""
    n = max(0, min(int(n_bytes), len(p.slices[0])))
    cut = 0
    for a, b in p.scans:
        if n >= b:
            cut = b
        elif n > a:
            cut = n
        else:
            break
    body = p.slices[0][:cut]
    if body.endswith(b"\xff"):
        body = body[:-1]
    rgb = np.asarray(Image.open(io.BytesIO(p.header + body + b"\xff\xd9")).convert("RGB"))
    return rgb, cut == len(p.slices[0])


def _grey_slice(p: Parsed, n_mcus: int) -> bytes:
    bits = p.mcu_bits * n_mcus
    bits += "1" * (-len(bits) % 8)
    raw = int(bits, 2).to_bytes(len(bits) // 8, "big")
    return raw.replace(b"\xff", b"\xff\x00")


def assemble(p: Parsed, have) -> bytes:
    """A complete JPEG file: received slices as sent, missing ones replaced by all-zero (mid-grey) MCUs."""
    parts = [p.header]
    for i, s in enumerate(p.slices):
        parts.append(s if have[i] else _grey_slice(p, p.slice_mcus(i)))
        if i < p.n - 1:
            parts.append(bytes([0xFF, 0xD0 + (i % 8)]))
    parts.append(b"\xff\xd9")
    return b"".join(parts)


def decode_partial(p: Parsed, have):
    """Returns (rgb uint8, lost) where lost is a boolean vector over pixel rows.  With every slice present the
    image equals the ordinary decode of the sender's file."""
    have = np.asarray(have, bool)
    rgb = np.asarray(Image.open(io.BytesIO(assemble(p, have))).convert("RGB"))
    lost = np.zeros(p.height, bool)
    for i in np.where(~have)[0]:
        a, b = p.slice_rows(int(i))
        lost[a:b] = True
    return rgb, lost


def decode_prefix(p: Parsed, n_bytes: int):
    """No restart markers and only the first n_bytes of the scan arrived: a stock decoder shows the rows before
    the cut and grey below.  Returns (rgb, lost rows).  The rows that differ from the full decode, rounded out
    to whole MCU rows, are the ones the decoder could not finish (it knows where its data ended)."""
    full = np.asarray(Image.open(io.BytesIO(p.data)).convert("RGB"))
    body = p.slices[0][:max(0, int(n_bytes))]
    if body.endswith(b"\xff"):
        body = body[:-1]                                   # do not leave half a stuffed byte or marker
    rgb = np.asarray(Image.open(io.BytesIO(p.header + body + b"\xff\xd9")).convert("RGB"))
    bad = np.where((rgb != full).any(axis=(1, 2)))[0]
    lost = np.zeros(p.height, bool)
    if len(bad):
        lost[(bad[0] // p.mcu_h) * p.mcu_h:] = True
    return rgb, lost


# ----------------------------------------------------------------------------- packets
def spread_order(n: int) -> np.ndarray:
    """Bit-reversal order of 0..n-1: any prefix of it is spread evenly over the image, so a deadline or a lost
    packet removes isolated slices instead of a block of neighbours."""
    bits = max(1, int(np.ceil(np.log2(max(n, 2)))))
    rev = [int(format(i, f"0{bits}b")[::-1], 2) for i in range(1 << bits)]
    return np.array([r for r in rev if r < n], dtype=np.int64)


@dataclass
class Packets:
    stream: bytes                 # what travels: the concatenated packet payloads
    plan: np.ndarray              # (n, 3): payload length, class (0 = critical), offset in the stream
    records: list                 # per packet: list of (slice index, fragment number, fragment count)
    n_slices: int
    header_packets: int


def packetise(p, payload: int, order: str = "seq") -> Packets:
    """p: Parsed or Progressive.  Header first (critical class), then the units in `order` ('seq' or 'spread').
    Whole units are packed together while they fit; a unit larger than a packet is split into fragments."""
    room = int(payload) - REC_HDR
    assert room >= 16, "payload too small"
    sl = list(spread_order(p.n) if order == "spread" else range(p.n))
    units = [(HEADER_IDX, p.header)] + [(int(i), p.slices[i]) for i in sl]
    payloads, records, classes = [], [], []
    cur, cur_rec, cur_len, cur_cls = [], [], 0, 1

    def flush():
        nonlocal cur, cur_rec, cur_len
        if cur:
            payloads.append(b"".join(cur)); records.append(cur_rec); classes.append(cur_cls)
        cur, cur_rec, cur_len = [], [], 0
    for idx, body in units:
        cls = 0 if idx == HEADER_IDX else 1
        if cls != cur_cls:
            flush()
            cur_cls = cls
        if len(body) <= room:
            if cur_len + REC_HDR + len(body) > payload:
                flush()
            cur.append(struct.pack(_REC, idx, 0, 1, len(body)) + body)
            cur_rec.append((idx, 0, 1))
            cur_len += REC_HDR + len(body)
        else:
            flush()
            nfrag = -(-len(body) // room)
            assert nfrag <= 65535, "unit needs more than 65,535 fragments"
            for f in range(nfrag):
                piece = body[f * room:(f + 1) * room]
                cur.append(struct.pack(_REC, idx, f, nfrag, len(piece)) + piece)
                cur_rec.append((idx, f, nfrag))
                cur_len = REC_HDR + len(piece)
                flush()
    flush()
    lens = np.array([len(x) for x in payloads], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(lens)[:-1]])
    plan = np.stack([lens, np.array(classes), off], 1)
    return Packets(b"".join(payloads), plan, records, p.n, int(np.sum(np.array(classes) == 0)))


def receive(pk: Packets, got) -> tuple[bool, np.ndarray]:
    """got: boolean per packet.  Returns (header complete, boolean per slice)."""
    need = {}
    for arrived, recs in zip(np.asarray(got, bool), pk.records):
        for idx, _f, nfrag in recs:
            c = need.setdefault(idx, [0, nfrag])
            c[0] += int(arrived)
    done = lambda idx: idx in need and need[idx][0] == need[idx][1]  # noqa: E731
    return bool(done(HEADER_IDX)), np.array([done(i) for i in range(pk.n_slices)], bool)


def prefix_bytes(pk: Packets, got) -> int:
    """For a single-unit stream (base or prog layout): bytes of the unit received before the first gap."""
    n = 0
    for arrived, recs, (length, _c, _o) in zip(np.asarray(got, bool), pk.records, pk.plan):
        if recs[0][0] == HEADER_IDX:
            continue
        if not arrived:
            break
        n += int(length) - REC_HDR * len(recs)
    return n


def parse_stream(stream: bytes, plan: np.ndarray, got) -> dict:
    """Receiver side, from real bytes: rebuild every unit whose fragments all arrived.
    Returns {slice index: bytes} (HEADER_IDX for the JPEG header)."""
    frags = {}
    for arrived, (length, _cls, off) in zip(np.asarray(got, bool), plan):
        if not arrived:
            continue
        pos, end = int(off), int(off + length)
        while pos < end:
            idx, f, nfrag, n = struct.unpack(_REC, stream[pos:pos + REC_HDR])
            frags.setdefault(idx, {})[f] = (nfrag, stream[pos + REC_HDR:pos + REC_HDR + n])
            pos += REC_HDR + n
    out = {}
    for idx, d in frags.items():
        nfrag = next(iter(d.values()))[0]
        if len(d) == nfrag:
            out[idx] = b"".join(d[f][1] for f in range(nfrag))
    return out
