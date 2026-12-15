"""NMEA parser: checksums (real F9P lines), date from RMC, gaps, ellipsoid = MSL + N."""
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "audit"))
from nmea_gga_audit import checksum_ok, gaps, parse  # noqa: E402

REAL = ["$GNGGA,023255.00,2218.07395,N,11410.74198,E,2,12,0.62,9.0,M,-1.6,M,,0000*51",
        "$GNGGA,023754.00,2218.13010,N,11410.60460,E,2,12,0.60,8.9,M,-1.6,M,,0000*53"]


def nmea(body: str) -> str:
    x = 0
    for ch in body:
        x ^= ord(ch)
    return f"${body}*{x:02X}"


def test_checksum_real_lines():
    assert all(checksum_ok(s) for s in REAL)
    assert not checksum_ok(REAL[0].replace("9.0,M", "9.1,M"))


def test_parse_synthetic_log():
    lines = ["\x00\xb5b garbage $)_ junk", nmea("GNRMC,023255.00,A,2218.07395,N,11410.74198,E,0.0,,170521,,,D,V")]
    secs = [s for s in range(0, 20) if not 5 <= s < 9]  # 4 s outage
    for s in secs:
        hh, mm, ss = 2, 32 + (55 + s) // 60, (55 + s) % 60
        lines.append(nmea(f"GNGGA,{hh:02d}{mm:02d}{ss:02d}.00,2218.07395,N,11410.74198,E,2,12,0.62,9.0,M,-1.6,M,,0000"))
        lines.append(nmea(f"GNGST,{hh:02d}{mm:02d}{ss:02d}.00,10,2.0,1.0,45,1.5,1.2,3.0"))
    lines.append(REAL[0].replace("*51", "*00"))  # bad checksum
    P = parse(lines)
    assert P["bad"] == 2  # binary line + corrupted
    t = np.array([r[0] for r in P["gga"]])
    t0 = datetime(2021, 5, 17, 2, 32, 55, tzinfo=timezone.utc).timestamp()
    assert t[0] == t0 and t.size == len(secs)
    assert gaps(t) == [(t0 + 4, 5.0)]
    r = P["gga"][0]
    assert abs(r[1] - (22 + 18.07395 / 60)) < 1e-12 and abs(r[2] - (114 + 10.74198 / 60)) < 1e-12
    assert r[6] + r[7] == 9.0 - 1.6  # ellipsoid = MSL + N
    assert P["gst"][round(t0, 2)] == (1.5, 1.2, 3.0)


def test_fix0_rows_dropped(capsys):
    from nmea_gga_audit import report
    lines = [nmea("GNRMC,023255.00,A,2218.07395,N,11410.74198,E,0.0,,170521,,,D,V"),
             nmea("GNGGA,023255.00,2218.07395,N,11410.74198,E,1,12,0.62,9.0,M,-1.6,M,,0000"),
             nmea("GNGGA,023256.00,,,,,0,00,99.99,,,,,,")]
    report("x", parse(lines), None)
    out = capsys.readouterr().out
    assert "1 epochs without a position" in out and "nan" not in out.split("[3]")[1]
