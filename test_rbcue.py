"""Checks on a synthetic track, plus a write round-trip on a COPY of the real library."""
import json, shutil, tempfile
from pathlib import Path

import numpy as np

import rbcue

# 128 BPM: intro 16, drop-in 32, breakdown 16, drop 32, outro 16 bars.
BAR = 4 * 60 / 128
starts = np.arange(112) * BAR
energy = np.array([0.1] * 16 + [1.0] * 32 + [0.1] * 16 + [1.0] * 32 + [0.1] * 16)
cues = rbcue.plan(starts, energy, 112 * BAR)
hot = {c["slot"]: c["bar"] for c in cues if c["kind"]}
assert hot == {"A": 1, "B": 49, "C": 65, "D": 81, "H": 85}, hot  # no spare changes
assert hot["D"] < hot["H"] and hot["D"] != hot["C"], hot
mem = [c["bar"] for c in cues if not c["kind"]]
assert all(b - a >= 8 for a, b in zip(mem, mem[1:])), mem
loop = next(c for c in cues if c["slot"] == "H")
assert abs((loop["out"] - loop["in"]) - 4 * BAR * 1000) <= 1
print("plan ok", hot, "memory", mem)

# A build with half-strength bass after the breakdown is not the drop.
built = np.array([1.0] * 32 + [0.1] * 16 + [0.6] * 32 + [1.0] * 48 + [0.1] * 16)
got = {c["slot"]: c["bar"] for c in rbcue.plan(starts[0] + np.arange(144) * BAR, built, 144 * BAR)
       if c["kind"]}
assert got["B"] == 33 and got["C"] == 81, got
print("build ok", got)

# Later section changes land on E, F, G.
long = np.array(([1.0] * 32 + [0.1] * 16) * 3 + [1.0] * 32 + [0.1] * 16)
got = {c["slot"]: c["bar"] for c in rbcue.plan(np.arange(192) * BAR, long, 192 * BAR) if c["kind"]}
assert (got["E"], got["F"]) == (81, 97) and got["G"] == 129, got
print("EFG ok", got)

# The emergency exit never lands before the first drop.
late = np.array([1.0] * 48 + [0.1] * 32 + [1.0] * 8 + [0.1] * 8)
got = {c["slot"]: c["bar"] for c in rbcue.plan(np.arange(96) * BAR, late, 96 * BAR) if c["kind"]}
assert got.get("D", 999) > got["C"], got

# A rising synth pushes the loop back 4 bars.
stepped = {c["slot"]: c["bar"] for c in rbcue.plan(starts, energy, 112 * BAR, lambda b: b == 92)
           if c["kind"]}
assert stepped["H"] == 89, stepped
x = np.arange(int(7.5 * rbcue.SR)) / rbcue.SR
assert rbcue.rising(np.sin(2 * np.pi * (600 * x + 200 * x ** 2)).astype("float32"), 0, 7.5)
assert not rbcue.rising(np.sin(2 * np.pi * 1000 * x).astype("float32"), 0, 7.5)
print("riser ok")

# Your own cues survive unless replace is set.
class Cue:
    def __init__(self, kind, ms, comment):
        self.Kind, self.InMsec, self.Comment = kind, ms, comment

mine, stale = Cue(1, 5000, "my intro"), Cue(2, 9000, "auto: drop")
remove, kept, adding = rbcue.merge([mine, stale], cues)
assert remove == [stale] and kept == [mine], (remove, kept)
assert not any(c["slot"] == "A" for c in adding) and any(c["slot"] == "B" for c in adding)
assert rbcue.merge([mine, stale], cues, replace=True) == ([mine, stale], [], cues)
print("merge ok")

# Round-trip on a copy of your library, if there is one. The real master.db is only read.
if not (rbcue.RB_DIR / "master.db").exists():
    raise SystemExit("no Rekordbox library found; round-trip skipped")
for replace in (False, True):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for s in ("", "-wal", "-shm"):
            src = rbcue.RB_DIR / f"master.db{s}"
            if src.exists():
                shutil.copy2(src, tmp / src.name)
        (tmp / "share").symlink_to(rbcue.RB_DIR / "share")
        db = rbcue.open_db(tmp / "master.db")
        track = next(t for t in db.get_content()
                     if t.FolderPath and Path(t.FolderPath).exists()
                     and db.query(rbcue.T.DjmdCue).filter_by(ContentID=t.ID).count() > 3)
        tid = track.ID
        beats, times = rbcue.beat_grid(db, track)
        s = rbcue.bar_starts(beats, times)
        audio = rbcue.decode(track.FolderPath)
        planned = rbcue.plan(s, rbcue.bar_energy(audio, s), len(audio) / rbcue.SR)
        existing = db.query(rbcue.T.DjmdCue).filter_by(ContentID=tid).all()
        existing[0].Comment = "set by hand"
        hand = existing[0].ID
        _, kept, adding = rbcue.merge(existing, planned, replace)
        rbcue.write_track(db, track, existing, planned, replace)
        # commit() refuses while Rekordbox runs; this is a copy, so bypass that check.
        db.registry.autoincrement_local_update_count(set_row_usn=True)
        db.session.commit()
        db.close()

        db = rbcue.open_db(tmp / "master.db")
        rows = db.query(rbcue.T.DjmdCue).filter_by(ContentID=tid).all()
        blob = json.loads(db.query(rbcue.T.ContentCue).filter_by(ContentID=tid).one().Cues)
        assert len(rows) == len(kept) + len(adding) == len(blob)
        assert {r.ID for r in rows} == {b["ID"] for b in blob}
        assert (hand in {r.ID for r in rows}) != replace
        db.close()
        print(f"round-trip ok (replace={replace}): kept {len(kept)}, added {len(adding)}")
