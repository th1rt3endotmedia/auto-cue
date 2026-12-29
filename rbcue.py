#!/usr/bin/env python3
"""Set hot cues and memory cues in Rekordbox from the audio and beat grid.

Preview is the default. Nothing is written without --apply, and master.db is backed up
before any write. Cues you set yourself are kept unless you pass --replace.
"""
import argparse, datetime, json, logging, os, shutil, subprocess, sys, tempfile, uuid
from pathlib import Path

import numpy as np

logging.disable(logging.WARNING)
import warnings; warnings.filterwarnings("ignore")
import contextlib, io
from pyrekordbox import masterdb
from pyrekordbox.utils import get_rekordbox_pid

RB_DIR = Path.home() / "Library/Pioneer/rekordbox"
BACKUP_DIR = Path(__file__).resolve().parent / "backups"
T = masterdb.models
SR = 11025

# Rekordbox skips Kind 4, so hot cue D is 5.
KIND = {"A": 1, "B": 2, "C": 3, "D": 5, "E": 6, "F": 7, "G": 8, "H": 9}
# Hot cue palette codes (ColorTableIndex).
COLOR = {"A": 0x38, "B": 0x01, "C": 0x2A, "D": 0x38, "H": 0x26}


# ---------- analysis ----------

def decode(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def beat_grid(db, track):
    for f in db.read_anlz_files(track.ID).values():
        for tag in f.tags:
            if tag.type == "PQTZ":
                beats, _, times = tag.get()
                return np.asarray(beats), np.asarray(times, dtype=float)
    raise ValueError("no beat grid")


def bar_starts(beats, times):
    starts = times[beats == 1]
    if len(starts) < 24:
        raise ValueError("fewer than 24 bars")
    return starts


def bar_energy(audio, starts):
    """RMS of the kick/bass band (below 150 Hz) for each bar."""
    bar_len = float(np.median(np.diff(starts)))
    edges = np.append(starts, starts[-1] + bar_len)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = audio[int(a * SR):int(b * SR)]
        if len(seg) < 64:
            out.append(0.0)
            continue
        spec = np.fft.rfft(seg)
        cut = int(150 * len(seg) / SR) + 1
        out.append(float(np.sqrt(2 * np.sum(np.abs(spec[1:cut]) ** 2)) / len(seg)))
    return np.array(out)


def bar_bands(audio, starts):
    """Per-bar mid (150-2000 Hz) and high level, relative to the loud bars."""
    bar_len = float(np.median(np.diff(starts)))
    mid, high = [], []
    for a in starts:
        seg = audio[int(a * SR):int((a + bar_len) * SR)]
        if len(seg) < 64:
            mid.append(0.0)
            high.append(0.0)
            continue
        spec = np.abs(np.fft.rfft(seg))
        f = np.fft.rfftfreq(len(seg), 1 / SR)
        mid.append(np.sqrt((spec[(f > 150) & (f < 2000)] ** 2).sum()) / len(seg))
        high.append(np.sqrt((spec[f >= 2000] ** 2).sum()) / len(seg))
    return tuple(np.array(v) / (np.percentile(v, 90) + 1e-9) for v in (mid, high))


def builds(bands, full, drops):
    """Where the mids or highs step up inside a long kick-less stretch before a drop."""
    found = []
    for d in drops:
        a = d
        while a > 0 and not full[a - 1]:
            a -= 1
        if d - a < 16:
            continue
        step = {i: max(np.median(v[i:i + 4]) - np.median(v[i - 4:i]) for v in bands)
                for i in range(a + 8, d - 7)}
        if step:
            best = max(step, key=step.get)
            if step[best] >= 0.45:
                found.append(best)
    return found


def phrase_offset(full):
    """Which bar (0-7) the 8-bar phrases start on, judged by where changes land."""
    changes = np.flatnonzero(np.diff(full.astype(int))) + 1
    if not len(changes):
        return 0
    votes = np.bincount(changes % 8, minlength=8)
    best = int(votes.argmax())
    # Tracks nearly always phrase from bar 1; move only on strong evidence.
    return best if votes[best] >= 2 * max(votes[0], 1) else 0


def runs(flags):
    start = 0
    for i in range(1, len(flags) + 1):
        if i == len(flags) or flags[i] != flags[start]:
            yield bool(flags[start]), start, i
            start = i


# Share of the track's loud-bar bass level. A build often sits near 0.6, so a
# drop needs much more than that; a breakdown needs much less.
FULL, QUIET = 0.75, 0.50


def smooth(flags):
    """A one-bar gap or stab is a fill, not a section change."""
    for i in range(1, len(flags) - 1):
        if flags[i - 1] == flags[i + 1] != flags[i]:
            flags[i] = flags[i - 1]
    return flags


def sections(energy):
    """Return (full-kick flags, quiet flags, phrase offset)."""
    top = np.percentile(energy, 90)
    full = smooth(energy > FULL * top)
    return full, smooth(energy < QUIET * top), phrase_offset(full)


def snap(bar, off, n):
    """Nearest phrase start, if within 2 bars; otherwise the bar itself."""
    near = off + 8 * round((bar - off) / 8)
    return near if abs(near - bar) <= 2 and 0 <= near < n else bar


def rising(audio, t0, t1):
    """True if the tone climbs steadily from t0 to t1, as in a synth riser."""
    size, hop = 2048, 1024
    seg = audio[int(t0 * SR):int(t1 * SR)]
    if len(seg) < size + 16 * hop:
        return False
    freqs = np.fft.rfftfreq(size, 1 / SR)
    band = (freqs > 500) & (freqs < 5400)
    frames = np.array([seg[i:i + size] for i in range(0, len(seg) - size, hop)])
    spec = np.abs(np.fft.rfft(frames * np.hanning(size), axis=1))[:, band]
    centre = np.log2((spec * freqs[band]).sum(1) / (spec.sum(1) + 1e-9) + 1e-9)
    points = np.array([np.median(c) for c in np.array_split(centre, 16)])
    x = np.linspace(0, 1, 16)
    if np.ptp(points) == 0:
        return False
    return np.polyfit(x, points, 1)[0] > 0.2 and np.corrcoef(x, points)[0, 1] > 0.6


def plan(starts, energy, duration, riser=lambda bar: False, bands=None):
    """riser(bar) says whether the 4 bars from that bar index hold a rising synth."""
    n = len(starts)
    full, quiet, off = sections(energy)

    def snapped(flags):
        return [(f, snap(a, off, n), snap(b, off, n) if b < n else n)
                for f, a, b in runs(flags)]

    secs = snapped(full)

    # Drops go on the exact bar the kick returns, never snapped to a phrase.
    raw = [(f, a, b) for f, a, b in runs(full)]
    top = np.percentile(energy, 90)
    drops, breakdowns = [], []
    seen_full = False
    for i, (f, a, b) in enumerate(raw):
        if f:
            gap = raw[i - 1][2] - raw[i - 1][1] if i else 0
            short = gap >= 2 and b - a >= 8 and energy[a - gap:a].min() < 0.25 * top
            if seen_full and (gap >= 8 or short):
                drops.append(a)
            seen_full = True
    first_full = next((a for f, a, _ in secs if f), n)
    last_full_end = max((b for f, _, b in secs if f), default=0)
    silent = [a for q, a, b in snapped(quiet)
              if q and b - a >= 8 and first_full < a < last_full_end]
    # The kick can leave while a bass pad hangs on. Judge that by whole phrases,
    # counted from bar 1: no full bar in 8, after a phrase with some.
    thin = [i for i in range(8, n - 7, 8) if first_full < i < last_full_end
            and not full[i:i + 8].any() and full[i - 8:i].any()]
    breakdowns = sorted(thin + [a for a in silent if all(abs(a - t) > 8 for t in thin)])

    # Outro: the last full section ends, or failing that the final 16 bars.
    last_full = max((s for s in secs if s[0]), key=lambda s: s[2], default=None)
    if last_full and n - 48 <= last_full[2] <= n - 8:
        outro = last_full[2]
        h = outro - 4  # loop the last 4 bars that still have the kick
    else:
        outro = off + 8 * ((n - 16 - off) // 8)
        h = min(outro, n - 5)
    # Do not loop a rising synth: step back 4 bars at a time, at most three times.
    h = next((h - back for back in (0, 4, 8, 12) if not riser(h - back)), h)

    b_bar = breakdowns[0] if breakdowns else None
    c_bar = next((d for d in drops if b_bar is None or d > b_bar), None)

    d_bar = None
    if drops:
        final = drops[-1]
        end = next((b for f, a, b in raw if f and a <= final < b), h)
        d_bar = final if end - final <= 32 else outro - 16
        d_bar = min(d_bar, h - 16)
    if d_bar is None or d_bar == c_bar:
        d_bar = off + 8 * ((h - 8 - off) // 8)
    if d_bar <= 0:
        d_bar = c_bar

    # The exit must come after the first drop. If the outro leaves no room, omit it.
    if d_bar is not None and c_bar is not None and d_bar <= c_bar:
        late = off + 8 * ((h - 8 - off) // 8)
        d_bar = late if late > c_bar else None

    def kind_of(bar):
        busy = bands and np.median(bands[0][bar:bar + 8]) >= 0.85
        return "auto: build" if busy else "auto: breakdown"

    hot = [("A", 0, "auto: first beat")]
    if b_bar is not None:
        hot.append(("B", b_bar, kind_of(b_bar)))
    if c_bar is not None:
        hot.append(("C", c_bar, "auto: drop"))
    if d_bar is not None and d_bar > 0:
        hot.append(("D", d_bar, "auto: emergency exit"))
    hot.append(("H", h, "auto: outro loop (4 bars)"))

    # E, F, G: the next section changes that no other hot cue already covers.
    marks = sorted([(d, "auto: drop") for d in drops]
                   + [(b, kind_of(b)) for b in breakdowns]
                   + [(b, "auto: build") for b in (builds(bands, full, drops) if bands else [])])
    spare = [(bar, label) for bar, label in marks
             if all(abs(bar - used) > 8 for _, used, _ in hot)]
    hot += [(slot, bar, label) for slot, (bar, label) in zip("EFG", spare)]

    # To allow an early mix, loop one 8-bar segment before the stripped-down tail,
    # while there are still mids and highs. Done last so no other cue moves.
    top = np.percentile(energy, 90)
    for early in (h - 8, h - 12, h - 16):
        if (early > max(c_bar or 0, d_bar or 0)
                and np.median(energy[early:early + 4]) >= FULL * top
                and not riser(early)):
            hot = [(s, early if s == "H" else b, label) for s, b, label in hot]
            break

    # Memory cues: real changes only, 8+ bars apart, one "ending soon".
    ending = None
    cands = [s for s in range(off, n, 8) if duration - starts[s] >= 30]
    if cands:
        ending = min(cands, key=lambda s: abs((duration - starts[s]) - 55))
    mem = [(0, "auto: first beat")]
    for bar, label in marks:
        if bar - mem[-1][0] >= 8 and (ending is None or ending - bar >= 8):
            mem.append((bar, label))
    if ending is not None and ending - mem[-1][0] >= 8:
        mem.append((ending, "auto: ending soon"))

    ms = lambda bar: int(round(starts[bar] * 1000))
    cues = []
    for slot, bar, label in hot:
        loop_end = ms(bar + 4) if slot == "H" else -1
        color = COLOR.get(slot) or COLOR["C" if label == "auto: drop" else "B"]
        cues.append({"slot": slot, "kind": KIND[slot], "color": color, "bar": bar + 1, "in": ms(bar),
                     "out": loop_end, "label": label})
    for bar, label in mem:
        cues.append({"slot": "mem", "kind": 0, "bar": bar + 1, "in": ms(bar),
                     "out": -1, "label": label})
    return cues


# ---------- database ----------

def open_db(path):
    with contextlib.redirect_stdout(io.StringIO()):
        return masterdb.MasterDatabase(path=path, db_dir=Path(path).parent)


def playlist_tracks(db, name):
    found = [p for p in db.get_playlist() if p.Name == name]
    if len(found) != 1:
        sys.exit(f'Need exactly one playlist named "{name}", found {len(found)}. '
                 "Create it in Rekordbox and drag a few tracks in.")
    songs = sorted(found[0].Songs, key=lambda s: s.TrackNo or 0)
    if not songs:
        sys.exit(f'Playlist "{name}" is empty.')
    return [s.Content for s in songs]


def merge(existing, planned, replace=False):
    """Split into (cues to delete, cues to keep, planned cues to add).

    Without replace, only this tool's earlier cues ("auto: ...") are removed. A planned
    cue is dropped if your own cue holds its hot cue slot or sits at its memory position.
    """
    if replace:
        return list(existing), [], list(planned)
    ours = [c for c in existing if (c.Comment or "").startswith("auto: ")]
    kept = [c for c in existing if c not in ours]

    def taken(p):
        if p["kind"]:
            return any(c.Kind == p["kind"] for c in kept)
        return any(c.Kind == 0 and abs(c.InMsec - p["in"]) <= 500 for c in kept)

    return ours, kept, [p for p in planned if not taken(p)]


def report(starts, existing, planned, kept=()):
    """Before and after for every hot cue slot and memory cue position."""
    def where(ms):
        return f"{fmt(ms)} bar {int(np.abs(starts - ms / 1000).argmin()) + 1}"

    def now(c):
        return f"{where(c.InMsec)} {c.Comment or '(unlabeled)'}" if c else "empty"

    def new(p):
        return f"{where(p['in'])} {p['label']}"

    lines = [f"  {'':4} {'IN REKORDBOX NOW':34} AFTER --apply"]
    for slot, kind in sorted(KIND.items()):
        old = next((c for c in existing if c.Kind == kind), None)
        p = next((p for p in planned if p["kind"] == kind), None)
        mine = next((c for c in kept if c.Kind == kind), None)
        after = new(p) if p else "kept" if mine else "REMOVED" if old else "empty"
        lines.append(f"  {slot:4} {now(old):34} {after}")

    mem = [c for c in existing if c.Kind == 0]
    planned = [p for p in planned if not p["kind"]]
    total = len(planned) + sum(c.Kind == 0 for c in kept)
    lines.append(f"  memory cues: {len(mem)} now, {total} after")
    times = []
    for ms in sorted([c.InMsec for c in mem] + [p["in"] for p in planned]):
        if not times or ms - times[-1] > 100:
            times.append(ms)
    for ms in times:
        old = next((c for c in mem if abs(c.InMsec - ms) <= 100), None)
        p = next((p for p in planned if abs(p["in"] - ms) <= 100), None)
        after = new(p) if p else "kept" if old in kept else "REMOVED"
        lines.append(f"  {'mem':4} {now(old):34} {after}")
    return lines


def stamp(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}+00:00"


def write_track(db, track, existing, planned, replace=False):
    """Write the planned cues, keeping your own unless replace is set."""
    remove, kept, planned = merge(existing, planned, replace)
    for c in remove:
        db.delete(c)
    rows = []
    now = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    for p in planned:
        is_loop = p["out"] > 0
        row = T.DjmdCue.create(
            ID=str(db.generate_unused_id(T.DjmdCue)), ContentID=track.ID,
            ContentUUID=track.UUID, UUID=str(uuid.uuid4()),
            InMsec=p["in"], InFrame=p["in"] * 150 // 1000, InMpegFrame=0, InMpegAbs=0,
            OutMsec=p["out"], OutFrame=p["out"] * 150 // 1000 if is_loop else 0,
            OutMpegFrame=0, OutMpegAbs=0, Kind=p["kind"],
            Color=-1 if p["kind"] else 255,
            ColorTableIndex=p["color"] if p["kind"] else 0,
            ActiveLoop=0, Comment=p["label"],
            BeatLoopSize=0, CueMicrosec=0, created_at=now, updated_at=now)
        db.add(row)
        rows.append(row)

    # contentCue mirrors the track's cues as JSON; keep it in step.
    fields = ["ID", "ContentID", "ContentUUID", "InMsec", "InFrame", "InMpegFrame", "InMpegAbs",
              "OutMsec", "OutFrame", "OutMpegFrame", "OutMpegAbs", "Kind", "Color",
              "ColorTableIndex", "ActiveLoop", "Comment", "BeatLoopSize", "CueMicrosec", "UUID"]
    cc = db.query(T.ContentCue).filter(T.ContentCue.ContentID == track.ID).one_or_none()
    old = {e["ID"]: e for e in json.loads(cc.Cues or "[]")} if cc else {}
    # Kept cues reuse their existing JSON entry so nothing in it is lost.
    blob = [old.get(r.ID) or {**{f: getattr(r, f) for f in fields},
                              "created_at": stamp(r.created_at), "updated_at": stamp(r.updated_at)}
            for r in sorted(kept + rows, key=lambda r: r.InMsec)]
    text = json.dumps(blob, separators=(",", ":"), ensure_ascii=False)
    if cc is None:
        cc = T.ContentCue.create(ID=track.UUID, ContentID=track.ID, UUID=str(uuid.uuid4()),
                                 Cues=text, rb_cue_count=len(blob), created_at=now, updated_at=now)
        db.add(cc)
    else:
        cc.Cues, cc.rb_cue_count = text, len(blob)
    track.CueUpdated = str(int(track.CueUpdated or 0) + 1)


def backup(db_path):
    dest = BACKUP_DIR / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dest.mkdir(parents=True)
    for suffix in ("", "-wal", "-shm"):
        src = Path(str(db_path) + suffix)
        if src.exists():
            shutil.copy2(src, dest / src.name)
    return dest


def folder_tracks(db, folder):
    """Every track in the collection filed under a folder."""
    folder = Path(folder).expanduser().resolve()
    return sorted((t for t in db.get_content()
                   if t.FolderPath and Path(t.FolderPath).is_relative_to(folder)),
                  key=lambda t: t.FolderPath)


def fmt(ms):
    return f"{ms // 60000}:{ms % 60000 / 1000:04.1f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--playlist", default="Cue Test")
    ap.add_argument("--folder", help="every collection track under this folder, instead of a playlist")
    ap.add_argument("--replace", action="store_true",
                    help="also remove cues you set yourself")
    ap.add_argument("--apply", action="store_true", help="write cues (Rekordbox must be quit)")
    ap.add_argument("--db", default=str(RB_DIR / "master.db"))
    args = ap.parse_args(argv)

    running = bool(get_rekordbox_pid())
    if args.apply and running:
        sys.exit("Quit Rekordbox (Cmd+Q) first, then run this again.")

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(args.db)
        if not args.apply:  # preview reads a throwaway copy
            for suffix in ("", "-wal", "-shm"):
                src = Path(str(db_path) + suffix)
                if src.exists():
                    shutil.copy2(src, Path(tmp) / src.name)
            (Path(tmp) / "share").symlink_to(db_path.parent / "share")
            db_path = Path(tmp) / db_path.name
        else:
            print(f"Backup: {backup(db_path)}")

        db = open_db(db_path)
        done = failed = 0
        for track in folder_tracks(db, args.folder) if args.folder else playlist_tracks(db, args.playlist):
            print(f"\n{track.Title}")
            try:
                beats, times = beat_grid(db, track)
                starts = bar_starts(beats, times)
                audio = decode(track.FolderPath)
                bar_len = float(np.median(np.diff(starts)))
                planned = plan(starts, bar_energy(audio, starts), len(audio) / SR,
                               lambda b: rising(audio, starts[b], starts[b] + 4 * bar_len),
                               bands=bar_bands(audio, starts))
            except Exception as e:  # one bad file should not stop the batch
                print(f"  skipped: {e}")
                failed += 1
                continue
            existing = db.query(T.DjmdCue).filter(T.DjmdCue.ContentID == track.ID).all()
            _, kept, adding = merge(existing, planned, args.replace)
            print("\n".join(report(starts, existing, adding, kept)))
            if args.apply:
                write_track(db, track, existing, planned, args.replace)
            done += 1
        if args.apply and done:
            db.commit()
        db.close()
    verb = "Wrote cues to" if args.apply else "Preview of"
    print(f"\n{verb} {done} tracks, skipped {failed}.")
    if not args.apply:
        print("Nothing changed. Add --apply to write.")


if __name__ == "__main__":
    main()
