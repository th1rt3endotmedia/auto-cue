# auto-cue

Sets hot cues and memory cues in Rekordbox from each track's beat grid and audio.

**Experimental.** The rules were tuned on my own library. I've checked quite a few by hand, but not hundreds. It writes directly to Rekordbox's database. Try it on a
few tracks first. It does cues only. I'm still playing to see if I can tune the key detection.

| Slot | Where |
|------|-------|
| A | first beat |
| B | first breakdown |
| C | first drop after it |
| D | emergency exit: the final drop, or late in the track |
| E F G | further breakdowns, builds and drops |
| H | 4-bar outro loop, placed to allow an early mix and to avoid rising synths |
| memory | first beat, drops, breakdowns, one "ending soon" |

## Install

macOS only. Tested with Rekordbox 7. Needs Python 3 and `ffmpeg` on your PATH.

    python3 -m venv .venv
    ./.venv/bin/pip install -r requirements.txt

## Use

Tracks must already be analyzed in Rekordbox.

1. Make a playlist called `Cue Test` and drag in a few tracks.
2. Preview. Nothing is written.

       ./.venv/bin/python rbcue.py

3. Quit Rekordbox, then write:

       ./.venv/bin/python rbcue.py --apply

`--playlist "Name"` picks another playlist. `--folder ~/Music/House` takes every collection
track under a folder.

Cues you set yourself are kept, and the tool skips a slot you are already using. Cues
whose comment starts with `auto: ` belong to the tool and are refreshed on each run.
`--replace` removes every cue on the selected tracks and writes only the tool's.

## Undo

Each `--apply` copies your database to `backups/` first. Quit Rekordbox and copy the files
from the newest folder back to `~/Library/Pioneer/rekordbox/`. This rolls back the whole
library to that moment.

## Test

    ./.venv/bin/python test_rbcue.py

## Credits

The idea came from a reel by [engineermegs](https://www.instagram.com/engineermegs/). Database access is by
[pyrekordbox](https://github.com/dylanljones/pyrekordbox).

Not affiliated with or endorsed by AlphaTheta (Rekordbox) or Mixed In Key.
MIT license.
