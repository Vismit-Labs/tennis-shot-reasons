# From one phone video to ball flights

These are the working scripts that turned the author's video into the numbers in `out/film_rows.json`. The video is private, so they cannot be run from here; they are kept to show what was done.

| Script | What it does |
| --- | --- |
| `cam.py` | fits the camera to the white lines of the court |
| `ball.py`, `ballall.py` | finds small moving blobs in every frame |
| `read.py` | joins the pictures, the sound of the hits and the places of the players |
| `arcs.py`, `flights.py`, `shots.py`, `mine.py` | links blobs into tracks and tracks into flights, finds the hits |
| `phys.py`, `air.py`, `fl.c` | the flight of the ball: gravity, drag, spin, bounce |
| `solve2.py`, `rallies.py`, `assemble.py` | fits each hit with its way in and its way out, puts the rallies together |
| `uncertain.py` | shakes picture positions and camera and fits again: `out/film_error.json` |
| `export.py` | writes the rallies for the web app |
