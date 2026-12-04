# CAD vs Real: part-presence check

For every part listed in the CAD part map, decide whether it is **PRESENT**, **ABSENT** or **UNCERTAIN** in a real photo. Results are drawn on both the Real and the CAD image.
Problem 2 (location and dimension checks) is covered in [ARCHITECTURE.md](ARCHITECTURE.md).

## Setup
```bash
python -m venv .venv && .venv\Scripts\activate          # Python 3.10+ (tested on 3.12, CPU only)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
Model weights (DINOv2-small, DISK, LightGlue) download on the first run and are cached in `./.cache`.

## Run
```bash
python main.py --data data --out outputs           # all samples, ~30 s each on CPU
python main.py --sample TestCase2_BG_00            # one sample
python main.py --sample TestCase2_BG_00 --manual   # click >=4 CAD/Real point pairs; saved to data/<name>_points.json and reused
```
Two data layouts are discovered automatically:
- **Brief layout:** `<name>_Real.jpeg`, `<name>_CAD.png`, `<name>_Mask.png`, `<name>_PartNamesToPixelMap.json`.
- **Provided Drive layout:** `FG_00.png` (CAD), `Mask_00_00.bmp`, `0000.json`, plus one or more `BG_*.png` real photos. Each real photo is a separate sample against the shared CAD.

Outputs per sample are written to `outputs/<sample>/`:
- `summary.png`: Real, CAD, overlay and results table
- `present_on_real.png` and `present_on_cad.png`
- `absent_on_real.png`
- `registration.png`
- `results.json` and `results.csv`

`outputs/all_results.csv` collects the results of every sample.

## Approach
1. **Data.** The mask is an RGB BMP whose label sits in the R channel only, with exact integers and no anti-aliasing. It contains stencil-bleed speckle (components of 1–200 px), which is removed. Parts with no visible pixels after cleaning are hidden in this view and are reported as UNCERTAIN with the reason "not visible".
2. **Registration** (`src/register.py`). Candidates are identity (the CAD renders are pre-posed to the photo), DISK+LightGlue, SIFT+MAGSAC homography (affine if the homography is degenerate), and ECC refinement on gradient magnitude. Each candidate is scored by the mean truncated distance from CAD edges to Real edges, and the lowest cost wins.
3. **Scoring** (`src/score.py`). Each part's mask is warped into the Real frame and eroded slightly. Then:
   - **semantic:** DINOv2 patch features. Is the Real region closer to the CAD part than the Real surroundings are? The ring excludes sibling parts, such as a washer's own bolt head.
   - **structure:** chamfer recall of the CAD part's Canny edges in the Real image.
   - **background:** Real region vs. surrounding ring. Implemented but disabled: on this data it does not separate present from absent.
   - **consistency gate:** same-type parts (`bolt_1..5`) should look alike in the photo as much as they do in the CAD. A clear outlier is penalised; the gate can only lower a score.
4. **Combining.** `score = (2·semantic + 1·structure) / 3 × gate`. PRESENT if ≥ 0.55, ABSENT if ≤ 0.40, otherwise UNCERTAIN.

**How the thresholds were chosen.** I labelled the visible parts by eye from crops (`tools/crops.py`, `tools/part_view.py`). `tools/calibrate.py` prints every signal next to that label. All known-absent parts score ≤ 0.37 and all clearly present parts score ≥ 0.66. The thresholds sit in that gap, with an UNCERTAIN band for weak evidence. The two edge-on side bolts in TC2 (0.44–0.45) land in that band.

## Results
| Sample | Present | Absent | Uncertain (judged) | Not visible in CAD view |
|---|---|---|---|---|
| TestCase1_BG_00 (original photo) | 13 | 1: `…BRep_1.003` (side bolt, see limitations) | 0 | 18 |
| TestCase1_BG_00_TestImage (top-right washer + bolt erased) | 11 | 3: `large_washer_1`, `…BRep_1.021`, `…1.003` | 0 | 18 |
| TestCase1_BG_00_TestImage2 (top-right bolt moved) | 12 | 2: `large_washer_1` (moved off its CAD position), `…1.003` | 0 | 18 |
| TestCase1_BG_00_TestImage3 (top-left bolt head painted over) | 12 | 2: `…BRep_1.017`, `…1.003` | 0 | 18 |
| TestCase2_BG_00 (top two plate bolts missing) | 4 | 2: `Bolts_M8_1`, `Bolts_M8_2` | 2: `Bolts_M10_1`, `Bolts_M10_5` (side bolts seen edge-on) | 24 |

Every part I judged absent by eye is flagged ABSENT, and no visible part on the box faces is falsely flagged.

![TC2](outputs/TestCase2_BG_00/summary.png)
![TC1 erased](outputs/TestCase1_BG_00_TestImage/summary.png)
![TC1 painted](outputs/TestCase1_BG_00_TestImage3/summary.png)
![TC1 absent overlay](outputs/TestCase1_BG_00_TestImage/absent_on_real.png)
![TC2 present on CAD](outputs/TestCase2_BG_00/present_on_cad.png)

## Signals: what worked
- **Semantic (DINOv2) relative to the surrounding ring** was the strongest signal. Raw CAD-vs-photo similarity is unreliable because of the domain gap (yellow render vs. grey steel). Asking "is the region more like the CAD part than its own surroundings are?" removes that gap.
- **Structure** is decisive for erased parts (recall 0.00), but it reads painted-over parts as present because the scribble adds edges.
- **Sibling consistency** catches the painted-over bolt head, which the CAD comparison misses. It is a gate rather than a vote: when half of a family is missing (TC2: 2 of 4 bolts), there is no majority and it stays neutral.
- **Background contrast** overlapped between classes (absent `Bolts_M8_2` 0.57 vs. present side bolts 0.20), so its weight is 0.
- **Learned matchers do not work across this domain gap:** LightGlue found 5–9 matches and SIFT 13, all rejected. Since the renders are pre-posed, identity+ECC wins with a sub-pixel-looking overlay (see `registration.png`).

## Known limitations
- **The thresholds are calibrated on the same 5 images they are reported on.** There is no held-out set, so treat the numbers as a demonstration rather than a validated accuracy.
- **A homography only aligns one plane.** Parts that stick out of the box face (`…BRep_1.003` in TC1, `Bolts_M10_*` in TC2) land a few pixels off. `1.003` is genuinely not visible at its CAD location in any TC1 photo, so it is reported ABSENT; check it by eye. See ARCHITECTURE.md for the 6-DoF fix.
- **A moved part is judged at its CAD location.** The moved washer is ABSENT there; the moved bolt still overlaps its CAD location enough to be PRESENT (0.62). Telling "moved" apart from "missing" is Problem 2.
- **Hidden parts are not judged.** 18 of 32 parts in TC1 and 24 of 32 in TC2 have no visible mask pixels and are reported as UNCERTAIN ("not visible in CAD view").
- **The consistency gate needs at least 3 visible siblings,** and assumes most of them are correct.

## Layout
- `main.py`: command-line entry point.
- `config.yaml`: all thresholds and weights.
- `src/io.py`, `src/register.py`, `src/score.py`, `src/viz.py`: the pipeline.
- `tools/`: data inspection and calibration scripts (`inspect_data.py`, `crops.py`, `label_mask.py`, `part_view.py`, `calibrate.py`).
