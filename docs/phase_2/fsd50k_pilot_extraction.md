# FSD50K 60-Clip Pilot Extraction Guide (Windows / PowerShell)

This guide documents how to prepare, selectively extract, and verify the **60-clip** SonicLens Phase 2 FSD50K pilot audio subset directly from the 6-part split `FSD50K.dev_audio` archive using **7-Zip**, without merging parts into `unsplit.zip`.

---

## Prerequisites

1. **All 6 split archive parts in the same directory:**
   - `FSD50K.dev_audio.z01`
   - `FSD50K.dev_audio.z02`
   - `FSD50K.dev_audio.z03`
   - `FSD50K.dev_audio.z04`
   - `FSD50K.dev_audio.z05`
   - `FSD50K.dev_audio.zip` *(the central directory / index part — always target `.zip`, not `.z01`)*
2. **7-Zip installed** (CLI `7z.exe`).
3. **Python virtual environment** at `E:\SonicLens\.venv\Scripts\python.exe`.

---

## 1. Generate Extraction File List & Attribution Document

Run the helper script in `--dry-run` mode from `E:\SonicLens` to validate `outputs/fsd50k_selection/pilot_manifest.csv` (60 unique `dev` clips) and generate `outputs/fsd50k_selection/pilot_filelist.txt` and `outputs/fsd50k_selection/ATTRIBUTION.md`:

```powershell
E:\SonicLens\.venv\Scripts\python.exe scripts/prepare_pilot_extraction.py --dry-run
```

---

## 2. Verify 7-Zip Installation

Check whether `7z` is on `PATH`, or verify the default installation path:

```powershell
Get-Command 7z -ErrorAction SilentlyContinue
7z | Select-Object -First 3
```

If `7z` is not on `PATH`, check the standard Windows location:

```powershell
Test-Path "C:\Program Files\7-Zip\7z.exe"
```

*(If needed, replace `7z` in the commands below with `& "C:\Program Files\7-Zip\7z.exe"`.)*

---

## 3. Test Extraction of One Selected Recording

Before extracting all 60 clips, test selective extraction on a single clip (for example, `364481.wav`) from the split archive into a temporary test folder:

```powershell
$ArchiveZip = "D:\Datasets\FSD50K\FSD50K.dev_audio.zip"
$TestOutDir = "E:\SonicLens\data\raw\fsd50k_pilot_test"

New-Item -ItemType Directory -Force -Path $TestOutDir | Out-Null
7z e $ArchiveZip "-o$TestOutDir" "FSD50K.dev_audio/364481.wav" -y
Get-ChildItem $TestOutDir
```

Clean up `$TestOutDir` once confirmed:

```powershell
Remove-Item -Recurse -Force $TestOutDir
```

---

## 4. Extract All 60 Pilot Recordings (No `unsplit.zip`)

Use `@outputs/fsd50k_selection/pilot_filelist.txt` so 7-Zip reads all 60 archive paths (`FSD50K.dev_audio/<clip_id>.wav`) directly from the split archive.

### Option A: Flat directory with `7z e` (recommended for pilot audio folder)

```powershell
$ArchiveZip = "D:\Datasets\FSD50K\FSD50K.dev_audio.zip"
$PilotAudioDir = "E:\SonicLens\data\raw\fsd50k_pilot"

New-Item -ItemType Directory -Force -Path $PilotAudioDir | Out-Null
7z e $ArchiveZip "-o$PilotAudioDir" "@outputs/fsd50k_selection/pilot_filelist.txt" -y
```

### Option B: Preserve archive subdirectory with `7z x`

```powershell
7z x $ArchiveZip "-o$PilotAudioDir" "@outputs/fsd50k_selection/pilot_filelist.txt" -y
```

---

## 5. Verify Extracted Files

Run post-extraction verification to confirm all 60 expected `.wav` files exist, none are empty (0 bytes), no duplicate clip IDs exist, and no unexpected files are present:

```powershell
E:\SonicLens\.venv\Scripts\python.exe scripts/prepare_pilot_extraction.py --verify --audio-dir "E:\SonicLens\data\raw\fsd50k_pilot"
```

---

## 7-Zip Syntax Notes (`7z x` vs `7z e` and `@pilot_filelist.txt`)

- **`7z x` (Extract with full paths):** Preserves the internal archive directory (`FSD50K.dev_audio/`), writing files to `<output_dir>\FSD50K.dev_audio\<clip_id>.wav`.
- **`7z e` (Extract without directory paths):** Strips internal directories and writes files flat into `<output_dir>\<clip_id>.wav`.
- **`-o<dir>`:** Specifies the output directory. **Note:** There must be **no space** between `-o` and the path (quote the entire `"-o$PilotAudioDir"` argument in PowerShell).
- **`@pilot_filelist.txt`:** The `@` prefix tells 7-Zip to read a UTF-8 newline-separated list of archive member paths (`FSD50K.dev_audio/<clip_id>.wav`) to extract selectively.
- **`--verify` compatibility:** `scripts/prepare_pilot_extraction.py --verify` scans `--audio-dir` recursively for `.wav` files, so it supports both `7z e` (flat) and `7z x` (nested `FSD50K.dev_audio/`) layouts while still flagging duplicate clip IDs.

---

## Known Limitations

- **All 6 split parts must reside in the same directory:** If any of `.z01`–`.z05` or `.zip` is missing or in another folder, 7-Zip will fail to open the split archive.
- **Target `.zip`, not `.z01`:** Always pass `FSD50K.dev_audio.zip` as the archive argument to `7z`.
- **7-Zip required:** Built-in Windows `Expand-Archive` and Python's standard `zipfile` module do not natively extract multi-part `.z01`–`.z05` + `.zip` archives without first merging them.
- **Licensing:** 5 of the 60 pilot clips are `CC BY-NC 3.0` (non-commercial only), 27 are `CC BY 3.0`, and 28 are `CC0 1.0`, while FSD50K as a whole is `CC BY 4.0`. See `outputs/fsd50k_selection/ATTRIBUTION.md` for full attribution details.
