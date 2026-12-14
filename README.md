# tape-decode

A decoder for analog tape formats, written in Rust. Ported from the [vhs-decode](https://github.com/oyvindln/vhs-decode) project, commit [6cfd37b5](https://github.com/oyvindln/vhs-decode/commit/6cfd37b5b910a17b4cc89f88cbb117a0560a4d70).

## Installation

### From source

Use nightly Rust for best performance builds.

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

### Pre-built binaries

Pre-built binaries for x86-64 and aarch64 Windows and Linux (glibc) are available in Releases. For x86-64, ensure you use the correct one for your [CPU feature level](https://en.wikipedia.org/wiki/X86-64#Microarchitecture_levels).

## Usage

```bash
tape-decode --help
```

### Examples

**List available profiles**

```bash
tape-decode list-profiles
```

Output:

```text
405_BETAMAX
819_QUADRUPLEX
MESECAM_VHS
...
```

**Decode a 40 MHz PAL VHS tape from `capture.flac`**

```bash
tape-decode decode \
  --luma-out decoded.tbc \
  --chroma-out decoded_chroma.tbc \
  --metadata-out decoded.tbc.json \
  --profile PAL_VHS \
  --frequency 40 \
  --input-format flac \
  capture.flac
```

**Decode a 16 MHZ NTSC VHS tape from `capture.u8`, with 16 threads and 60 field per-thread offset**

```bash
tape-decode decode \
  --luma-out decoded.tbc \
  --chroma-out decoded_chroma.tbc \
  --metadata-out decoded.tbc.json \
  --profile NTSC_VHS \
  --frequency 16 \
  --mt-threads 16 \
  --mt-distance-size 60 \
  capture.u8
```

**Livestream 40 MHz PAL VHS from `/dev/cxadc0`**

```bash
cat /dev/cxadc0 \
  | tape-decode decode \
    --luma-out - \
    --profile PAL_VHS \
    --frequency 40 \
    --mt-threads 16 \
    --mt-distance-size 60 \
    - \
  | ffmpeg \
    -f rawvideo \
    -pixel_format gray16le \
    -video_size 1135x626 \
    -r 25 \
    -i - \
    -f yuv4mpegpipe \
    -filter:v "format=yuv444p" \
    - \
  | mpv -
```

## Using in your project

The tape-decode crate hosting the main decoder can be used as a library in your Rust project. You can also use a `cdylib` to call the decoder from other languages.

## License

This project is based on vhs-decode, which is licensed under GPL-3.0. The Rust port is also licensed under GPL-3.0. See [COPYING](COPYING) for details.

## Optional video restoration

All switches are opt-in. The original decode path, embedded profiles and legacy
chroma AGC are unchanged when restoration is not selected.

```bash
tape-decode decode \
  --profile PAL_VHS_LP \
  --frequency 40 --input-format flac \
  --luma-fir-eq --legacy-chroma-agc \
  --crosshatch pal --chroma-alignment --luma-deringing \
  --luma-out output.tbc --chroma-out output_chroma.tbc \
  --metadata-out output.tbc.json input.flac
```

Manual FIR uses the identity-seed basis (0.260 us target, -10% even, +10% odd).
The default delay rounds to 10 samples at 40 MSPS and 5 samples at
17.8977273 MSPS, matching the proven manual settings of 0.250 us and
0.280 us respectively. Explicit --fir-delay values retain their original meaning.
Override with `--fir-delay` (us), `--fir-even` and `--fir-odd` (percent).
It uses the actual RF rate, rounds the delay to an integer sample (1..64),
maintains unity DC and retains the existing analog/shelf filters. No extra
per-block FFT. Chroma and sync filters are unchanged.

Crosshatch presets: `pal` and `ntsc` use the original single-field
Fast Crosshatch DSP from feature/fast-crosshatch commit 62ec9a3 (no FFT).
PAL uses 1.254 MHz, 140 kHz half-width, 0.25 cycles/line, strength 0.99.
NTSC uses 40 MHz divided by the line period in microseconds (about 629.4 kHz)
and its second harmonic, half-widths 140/150 kHz, line phases 0.25/0.5,
strengths 0.85/0.90. Both use line radius 8, chroma threshold 300, ramp 1500,
and maximum correction 2500 ADC codes. `pal-extreme` retains the full
spatial/temporal DSP from the GUI (79906aa, ultimately vhs-crosshatch-fix
15ea03d), unchanged.

Use `--crosshatch-settings '{"mix":0.8}'` for overall strength, or
`--crosshatch-settings '{"fast":{"max_correction":2000}}'` for fast-specific
overrides (chroma_threshold, chroma_ramp, max_correction, optional bands).
Each fast band takes center_hz, half_width_hz, line_phase (0.25 or 0.5),
line_radius (even 2..12), strength (0..1). The old FFT-specific pal.bands
overrides are rejected for fast presets; use fast.bands instead. NTSC
fundamental and second scale the original band strengths when no custom
fast.bands are specified. The notch/spatial/temporal strengths apply to
pal-extreme only. Crosshatch and chroma alignment require chroma output
and matching PAL/NTSC geometry; fast crosshatch requires VHS-like color-under.

Chroma Alignment defaults to -2.75 TBC samples, 0% color edge enhancement,
0.6 us edge radius. Override `--chroma-shift`, `--chroma-edge-strength` (percent)
and `--chroma-edge-radius` (us). Negative shift moves color left.
Deringing presets: `--deringing-preset default|text-shadow|two-sided-text`.
Use `--deringing-settings '{"strength":0.7,"radius":20}'` for JSON overrides.
Defaults: strength 0.85, radius 20, edge_threshold 4000, detail_protection 0.5,
auto_amplitude true, rebound_fraction 0.16, fine_text false, positive_strength
0.35, negative_strength 0.85, rebound_delay 13, decay_length 28, pre_ringing
false, pre_strength 0.70, pre_delay 12, pre_radius 24, overlap false.

Post-TBC stages run after the serial/parallel decoder emits final-sequence
fields: crosshatch on unshifted chroma, deringing, then chroma alignment.
PAL Extreme keeps up to four past and four future fields, rejects duplicates
and discontinuities, and flushes at EOF. The worker stitch compares uncorrected
post-TBC fields, so restoration cannot influence stitch decisions. Field
metadata and NTSC output phase are preserved. No DNR or adaptive sub-deemphasis.

### Restoration throughput

Post-TBC correction and output writing use an ordered, bounded eight-field
pipeline with a private Rayon pool. The RF decoder's stitcher is not blocked
by each individual restoration operation. The default pool size is the number
of available logical CPUs minus the RF decoder thread count (at least one,
at most eight). Override using `--restoration-threads N` (0 = automatic).
For tuning, use the same capture, profile, flags, and RF thread count. Logs
report per-stage wall time in ms/field and aggregate output queue wait. The
chroma shift-only preset uses cached horizontal interpolation coordinates,
with unchanged rounding, fades, boundaries and sample arithmetic. The
restoration-disabled path remains synchronous, as before.

### Upstream updates

The fork's primary branch is `master`, with the restoration features integrated.
The last known-good pre-merge build #32 is preserved on
`archive/video-restoration-build-32`. Scheduled upstream synchronization is
intentionally disabled. The historical legacy-chroma workflow is manual-only
and targets its old legacy branch, not master.

To update the primary branch in the future, fetch namazso/tape-decode-rs master,
merge it into a temporary integration branch, resolve any conflicts, and run
workspace tests and Linux/Windows/Debian builds before updating master.
Never reset master to upstream or overwrite the restoration changes.

### PAL VHS chroma pipeline diagnostics (development)

Add `--chroma-debug-dir chroma_debug` to an otherwise unchanged PAL VHS decode command. Use a new or empty directory. This option only records diagnostic data; it does not change head selection, TBC, filtering, AGC or the normal TBC outputs. Keep the same thread count and decoder settings as the problematic run. Overlapping multithreaded decoders are separated by their initial input offset (`decoder_<origin>/field_<readloc>/`); use `output_info.csv`'s rounded `fileLoc` to match the output metadata. Overlap fields may have been discarded by the output stitcher.

Each binary is headerless little-endian float32 in output row-major order with the geometry in `output_info.csv`. The lock input has zero-filled line tails unless AFC is enabled. `lock_summary.csv` records starting/next track, quadrant counts and two-line coherence; `lock_lines.csv` contains the selected and both fixed-candidate burst measurements and pre-lock line locations. `output_lines.csv` records the line locations after burst timing refinement.

| File | Stage |
| --- | --- |
| 00_lock_input.f32le | Actual burst-lock TBC input before timing refinement |
| 01_tbc_under.f32le | Full color-under TBC used for picture chroma |
| 02_selected_mixed.f32le | Selected heterodyne, before final chroma filtering |
| 03_precomb.f32le | Final band-pass and deemphasis output |
| 04_postcomb.f32le | Comb output (same as precomb if disabled) |
| 05_postagc.f32le | AGC output |
| 06_postcti.f32le | Final float signal before unsigned 16-bit encoding |
| candidate_0_precomb.f32le / candidate_1_precomb.f32le | Both fixed track rotations with the current final filter, before comb/AGC |

Diagnostic candidates use the same first-row phase convention as the current detector. They are never substituted into the actual output. Dumps require about 12.8 MB per PAL field plus overlap fields; reserve several GB even for a short clip. Diagnostic I/O failures are logged and do not silently change the decode. ZIP the directory after decoding; split by decoder folder or field ranges if needed.
