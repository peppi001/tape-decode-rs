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

All restoration switches are opt-in. The corrected PAL chroma gain and
track-phase selection are part of the standard decoder path and do not require
any additional switches. Existing command lines should omit the removed
`--legacy-chroma-agc` option.

```bash
tape-decode decode \
  --profile PAL_VHS_LP \
  --frequency 40 --input-format flac \
  --luma-fir-eq \
  --crosshatch pal --chroma-alignment --luma-deringing \
  --luma-out output.tbc --chroma-out output_chroma.tbc \
  --metadata-out output.tbc.json input.flac
```

### Experimental RF ghost removal

Add `--ghost-remove` to `decode` for PAL VHS at 40 MS/s with the standard
VHS RF filters. Leave it off for the original signal path. This trial targets
repeated light and dark contours beside high-contrast transitions. Compare a
short section with and without the flag before processing a whole capture.

```bash
tape-decode decode --profile PAL_VHS --frequency 40 --input-format flac \
  --ghost-remove --ire0-adjust backporch --mt-threads 5 \
  --luma-out trial.tbc --chroma-out trial_chroma.tbc \
  --metadata-out trial.tbc.json capture.flac
```

The switch applies H, protected S5, T, M1 and M2 to the shared RF stream before FM demodulation.
H corrects rising-edge overshoot. S5 estimates a phase correction from local
carrier frequency, amplitude and nearby PAL lines, with a second pass for
narrow bright contours. A low-frequency guard reduces black horizontal streaks
at unstable rising edges. T applies RF conditioning, adaptive sideband balance
and sync protection. M1 uses nearby lines and post-T quadrature to reduce
residual bright outlines. M2 detects sustained transitions across nearby PAL
lines and estimates a final RF phase correction for bright flecks and damaged
thin dark contours. It attenuates corrections for unfamiliar waveforms.
Clusters of short transitions on multiple PAL lines reduce S5, M1 and M2
corrections. The densest clusters bypass restoration to protect fine text.
M2 also checks the local carrier excursion before treating an isolated edge.
Both luma and chroma receive the result.

S5, M1 and M2 use fixed coefficients fitted to one PAL VHS recording. They can soften
real detail or overcorrect bright edges on other material. Compare moving
edges and fine highlights before committing to a full decode. The models are
built into the decoder. No Python, external model file or extra option is
needed. Use the original capture without a separate preprocessing pass.
The experimental path rounds internally to the same signed 16-bit grid as
the test captures and reports output overflow instead of silently clipping.
Other restoration switches remain independent.

For a performance trace, prefix the same decode command with
`RUST_LOG=info,ghost_remove=debug` on Linux. With no RUST_LOG override,
`decode --debug` also enables these counters. Reports are cumulative every
400 million filtered samples (500 PAL field equivalents) and at shutdown.
Read-ahead can put these counts ahead of the writer. For seekable files the next input read
overlaps filtering. Use pipeline wall for combined elapsed time, since
input and parallel wall can overlap. Decoder wait sums time blocked on RF data across MT
workers, while reader idle measures waits for demand. H (including S5), Z and T (including M1/M2) sum worker
times. FFT, IFFT and FM (including atan2) are already included in those stages.

On x86-64, ghost removal automatically tests AVX2/FMA against the host
scalar FM calculation. Missing CPU features or a failed startup check leave
the scalar implementation active. The vector path also falls back to scalar
atan2 for exceptional carrier angles and uncertain rounding. Look for
`Ghost FM` in the debug trace. For a comparison run with the same binary,
prefix the command with `TAPE_DECODE_GHOST_SCALAR=1` to force scalar FM.

### Manual FIR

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
and maximum correction 2500 ADC codes.

`--crosshatch pal-extreme` follows the V5 reference sequence. It rounds
the notch, fixed-band and adaptive results to unsigned 16-bit samples before
the next stage. Only the adaptive and temporal stages mask dropout rows.
For comparisons use the same unfiltered luma and chroma with matching metadata,
and disable any extra deringing or chroma alignment.

By default, `pal-extreme` uses FP32 for the notch, fixed bands and temporal
processing, FP64 for the adaptive pass, and prepares two fields at a time.
No environment variables are required. For comparisons, set
`TAPE_DECODE_EXTREME_FP32=0` for FP64 or `TAPE_DECODE_EXTREME_BATCH=1` for
one field at a time. Unset both variables to restore the preset defaults.

Use `--crosshatch-settings '{"mix":0.8}'` for overall strength, or
`--crosshatch-settings '{"fast":{"max_correction":2000}}'` for fast-specific
overrides (chroma_threshold, chroma_ramp, max_correction, optional bands).
Each fast band takes center_hz, half_width_hz, line_phase (0.25 or 0.5),
line_radius (even 2..12), strength (0..1). The old FFT-specific pal.bands
overrides are rejected for fast presets; use fast.bands instead. NTSC
fundamental and second scale the original band strengths when no custom
fast.bands are specified. The notch/spatial/temporal strengths apply to
`pal-extreme` only. Crosshatch and chroma alignment require chroma output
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
For tuning, use the same capture, profile, flags, and RF thread count. Normal
progress logs report decoded fields and FPS every 500 fields. Use `--debug`
to show per-stage wall time in ms/field and aggregate output queue wait. The
chroma shift-only preset uses cached horizontal interpolation coordinates,
with unchanged rounding, fades, boundaries and sample arithmetic. The
restoration-disabled path remains synchronous, as before.

### Upstream updates

The fork's primary branch is `master`, with the restoration features integrated.
The last known-good pre-merge build #32 is preserved on
`archive/video-restoration-build-32`. Scheduled upstream synchronization is
intentionally disabled. The previous experimental decoder remains available in
its historical branches; the primary branch uses the corrected PAL chroma path.

To update the primary branch in the future, fetch namazso/tape-decode-rs master,
merge it into a temporary integration branch, resolve any conflicts, and run
workspace tests and Linux/Windows/Debian builds before updating master.
Never reset master to upstream or overwrite the restoration changes.
