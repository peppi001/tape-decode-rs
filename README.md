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

Manual FIR uses the GUI identity-seed basis (0.250 us, -10% even, +10% odd).
Override with `--fir-delay` (us), `--fir-even` and `--fir-odd` (percent).
It uses the actual RF rate, rounds the delay to an integer sample (1..64),
maintains unity DC and retains the existing analog/shelf filters. No extra
per-block FFT. Chroma and sync filters are unchanged.

Crosshatch presets: `pal`, `pal-extreme`, `ntsc`. The DSP is ported from
peppi001/tape-decode-rs-gui commit 79906aa, ultimately vhs-crosshatch-fix
15ea03d. Use `--crosshatch-settings '{"mix":0.8}'` to override factory values
(mix, pal.bands, notch, spatial, temporal, fundamental, second; strengths 0..1).
PAL default activates only 1.254 MHz (width 0.14 MHz, vertical center 0.25,
width 0.035, strength 0.99, order 4, chroma gate 300/1500). Extreme and NTSC
use the original factory settings at full strength. Crosshatch and chroma
alignment require chroma output, and a matching PAL/NTSC geometry.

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
