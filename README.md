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

## Experimental luma FIR equalizer

The optional `--luma-fir-eq` switch enables a user-defined real FIR filter in the existing demodulated-luma FFT filter chain, before nonlinear/sub-deemphasis. No extra FFT is performed during decoding. The normal decoder constructor and existing profiles retain their original path. Without the switch, all Fir entries are ignored; Analog and Shelf entries remain unchanged.

Add exactly one Fir entry to the profile's `decoder_params.video_custom_luma_filters` array, preserving any existing Analog or Shelf entries. For example, an identity filter at the CXADC 17.8977273 MSPS input rate:

```json
{
  "kind": "Fir",
  "sample_rate_hz": 17897727.3,
  "anchor": 1,
  "taps": [0.0, 1.0, 0.0]
}
```

The example is intentionally an identity, not an optimized restoration profile. The anchor selects zero delay; smaller indices are advances and larger indices are delays. Taps are defined at the **reference RF input sample rate**, not the TBC output rate. Keep `sample_rate_hz` at the rate used to design the taps. The decoder automatically remaps the complex frequency response to the actual capture rate (`--frequency`); no profile edits are needed. At the original rate (within one part per million) the previous path is unchanged. At other rates, physical tap delays are preserved and the correction smoothly returns to unity between 80% and 100% of the lower Nyquist limit. A bounded impulse projection confines the response to the existing FFT block margins; unusually large rate ratios may produce a warning and an approximate response. All remapping work occurs at initialization, with no additional work in the decode loop. The implementation accepts 1–129 finite taps, unity DC gain, a maximum absolute tap sum of 4, and reference rates within the decoder's 2–1000 MHz range (individual formats still have their own RF bandwidth requirements). A profile calibrated to one capture chain may not give the same picture improvement on another. It rejects missing or multiple Fir entries when enabled. Raw TBC export bypasses this stage and is incompatible with the switch.

```bash
tape-decode decode \
  --profile-file custom-profile.json \
  --luma-fir-eq \
  --frequency 17.8977273 \
  --input-format flac \
  --legacy-chroma-agc \
  --luma-out decoded.tbc \
  --chroma-out decoded_chroma.tbc \
  --metadata-out decoded.tbc.json \
  capture.flac
```

The FIR response is computed at initialization and combined with the existing luma filter. It does not modify the RF or dedicated sync filter. The enabled mode is experimental: assess image quality, timing, clipping and chroma alignment on representative captures. No built-in coefficients or profiles have been changed.

### Preferred manual FIR correction

Use `--luma-fir-default` to apply the GUI's preferred manual FIR settings
on an identity seed: delay 0.250 us, even amplitude -10%, odd phase +10%.
No custom JSON profile is required. Existing Analog and Shelf filters are
preserved. The delay is rounded to a whole sample at the selected RF input
rate (10 samples at 40 MSPS, 4 at 17.8977273 MSPS), matching the GUI basis.
The resulting unity-DC FIR has coefficients -0.2 at the negative delay,
1.2 at the anchor, and zero elsewhere. The requested and effective delay
are logged. Example:

```bash
tape-decode decode \
  --profile PAL_VHS_LP \
  --luma-fir-default \
  --frequency 40 \
  --input-format flac \
  --legacy-chroma-agc \
  --luma-out decoded.tbc \
  --chroma-out decoded_chroma.tbc \
  --metadata-out decoded.tbc.json \
  input.flac
```

This switch is independent of crosshatch and does not change any built-in
profile. It conflicts with raw TBC export and `--luma-fir-eq`. A profile
containing an existing FIR is rejected rather than overwritten or stacked;
use the original `--luma-fir-eq` switch for such profiles. Omitting both
switches leaves the original decode path unchanged. The preferred values
were visually selected in the GUI; they are not a universal optimum.

## Experimental fast crosshatch removal

`--crosshatch-remove` optionally rejects narrow, line-phase-dependent crosshatch bands after TBC resampling and quantization, using the decoded chroma envelope as a confidence gate. It requires `--chroma-out`, standard PAL/NTSC VHS-like color-under geometry, and encoded (not raw) luma. It can be combined with `--luma-fir-eq`. No FFT, additional chroma decode, temporal buffering, or nested worker pool is used. Filtering runs in the existing field workers. This experimental algorithm is not identical to the standalone Crosshatch Fix; quality and throughput must be benchmarked before adopting it.

Optional object inside `decoder_params`:

```json
"crosshatch": {
  "bands": [
    {
      "center_hz": 1254000,
      "half_width_hz": 140000,
      "line_phase": 0.25,
      "line_radius": 8,
      "strength": 0.99
    }
  ],
  "chroma_threshold": 300,
  "chroma_ramp": 1500,
  "max_correction": 2500
}
```

Band frequencies are in TBC-domain Hz. Half-width is approximately the half-amplitude offset of two sliding means; line_phase is 0.25 or 0.5 cycles per field line. Radius must be an even number from 2 to 12, strength 0–1 (0 disables that band), half_width_hz 30000–500000. Up to five bands are supported. Chroma thresholds/ramp and maximum correction are in 16-bit TBC codes. Omit bands for the experimental system defaults (PAL 1.254 MHz; NTSC 40 and 80 cycles per line, approximately 0.629/1.259 MHz); an empty list disables all bands. The default global gate values are shown above. The original profiles and disabled decode path remain unchanged.

The stage preserves original chroma, timing and VITS measurements; it masks dropout neighborhoods, tapers active-area edges, and uses one final bounded subtraction from original luma. It may affect real picture detail that shares the interference's spectral and line-phase signature. NTSC defaults are provisional. No adaptive sub-deemphasis is included on this branch.

## Using in your project

The tape-decode crate hosting the main decoder can be used as a library in your Rust project. You can also use a `cdylib` to call the decoder from other languages.

## License

This project is based on vhs-decode, which is licensed under GPL-3.0. The Rust port is also licensed under GPL-3.0. See [COPYING](COPYING) for details.
