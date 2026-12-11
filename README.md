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

The example is intentionally an identity, not an optimized restoration profile. The anchor selects zero delay; smaller indices are advances and larger indices are delays. Taps are at the **RF input sample rate**, not the TBC output rate. The implementation accepts 1–129 finite taps, unity DC gain, a maximum absolute tap sum of 4, and requires the configured sample rate to match the capture within one part per million. It rejects missing or multiple Fir entries when enabled. Raw TBC export bypasses this stage and is incompatible with the switch.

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

## Experimental adaptive sub-deemphasis

`--adaptive-subdeemp` optionally refines the existing sub-deemphasis output, independently of `--luma-fir-eq`. It requires a profile with sub-deemphasis enabled (e.g. PAL_VHS_LP), or explicit `--subdeemp`. It does not work with raw TBC export. Without the new switch, the original sub-deemphasis algorithm and all profiles are unchanged. Strength zero is also an exact bypass.

The refinement uses local residual RMS, an expanded edge detector, short-lag correlation to protect periodic detail, and a local RF-envelope confidence gate. It attenuates only the retained high-frequency component, with a bounded correction toward the local mean. These are conservative heuristics, not a guaranteed separation of noise and fine detail. No additional FFT is required, but the optional mode performs extra local statistics and can slow decoding. No default profile is changed.

Optional tuning object inside `decoder_params.nonlinear`:

```json
"adaptive_subdeemp": {
  "strength": 0.45,
  "window_us": 1.25,
  "noise_floor_ire": 0.30,
  "noise_ceiling_ire": 5.0,
  "edge_threshold_ire": 6.0,
  "coherence_threshold": 0.75,
  "max_correction_ire": 2.5
}
```

All fields are optional; the example gives the defaults. Ranges: strength 0–1, window_us 0.5–2 (half-window), noise_floor_ire 0.05–3, noise_ceiling_ire 1–15 and greater than twice the floor, edge_threshold_ire 2–20, coherence_threshold 0.50–0.95, max_correction_ire 0.1–8. Parameters are read only for an explicitly enabled stage. The RF and dedicated sync filter are unchanged, but indirect timing/level/chroma differences are possible when the stage is active. Verify quality and speed on representative captures.

## Using in your project

The tape-decode crate hosting the main decoder can be used as a library in your Rust project. You can also use a `cdylib` to call the decoder from other languages.

## License

This project is based on vhs-decode, which is licensed under GPL-3.0. The Rust port is also licensed under GPL-3.0. See [COPYING](COPYING) for details.
