//! Opt-in PAL VHS diagnostic capture. No samples or decoder state are modified.
use super::{BurstLock, DecodedField, DecoderSpec, PhaseSequenceEntry};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

pub(super) fn field_dir(spec: &DecoderSpec, field: &DecodedField, origin: u64) -> Option<PathBuf> {
    let root = spec.chroma_debug_dir.as_ref()?;
    let dir = root.join(format!("decoder_{origin:012}")).join(format!("field_{:012}", field.readloc));
    match fs::create_dir_all(&dir) {
        Ok(()) => Some(dir),
        Err(error) => {
            tracing::error!(path = %dir.display(), %error, "Cannot create chroma diagnostic field directory");
            None
        }
    }
}

fn report(path: &Path, result: io::Result<()>) {
    if let Err(error) = result {
        tracing::error!(path = %path.display(), %error, "Chroma diagnostic write failed");
    }
}

pub(super) fn samples(dir: &Path, name: &str, values: &[f32]) {
    let path = dir.join(name);
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    report(&path, fs::write(&path, bytes));
}

/// The original adjacent-line quadrant counts and signed two-line coherence
/// are both useful for diagnosing false head changes. Neither affects decoding.
fn scores(sequence: &[PhaseSequenceEntry]) -> ([usize; 4], f64) {
    let mut counts = [0; 4];
    let mut sum = 0.0;
    let mut n = 0;
    if sequence.len() > 34 {
        let middle = &sequence[16..sequence.len() - 16];
        for pair in middle.windows(2) {
            let delta = (pair[1].burst.phase - pair[0].burst.phase).rem_euclid(360.0);
            let bucket = (((delta + 45.0) / 90.0).floor() as usize) % 4;
            counts[bucket] += 1;
        }
        for pair in middle.windows(3) {
            let delta = f64::from(pair[2].burst.phase - pair[0].burst.phase);
            sum += delta.to_radians().cos();
            n += 1;
        }
    }
    (counts, if n > 0 { sum / n as f64 } else { f64::NAN })
}

pub(super) fn lock(
    dir: &Path, field: &DecodedField, selected: &BurstLock,
    candidates: &[Vec<PhaseSequenceEntry>; 2], starting_track: i64, next_track: i64,
) {
    let path = dir.join("lock_summary.csv");
    let result = (|| -> io::Result<()> {
        let mut out = BufWriter::new(File::create(&path)?);
        writeln!(out, "readloc,prelock_file_loc,starting_track,next_track,burst_start_line,candidate,q0,q90,q180,q270,two_line_coherence")?;
        for (name, seq) in [("selected", selected.phase_sequence.as_slice()),
            ("track0", candidates[0].as_slice()), ("track1", candidates[1].as_slice())] {
            let (q, coherence) = scores(seq);
            writeln!(out, "{},{:.6},{},{},{},{},{},{},{},{},{}", field.readloc,
                field.output_start_sample(), starting_track, next_track, selected.burst_start_line,
                name, q[0], q[1], q[2], q[3], coherence)?;
        }
        out.flush()
    })();
    report(&path, result);

    let path = dir.join("lock_lines.csv");
    let result = (|| -> io::Result<()> {
        let mut out = BufWriter::new(File::create(&path)?);
        writeln!(out, "row,line,prelock_input_sample,selected_phase,selected_burst_deg,selected_amplitude,selected_magnitude,selected_dc,track0_phase,track0_burst_deg,track0_amplitude,track0_magnitude,track0_dc,track1_phase,track1_burst_deg,track1_amplitude,track1_magnitude,track1_dc")?;
        for (row, entry) in selected.phase_sequence.iter().enumerate() {
            let loc = field.linelocs.as_ref().expect("valid field")[entry.line_number];
            write!(out, "{},{},{:.9}", row, entry.line_number, loc)?;
            for e in [entry, &candidates[0][row], &candidates[1][row]] {
                write!(out, ",{},{},{},{},{}", e.heterodyne_phase, e.burst.phase,
                    e.burst.amplitude, e.burst.magnitude, e.burst.dc)?;
            }
            writeln!(out)?;
        }
        out.flush()
    })();
    report(&path, result);
}

pub(super) fn output_info(dir: &Path, field: &DecodedField, spec: &DecoderSpec, shift: f64) {
    let path = dir.join("output_info.csv");
    let result = (|| -> io::Result<()> {
        let mut out = BufWriter::new(File::create(&path)?);
        writeln!(out, "readloc,fileLoc,width,rows,first_field,burst_start,burst_end,carrier_hz,shift,comb_enabled,legacy_agc,cti_mix,burst_hsync_enabled")?;
        writeln!(out, "{},{},{},{},{},{},{},{},{},{},{},{},{}", field.readloc,
            field.output_start_sample().round() as u64, field.outlinelen, field.outlinecount,
            field.is_first_field.unwrap_or(false), spec.burst_area.0, spec.burst_area.1,
            field.chroma_carrier, shift, !spec.rf_disable_comb, spec.legacy_chroma_agc,
            spec.cti_mix, !spec.rf_disable_burst_hsync)?;
        out.flush()
    })();
    report(&path, result);

    let path = dir.join("output_lines.csv");
    let result = (|| -> io::Result<()> {
        let mut out = BufWriter::new(File::create(&path)?);
        writeln!(out, "row,line,postlock_input_sample")?;
        let locations = field.linelocs.as_ref().expect("valid field");
        for (row, line) in field.output_lines().enumerate() {
            writeln!(out, "{},{},{:.9}", row, line, locations[line])?;
        }
        out.flush()
    })();
    report(&path, result);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dump_uses_little_endian_float32() {
        let dir = std::env::temp_dir().join(format!("tape-decode-chroma-debug-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        samples(&dir, "test.f32le", &[1.0, -2.0, 0.0]);
        let actual = fs::read(dir.join("test.f32le")).unwrap();
        assert_eq!(actual, [0, 0, 128, 63, 0, 0, 0, 192, 0, 0, 0, 0]);
        fs::remove_dir_all(dir).unwrap();
    }
}
