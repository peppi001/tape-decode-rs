use anyhow::Result;
pub trait SampleSource: Send {
    fn read(&mut self, out: &mut [f32]) -> Result<usize>;
    fn is_seekable(&self) -> bool;
    fn seek_samples(&mut self, sample: u64) -> Result<()>;
}
