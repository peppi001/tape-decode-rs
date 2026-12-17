//! In-memory adapter of the standalone crosshatch library at 15ea03d.
//! Correction is after TBC, before either preview or export chroma decoding.
mod dsp;
mod fast;
// Retain the former FFT presets only as numerical reference tests.
#[cfg(test)]
mod ntsc;
mod pal;
mod detail;
mod settings;
mod chroma_adjust;
mod deringing;
use dsp::Shape;
pub use settings::{PalBand,PalSettings};
pub use fast::{CrosshatchBand,CrosshatchParams};
use anyhow::{ensure,Context,Result};
use serde::{Deserialize,Serialize};
use std::collections::VecDeque;
use std::time::{Duration,Instant};
use crate::{ColorSystem,DecodeRequest,DecoderSpec,LumaOutput,WriteableField};

/// Holds the final-sequence field and optional corrected samples. The original
/// picture and metadata remain intact, including NTSC output phase handling.
pub struct Field {
    pub inner: WriteableField,
    chroma_written: Option<Vec<u16>>,
    corrected_luma: Option<Vec<u16>>,
    corrected_chroma: Option<Vec<u16>>,
}
impl Field {
    pub fn new(inner: WriteableField) -> Self {
        let chroma_written=match inner.chroma_output() {
            Some(std::borrow::Cow::Owned(c))=>Some(c), _=>None,
        };
        Self{inner,chroma_written,corrected_luma:None,corrected_chroma:None}
    }
    pub fn luma(&self)->&[u16] {
        self.corrected_luma.as_deref().unwrap_or_else(||match self.inner.luma(){
            LumaOutput::Encoded(y)=>y, LumaOutput::Raw(_)=>&[],
        })
    }
    pub fn chroma(&self)->Option<&[u16]> {
        self.corrected_chroma.as_deref().or(self.chroma_written.as_deref()).or_else(||self.inner.chroma())
    }
    fn set_corrected_luma(&mut self,y:Vec<u16>){self.corrected_luma=Some(y);}
    fn set_corrected_chroma(&mut self,c:Vec<u16>){self.corrected_chroma=Some(c);}
}
pub use chroma_adjust::ChromaSettings;
pub use deringing::DeringingSettings;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum System { PAL, NTSC }
#[derive(Clone,Debug)]
struct Geometry {system:System,width:usize,height:usize,sample_rate:f64,x0:usize,x1:usize}
impl Geometry {
    fn validate(&self)->Result<()> {
        match self.system {
            System::PAL=>ensure!(self.width==1135&&self.height==313&&(self.sample_rate-17734375.0).abs()<5.0&&self.x0==185&&self.x1==1107,"Unsupported PAL crosshatch geometry"),
            System::NTSC=>ensure!(self.width==910&&(262..=263).contains(&self.height)&&(self.sample_rate-14318181.818).abs()<5.0&&(100..=200).contains(&self.x0)&&self.x1>=800&&self.x1<=self.width&&self.x1-self.x0>=650,"Unsupported NTSC crosshatch geometry")
        }
        Ok(())
    }
    fn shape(&self)->Shape {Shape{h:self.height,w:self.width}}
    fn bounds(&self)->(usize,usize){match self.system{System::PAL=>(23,310),System::NTSC=>(24,self.height-4)}}
    fn samples(&self)->usize {self.width*self.height}
}
#[derive(Clone,Debug,Default)]
struct Dropouts {field_line:Vec<usize>}
#[derive(Clone,Debug,Default)]
struct FieldMeta {is_first_field:bool,is_duplicate_field:bool,dropouts:Dropouts}
fn valid_row(meta:&FieldMeta,r:usize)->bool{
    !meta.dropouts.field_line.iter().any(|&v|r>=v.saturating_sub(2)&&r<v.saturating_add(2))
}
#[cfg(test)]
fn gate(g:&Geometry,m:&FieldMeta,i:usize)->f64{
    let r=i/g.width;let x=i%g.width;let (top,bottom)=g.bounds();
    if r<top||r>=bottom||x<g.x0||x>=g.x1||!valid_row(m,r){0.0}
    else {((x-g.x0) as f64/12.0).min(1.0)*((g.x1-x) as f64/12.0).min(1.0)}
}
#[derive(Clone,Copy,Debug,PartialEq,Eq,Deserialize,Serialize)]
#[serde(rename_all="snake_case")]
pub enum Preset {Off,PalDefault,PalExtreme,PalExtremeDetail,NtscDefault}
#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(default,deny_unknown_fields)]
pub struct Settings {
    pub preset:Preset,
    pub mix:f64,
    pub pal:PalSettings,
    pub fast:CrosshatchParams,
    pub notch:f64,
    pub spatial:f64,
    pub temporal:f64,
    pub fundamental:f64,
    pub second:f64,
}
impl Default for Settings {
    fn default()->Self {Self{preset:Preset::Off,mix:1.0,pal:PalSettings::default(),fast:CrosshatchParams::default(),notch:1.0,spatial:1.0,temporal:1.0,fundamental:1.0,second:1.0}}
}
#[derive(Clone)]
pub struct Config {settings:Settings,geometry:Geometry,spf:u64,chroma:chroma_adjust::ChromaSettings,deringing:deringing::DeringingSettings,fast:Option<std::sync::Arc<fast::CrosshatchPlan>>}
impl Config {
    /// Validate options and geometry before opening output files.
    pub fn new(mut settings:Settings,chroma:ChromaSettings,deringing:DeringingSettings,request:&DecodeRequest,spec:&DecoderSpec)->Result<Option<Self>> {
        for v in [settings.mix,settings.notch,settings.spatial,settings.temporal,settings.fundamental,settings.second] {
            ensure!((0.0..=1.0).contains(&v),"Crosshatch strength must be between 0 and 1");
        }
        settings.pal.validate()?;
        chroma.validate()?;
        deringing.validate()?;
        let cross_active=settings.preset!=Preset::Off&&settings.mix!=0.0;
        if !cross_active&&!chroma.active()&&!deringing.active(){return Ok(None)}
        ensure!(!request.rf_export_raw_tbc,"Post-TBC restoration requires encoded luma");
        if !cross_active { settings.preset=Preset::Off; }
        ensure!(!request.decode_profile.decoder_params.is_composite_color,"Post-TBC restoration requires separate luma/chroma geometry");
        let sys=&request.decode_profile.sys_params;
        let system=match sys.color_system {ColorSystem::Pal=>System::PAL,ColorSystem::Ntsc=>System::NTSC,_=>anyhow::bail!("Post-TBC restoration requires PAL or NTSC")};
        ensure!(!(cross_active||chroma.active())||(spec.decodes_chroma()&&!request.skip_chroma),"Crosshatch and Chroma Alignment need decoded chroma");
        ensure!(!cross_active||matches!((system,settings.preset),(System::PAL,Preset::PalDefault|Preset::PalExtreme|Preset::PalExtremeDetail)|(System::NTSC,Preset::NtscDefault)),
            "Crosshatch preset does not match the capture standard");
        let rate=sys.outlinelen as f64*1e6/sys.line_period;
        let x=|us:f64|->Result<usize>{Ok(usize::try_from((us*rate/1e6-1.4).round_ties_even() as i64)?)};
        let geometry=Geometry{system,width:sys.outlinelen,height:sys.frame_lines.line_count()/2+1,sample_rate:rate,x0:x(sys.active_video_us[0])?,x1:x(sys.active_video_us[1])?};
        geometry.validate()?;
        let fast=if matches!(settings.preset,Preset::PalDefault|Preset::NtscDefault) {
            ensure!(settings.pal==PalSettings::default(),
                "The old FFT pal.bands settings are not supported by fast crosshatch; use fast.bands");
            ensure!(settings.notch==1.0&&settings.spatial==1.0&&settings.temporal==1.0,
                "Notch, spatial and temporal strengths apply only to pal-extreme and pal-extreme-detail");
            let carrier=request.decode_profile.decoder_params.color_under_carrier;
            ensure!((600_000.0..=660_000.0).contains(&carrier),"Fast crosshatch requires a VHS-like color-under carrier");
            let pal=system==System::PAL;
            let mut params=settings.fast.clone();
            if pal {
                ensure!(settings.fundamental==1.0&&settings.second==1.0,
                    "Fundamental and second strengths apply only to ntsc");
            } else if params.bands.is_some() {
                ensure!(settings.fundamental==1.0&&settings.second==1.0,
                    "Use fast.bands strengths or NTSC fundamental/second multipliers, not both");
            }
            if params.bands.is_none() {
                let mut bands=fast::default_bands(pal,sys.line_period);
                if !pal {
                    bands[0].strength*=settings.fundamental as f32;
                    bands[1].strength*=settings.second as f32;
                }
                params.bands=Some(bands);
            }
            let plan=fast::CrosshatchPlan::new(geometry.width,rate,sys.line_period,pal,params.clone())?;
            tracing::info!("Fast crosshatch (no FFT): {}",serde_json::to_string(&params)?);
            plan.map(std::sync::Arc::new)
        } else {
            ensure!(settings.fast==CrosshatchParams::default(),
                "Fast crosshatch settings apply only to pal and ntsc");
            None
        };
        Ok(Some(Self{settings,geometry,spf:spec.samples_per_field(),chroma,deringing,fast}))
    }
    fn extreme(&self)->bool { matches!(self.settings.preset,Preset::PalExtreme|Preset::PalExtremeDetail) }
}
mod dsp32;
mod pal32;
type Sample=f64;
include!("stream_core.rs");
mod single_precision {
    use super::*;
    use super::pal32 as pal;
    type Sample=f32;
    include!("stream_core.rs");
}

/// Precision is fixed for the lifetime of a stream, including its history.
pub struct Stream(Precision);
enum Precision { Full(Engine), Single(single_precision::Engine) }
impl Stream {
    pub fn new(config:Config)->Self {
        let fp32=std::env::var("TAPE_DECODE_EXTREME_FP32").ok();
        let batch=std::env::var("TAPE_DECODE_EXTREME_BATCH").ok();
        Self::with_overrides(config,fp32.as_deref(),batch.as_deref())
    }
    fn with_overrides(config:Config,fp32:Option<&str>,batch:Option<&str>)->Self {
        let detail=config.settings.preset==Preset::PalExtremeDetail;
        let single=detail && fp32.unwrap_or("1")=="1";
        let paired=config.extreme() && batch.map_or(detail,|value|value=="2");
        if config.extreme(){
            tracing::info!("PAL Extreme precision: {}, batch {}",if single{"FP32"}else{"FP64"},if paired{2}else{1});
        }
        if single {
            let mut engine=single_precision::Engine::new(config);
            engine.paired=paired;
            Self(Precision::Single(engine))
        }else{
            let mut engine=Engine::new(config);
            engine.paired=paired;
            Self(Precision::Full(engine))
        }
    }
    pub fn is_empty(&self)->bool {match &self.0{Precision::Full(s)=>s.is_empty(),Precision::Single(s)=>s.is_empty()}}
    pub fn log_timings(&self){match &self.0{Precision::Full(s)=>s.log_timings(),Precision::Single(s)=>s.log_timings()}}
    pub fn push(&mut self,field:Field)->Result<Option<Field>>{match &mut self.0{Precision::Full(s)=>s.push(field),Precision::Single(s)=>s.push(field)}}
    pub fn pop(&mut self)->Option<Field>{match &mut self.0{Precision::Full(s)=>s.pop(),Precision::Single(s)=>s.pop()}}
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn factory_defaults() {
        let p=PalSettings::default();
        assert_eq!(p.bands.iter().filter(|b|b.enabled).count(),1);
        assert_eq!(p.bands[1].center_mhz,1.254);
        assert_eq!(p.bands[1].strength,0.99);
        assert_eq!(Settings::default().preset,Preset::Off);
        assert_eq!(ChromaSettings::default().horizontal_shift,-2.75);
        assert!(!ChromaSettings::default().enabled);
        assert!(!DeringingSettings::default().enabled);
    }
    pub(super) fn test_field(g:&Geometry,seq:usize)->Field {
        let info=crate::FieldInfoEntry{
            is_first_field:seq%2==1,detected_first_field:seq%2==1,is_duplicate_field:false,
            burst_start_line:0,sync_conf:100,seq_no:seq,disk_loc:seq as f32,file_loc:seq as u64*800001,
            field_phase_id:1,vits_metrics:crate::VitsMetrics{w_snr:None,b_psnr:None},drop_outs:None,decode_faults:None,
        };
        let y=vec![30000;g.samples()];
        let c=(0..g.samples()).map(|i|[40000,32767,25534,32767][(i%g.width)%4]).collect();
        Field::new(WriteableField::restoration_test_field(info,y,Some(c)))
    }
    #[test]
    fn stream_alignment_preserves_sequence_and_luma() {
        let g=Geometry{system:System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let cfg=Config{settings:Settings::default(),geometry:g.clone(),spf:800001,fast:None,
            chroma:ChromaSettings{enabled:true,..Default::default()},deringing:DeringingSettings::default()};
        let mut s=Engine::new(cfg);
        for seq in 1..=3 {
            let input=test_field(&g,seq);
            let original=input.luma().to_vec();
            let out=s.push(input).unwrap().unwrap();
            assert_eq!(out.inner.info.seq_no,seq);
            assert_eq!(out.luma(),original);
        }
        assert!(s.is_empty());
    }
    #[test]
    fn paired_extreme_keeps_order_and_flushes_odd_tail(){
        let g=Geometry{system:System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let cfg=Config{settings:Settings{preset:Preset::PalExtremeDetail,..Default::default()},geometry:g.clone(),spf:800001,
            chroma:ChromaSettings::default(),deringing:DeringingSettings::default(),fast:None};
        let run=|paired:bool|{
            let mut stream=Engine::new(cfg.clone());
            stream.paired=paired;
            let mut result=Vec::new();
            for seq in 1..=13 {
                let mut field=test_field(&g,seq);
                let y=(0..g.samples()).map(|x|(30000.0+3500.0*(x as f64*0.45+seq as f64).cos()) as u16).collect();
                field.corrected_luma=Some(y);
                field.inner.info.is_duplicate_field=seq==7;
                if let Some(f)=stream.push(field).unwrap(){result.push((f.inner.info.seq_no,f.luma().to_vec()));}
                assert!(!stream.is_empty());
            }
            while let Some(f)=stream.pop(){result.push((f.inner.info.seq_no,f.luma().to_vec()));}
            assert!(stream.is_empty());
            assert_eq!(result.len(),13);
            result
        };
        assert!(run(false)==run(true));
    }
    #[test]
    fn extreme_short_stream_flushes_every_field_in_order() {
        let g=Geometry{system:System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        for preset in [Preset::PalExtreme,Preset::PalExtremeDetail] {
            let cfg=Config{settings:Settings{preset,..Default::default()},geometry:g.clone(),spf:800001,
                chroma:ChromaSettings::default(),deringing:DeringingSettings::default(),fast:None};
            let mut s=Engine::new(cfg);
            assert!(s.push(test_field(&g,1)).unwrap().is_none());
            let out=s.pop().unwrap();
            assert_eq!(out.inner.info.seq_no,1);
            assert_eq!(out.luma().len(),g.samples());
            assert!(s.is_empty());
        }
    }
    #[test]
    fn extreme_stream_reuses_matching_pairs_without_changing_samples() {
        let g=Geometry{system:System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let cfg=Config{settings:Settings{preset:Preset::PalExtremeDetail,..Default::default()},geometry:g.clone(),spf:800001,
            chroma:ChromaSettings::default(),deringing:DeringingSettings::default(),fast:None};
        let mut stream=Engine::new(cfg);
        let c:Vec<u16>=(0..g.samples()).map(|i|[42767,32767,22767,32767][(i%g.width)%4]).collect();
        let prepared:Vec<_>=(0..2).map(|phase|{
            let y:Vec<u16>=(0..g.samples()).map(|i|(30000.0+3500.0*(i as f64*0.45+phase as f64).cos()+(i*71%300) as f64).round() as u16).collect();
            dsp::with_fft_gaussian(true,||pal::prepare_with_strength(&y,&c,&FieldMeta::default(),&g,1.0,1.0,true))
        }).collect();
        for seq in 1..=6 {
            stream.pending.push_back(Entry{field:test_field(&g,seq),
                meta:FieldMeta{is_first_field:seq%2==1,is_duplicate_field:seq==6,..Default::default()},
                prepared:Prepared::Extreme(prepared[(seq/2)%2].clone()),past_similarity:[None,None]});
        }
        let mut reused=false;
        while let Some(front)=stream.pending.front() {
            reused|=front.past_similarity.iter().any(Option::is_some);
            let expected={
                let Prepared::Extreme(p)=&front.prepared else {unreachable!()};
                let mut refs=Vec::new();
                let valid=|other:&FieldMeta,d:usize| (d==2||d==4)&&other.is_first_field==front.meta.is_first_field
                    &&!other.is_duplicate_field&&!front.meta.is_duplicate_field;
                for (i,h) in stream.history.iter().enumerate(){
                    let d=stream.history.len()-i;
                    if valid(&h.meta,d) {
                        if let Prepared::Extreme(n)=&h.prepared {refs.push((n,d));}
                    }
                }
                for (i,h) in stream.pending.iter().skip(1).enumerate(){
                    let d=i+1;
                    if valid(&h.meta,d) {
                        if let Prepared::Extreme(n)=&h.prepared {refs.push((n,d));}
                    }
                }
                pal::finish_with_strength(p,&refs,&g,1.0)
            };
            assert_eq!(stream.pop().unwrap().luma(),expected);
        }
        assert!(reused,"same-parity pairs must be reused");
    }
    #[test]
    fn fast_presets_dispatch_to_original_algorithm() {
        for (system,preset,rate,line_us,width,height,x0,x1) in [
            (System::PAL,Preset::PalDefault,17734375.0,64.0,1135,313,185,1107),
            (System::NTSC,Preset::NtscDefault,14318181.818,63.55555555555556,910,263,134,894),
        ] {
            let g=Geometry{system,width,height,sample_rate:rate,x0,x1};
            let pal=system==System::PAL;
            let frequency=if pal {1_254_000.0} else {40.0e6/line_us};
            let y:Vec<u16>=(0..g.samples()).map(|i|{
                let phase=std::f64::consts::TAU*(frequency*(i%width) as f64/rate+0.25*(i/width) as f64);
                (30000.0+1000.0*phase.cos()).round() as u16
            }).collect();
            let c:Vec<u16>=(0..g.samples()).map(|i|[40000,32767,25534,32767][(i%width)%4]).collect();
            let mut info=test_field(&g,1).inner.info;
            info.drop_outs=Some(crate::DropOuts{field_line:vec![120],startx:vec![0],endx:vec![width]});
            let plan=fast::CrosshatchPlan::new(width,rate,line_us,pal,Default::default()).unwrap().unwrap();
            let mut expected=y.clone();
            plan.apply(&mut expected,&c,x0,x1,info.drop_outs.as_ref());
            assert_ne!(expected,y);
            let cfg=Config{settings:Settings{preset,..Default::default()},geometry:g,spf:800001,
                chroma:ChromaSettings::default(),deringing:DeringingSettings::default(),fast:Some(std::sync::Arc::new(plan))};
            let mut stream=Engine::new(cfg);
            let field=Field::new(WriteableField::restoration_test_field(info,y,Some(c.clone())));
            let out=stream.push(field).unwrap().unwrap();
            assert_eq!(out.luma(),expected);
            assert_eq!(out.chroma().unwrap(),c.as_slice());
            assert!(stream.is_empty());
        }
    }
    // Independent NumPy/SciPy reference hash retained from the standalone
    // tests/filters.rs, not calculated from this implementation.
    #[test]
    fn custom_motor_crosshatch_pal_factory_reference() {
        let g=Geometry{system:System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let y:Vec<u16>=(0..g.samples()).map(|i|(28000+(i*71)%5000+(i/g.width%4)*120) as u16).collect();
        let c:Vec<u16>=(0..g.samples()).map(|i|{
            let x=i%g.width;let r=i/g.width;
            (32767+[1i32,0,-1,0][x%4]*(200+(x*19+r*17)%12000) as i32) as u16
        }).collect();
        let m=FieldMeta{dropouts:Dropouts{field_line:vec![120]},..Default::default()};
        dsp::with_fft_gaussian(true,||{
            let out=pal::correct_detail(&y,&c,&m,&g,&PalSettings::default()).0;
            let hash=out.iter().flat_map(|v|v.to_le_bytes()).fold(0xcbf29ce484222325u64,|h,b|(h^b as u64).wrapping_mul(0x100000001b3));
            assert_eq!(hash,0xe5f6aa631ab6b053);
            let mut off=PalSettings::default();
            for band in &mut off.bands {band.enabled=false;}
            assert_eq!(pal::correct_detail(&y,&c,&m,&g,&off).0,y);
        });
    }
    #[test]
    fn custom_motor_crosshatch_factory_strengths_are_exact() {
        let g=Geometry{system:System::NTSC,width:910,height:263,sample_rate:14318181.818,x0:134,x1:894};
        let y:Vec<u16>=(0..g.samples()).map(|i|(28000+(i*71%3500)) as u16).collect();
        let c:Vec<u16>=(0..g.samples()).map(|i|[43767,32767,21767,32767][i%4]).collect();
        let m=FieldMeta::default();
        dsp::with_fft_gaussian(true,||{
            assert_eq!(ntsc::correct(&y,&c,&m,&g).0,ntsc::correct_with_strength(&y,&c,&m,&g,1.0,1.0).0);
            assert_eq!(ntsc::correct_with_strength(&y,&c,&m,&g,0.0,0.0).0,y);
        });
    }
}

#[cfg(test)]
mod precision_tests;
