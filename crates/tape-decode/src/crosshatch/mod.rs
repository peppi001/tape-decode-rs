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
enum Prepared {Bypass,Single(Vec<u16>),Extreme(pal::Prepared)}
struct Entry {
    field:Field,meta:FieldMeta,prepared:Prepared,
    // At most two earlier same-parity fields, at offsets 2 and 4.
    past_similarity:[Option<Vec<f64>>;2],
}
struct History {loc:u64,meta:FieldMeta,prepared:Prepared}
#[derive(Default)]
struct Timings {fields:usize, prepared_count:usize, stages:[f64;5], prepare:Duration, finish:Duration, deringing:Duration, chroma:Duration}
pub struct Stream {
    paired:bool, staged:Option<(Field,FieldMeta)>, second:pal::Workspace,
    workspace:pal::Workspace,config:Config,pending:VecDeque<Entry>,history:VecDeque<History>,timings:Timings}
impl Stream {
    pub fn new(config:Config)->Self {Self{
        paired:config.extreme() && std::env::var("TAPE_DECODE_EXTREME_BATCH").as_deref()==Ok("2"),
        staged:None,second:pal::Workspace::default(),workspace:pal::Workspace::default(),config,pending:VecDeque::new(),history:VecDeque::new(),timings:Timings::default()}}
    pub fn is_empty(&self)->bool {self.staged.is_none() && self.pending.is_empty()}
    /// Average wall time spent in each restoration stage (not CPU time).
    pub fn log_timings(&self) {
        let t=&self.timings;
        if t.fields==0{return;}
        let ms=|d:Duration|d.as_secs_f64()*1000.0/t.fields as f64;
        tracing::info!("Restoration timing ({} fields, ms/field): crosshatch prepare {:.3}, temporal/merge {:.3}, deringing {:.3}, chroma alignment {:.3}",t.fields,t.prepare.as_secs_f64()*1000.0/t.prepared_count.max(t.fields) as f64,ms(t.finish),ms(t.deringing),ms(t.chroma));
        if t.prepared_count>0 {
            let [notch,analysis,spatial,detail,temporal]=t.stages.map(|s|1000.0*s/t.prepared_count as f64);
            tracing::info!("Extreme prepare ({} fields, ms/field): analysis {:.3}, notch {:.3}, spatial {:.3}, detail/mix {:.3}, temporal prep {:.3}, batch {}",t.prepared_count,analysis,notch,spatial,detail,temporal,if self.paired{2}else{1});
        }
    }
    pub fn push(&mut self,field:Field)->Result<Option<Field>> {
        let g=&self.config.geometry;let s=&self.config.settings;
        let y=field.luma();
        ensure!(y.len()==g.samples(),"Post-TBC luma field geometry mismatch");
        if s.preset!=Preset::Off||self.config.chroma.active(){
            let c=field.chroma().context("Post-TBC correction received no chroma")?;
            ensure!(c.len()==y.len(),"Post-TBC chroma field geometry mismatch");
        }
        let info=&field.inner.info;
        let meta=FieldMeta{is_first_field:info.is_first_field,is_duplicate_field:info.is_duplicate_field,
            dropouts:Dropouts{field_line:info.drop_outs.as_ref().map(|d|d.field_line.iter().map(|&v|v as usize).collect()).unwrap_or_default()}};
        if self.paired {
            if let Some(first)=self.staged.take(){
                let began=Instant::now();
                let (a,b)=rayon::join(
                    ||Self::prepare_one(&mut self.workspace,first,g,s),
                    ||Self::prepare_one(&mut self.second,(field,meta),g,s));
                self.timings.prepare+=began.elapsed();
                self.enqueue(a);
                self.enqueue(b);
            }else{
                self.staged=Some((field,meta));
            }
            // Never finish a field until its four future neighbors are ready.
            return Ok(if self.pending.len()>4 {self.pop_ready()}else{None});
        }
        let began=Instant::now();
        let prepared=match s.preset {
            Preset::Off=>Prepared::Bypass,
            Preset::PalDefault|Preset::NtscDefault=>{
                // Exact historical fast algorithm; operate on final-sequence
                // fields and unshifted chroma, before independent edge stages.
                if let Some(plan)=&self.config.fast {
                    let c=field.chroma().context("Fast crosshatch received no chroma")?;
                    let mut out=y.to_vec();
                    plan.apply(&mut out,c,g.x0,g.x1,info.drop_outs.as_ref());
                    Prepared::Single(out)
                } else {Prepared::Bypass}
            },
            Preset::PalExtreme|Preset::PalExtremeDetail=>{
                let c=field.chroma().context("Crosshatch Remover received no chroma")?;
                let protect_edges=s.preset==Preset::PalExtremeDetail;
                dsp::with_fft_gaussian(true,||Prepared::Extreme(pal::prepare_reusing(&mut self.workspace,y,c,&meta,g,s.notch,s.spatial,protect_edges)))
            },
        };
        self.timings.prepare+=began.elapsed();
        self.enqueue(Entry{field,meta,prepared,past_similarity:[None,None]});
        if self.pending.len()>(if self.config.extreme(){4}else{0}) {Ok(self.pop_ready())}else{Ok(None)}
    }
    fn prepare_one(work:&mut pal::Workspace,(field,meta):(Field,FieldMeta),g:&Geometry,s:&Settings)->Entry {
        let c=field.chroma().expect("chroma validated by push");
        let p=dsp::with_fft_gaussian(true,||pal::prepare_reusing(work,field.luma(),c,&meta,g,s.notch,s.spatial,s.preset==Preset::PalExtremeDetail));
        Entry{field,meta,prepared:Prepared::Extreme(p),past_similarity:[None,None]}
    }
    fn enqueue(&mut self,entry:Entry){
        if let Prepared::Extreme(p)=&entry.prepared {
            self.timings.prepared_count+=1;
            for (sum,seconds) in self.timings.stages.iter_mut().zip(p.stage_seconds){*sum+=seconds;}
        }
        self.pending.push_back(entry);
    }
    pub fn pop(&mut self)->Option<Field> {
        if let Some(last)=self.staged.take(){
            let began=Instant::now();
            let entry=Self::prepare_one(&mut self.workspace,last,&self.config.geometry,&self.config.settings);
            self.timings.prepare+=began.elapsed();
            self.enqueue(entry);
        }
        self.pop_ready()
    }
    fn pop_ready(&mut self)->Option<Field> {
        let Entry{mut field,meta,prepared,mut past_similarity}=self.pending.pop_front()?;
        let loc=field.inner.info.file_loc;
        let g=&self.config.geometry;let s=&self.config.settings;
        let began=Instant::now();
        let mut out=match &prepared {
            Prepared::Bypass=>field.luma().to_vec(),
            Prepared::Single(y)=>y.clone(),
            Prepared::Extreme(p)=>{
                let mut refs=Vec::new();
                // Preserve the standalone +/-2 and +/-4 same-parity rule.
                // Additionally reject discontinuous RF positions at seek/segment boundaries.
                let matches=|other:&FieldMeta,other_loc:u64,d:usize| {
                    let expected=self.config.spf.saturating_mul(d as u64);
                    other.is_first_field==meta.is_first_field&&!other.is_duplicate_field&&!meta.is_duplicate_field
                    && loc.abs_diff(other_loc).abs_diff(expected)<=self.config.spf/3
                };
                // Reuse the symmetric weights when the later field reaches
                // the front. Histories and offsets retain the original order.
                for (i,h) in self.history.iter().enumerate() {
                    let d=self.history.len()-i;
                    if (d==2||d==4)&&matches(&h.meta,h.loc,d) {
                        if let Prepared::Extreme(n)=&h.prepared {
                            // A caller can pop before all future fields have
                            // arrived; in that case calculate the missing pair.
                            past_similarity[d/2-1].get_or_insert_with(||pal::pair_similarity(p,n,d,g));
                        }
                    }
                }
                for (i,h) in self.pending.iter_mut().enumerate() {
                    let d=i+1;
                    if (d==2||d==4)&&matches(&h.meta,h.field.inner.info.file_loc,d) {
                        if let Prepared::Extreme(n)=&h.prepared {
                            h.past_similarity[d/2-1]=Some(pal::pair_similarity(p,n,d,g));
                        }
                    }
                }
                for (i,h) in self.history.iter().enumerate() {
                    let d=self.history.len()-i;
                    if (d==2||d==4)&&matches(&h.meta,h.loc,d) {
                        if let Prepared::Extreme(n)=&h.prepared {
                            refs.push((n,d,past_similarity[d/2-1].as_deref().expect("matching past pair")));
                        }
                    }
                }
                for (i,h) in self.pending.iter().enumerate() {
                    let d=i+1;
                    if (d==2||d==4)&&matches(&h.meta,h.field.inner.info.file_loc,d) {
                        if let Prepared::Extreme(n)=&h.prepared {
                            refs.push((n,d,h.past_similarity[d/2-1].as_deref().expect("matching future pair")));
                        }
                    }
                }
                dsp::with_fft_gaussian(true,||pal::finish_cached_with_strength(p,&refs,g,s.temporal))
            }
        };
        if s.preset!=Preset::Off && s.mix!=1.0 {
            for (v,&y) in out.iter_mut().zip(field.luma()) {*v=dsp::u16_round(y as f64+(*v as f64-y as f64)*s.mix);}
        }
        self.timings.finish+=began.elapsed();
        // Same order as the standalone workflow: crosshatch then edge-local
        // luma deringing. Chroma alignment is independent and runs last,
        // so it never changes the chroma confidence used by crosshatch.
        if self.config.deringing.active(){
            let began=Instant::now();
            out=deringing::correct(&out,&meta,g,self.config.deringing);
            self.timings.deringing+=began.elapsed();
        }
        if s.preset!=Preset::Off || self.config.deringing.active(){
            field.set_corrected_luma(out);
        }
        if self.config.chroma.active(){
            // The input was validated in push(); it remains unchanged until now.
            if let Some(c)=field.chroma(){
                let began=Instant::now();
                let corrected=chroma_adjust::correct(c,&meta,g,self.config.chroma);
                self.timings.chroma+=began.elapsed();
                field.set_corrected_chroma(corrected);
            }
        }
        if self.config.extreme(){
            self.history.push_back(History{loc,meta,prepared});
            if self.history.len()>4 {
                if let Some(History{prepared:Prepared::Extreme(p),..})=self.history.pop_front(){
                    if self.paired && self.workspace.retired.is_some(){self.second.retired=Some(p);}
                    else{self.workspace.retired=Some(p);}
                }
            }
        }
        self.timings.fields+=1;
        if self.timings.fields%500==0{self.log_timings();}
        Some(field)
    }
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
    fn test_field(g:&Geometry,seq:usize)->Field {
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
        let mut s=Stream::new(cfg);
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
            let mut stream=Stream::new(cfg.clone());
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
            let mut s=Stream::new(cfg);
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
        let mut stream=Stream::new(cfg);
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
            let mut stream=Stream::new(cfg);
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
