use anyhow::{bail, Context, Result};
use serde_json::{Value,json};
use std::{fs::{self,File},io::{Read,Write,Seek,SeekFrom,BufWriter},path::{Path,PathBuf},process::{Command,Stdio},sync::{atomic::{AtomicBool,Ordering},mpsc::Sender},thread,time::Duration};
use crate::{Geometry,System,preview_color::{self,Levels}};
#[derive(Clone)]
pub struct Config{
    pub decoder:String,pub input:String,pub base:String,pub base_file:String,pub rate:f64,
    pub start:f64,pub duration:f64,pub format:String,pub legacy:bool,pub crosshatch:bool,pub profile:Value,
}
impl Default for Config{
    fn default()->Self{
        let exe=std::env::current_exe().ok().and_then(|p|p.parent().map(|p|p.join(if cfg!(windows){"tape-decode.exe"}else{"tape-decode"})));
        let decoder=exe.filter(|p|p.is_file()).map(|p|p.to_string_lossy().into_owned()).unwrap_or_else(||"tape-decode".into());
        Self{decoder,input:String::new(),base:"PAL_VHS_LP".into(),base_file:String::new(),rate:40.0,start:0.0,duration:0.6,format:"flac".into(),legacy:true,crosshatch:true,profile:Value::Null}
    }
}
#[derive(Clone,Copy,PartialEq,Eq)]
pub enum Mode{Load,Preview,Optimize}
pub enum Event{Profile(String),Reference(Frame),Candidate(Frame,String,String),Status(String),Done(std::result::Result<(),String>)}
pub struct Frame{pub width:usize,pub height:usize,pub rgb:Option<Vec<u8>>,pub gray:Vec<u8>}
struct Decoded{g:Geometry,levels:Levels,fields:Vec<Value>,y:PathBuf,c:PathBuf}
fn check(cancel:&AtomicBool)->Result<()>{if cancel.load(Ordering::Relaxed){bail!("Cancelled; last accepted profile retained")}Ok(())}
fn launch(cmd:&mut Command,log:&Path,cancel:&AtomicBool)->Result<()>{
    check(cancel)?;
    let output=File::create(log)?;
    cmd.stdout(Stdio::from(output.try_clone()?)).stderr(Stdio::from(output));
    #[cfg(windows)] {use std::os::windows::process::CommandExt;cmd.creation_flags(0x08000000);}
    let mut child=cmd.spawn().context("Cannot start tape-decode")?;
    loop{
        if cancel.load(Ordering::Relaxed){let _=child.kill();let _=child.wait();bail!("Cancelled; last accepted profile retained")}
        if let Some(s)=child.try_wait()?{if !s.success(){bail!("Decoder failed: {}",fs::read_to_string(log).unwrap_or_default())}return Ok(())}
        thread::sleep(Duration::from_millis(40));
    }
}
fn send(tx:&Sender<Event>,ctx:&eframe::egui::Context,e:Event){let _=tx.send(e);ctx.request_repaint();}
fn write_profile_command(cfg:&Config,out:&Path)->Command{
    let mut cmd=Command::new(&cfg.decoder);
    cmd.arg("write-profile");
    if cfg.base_file.is_empty(){cmd.args(["--profile",&cfg.base]);}else{cmd.args(["--profile-file",&cfg.base_file]);}
    // tape-decode accepts the destination as a positional argument.
    cmd.arg("--overwrite").arg(out);
    cmd
}
fn load(cfg:&Config,dir:&Path,cancel:&AtomicBool)->Result<Value>{
    let out=dir.join("base.json");
    let mut cmd=write_profile_command(cfg,&out);
    launch(&mut cmd,&dir.join("base.log"),cancel)?;
    Ok(serde_json::from_reader(File::open(out)?)?)
}
fn extract(cfg:&Config,dir:&Path,cancel:&AtomicBool)->Result<(PathBuf,String)>{
    if !cfg.rate.is_finite()||!(2.0..=1000.0).contains(&cfg.rate)||!cfg.start.is_finite()||cfg.start<0.0||!(0.25..=2.0).contains(&cfg.duration){bail!("Invalid capture range")}
    let start=(cfg.start*cfg.rate*1e6).round() as u64;
    let count=(cfg.duration*cfg.rate*1e6).round() as u64;
    if count>200_000_000{bail!("Preview exceeds 200 million RF samples; reduce duration")}
    let path=dir.join("sample.raw");
    let mut out=BufWriter::new(File::create(&path)?);
    let mut remaining=count;
    if cfg.format=="flac"{
        let mut src=crate::flac::open(Box::new(File::open(&cfg.input)?))?;
        if start>0{src.seek_samples(start)?;}
        let mut buf=vec![0.0f32;65536];let mut bytes=Vec::with_capacity(buf.len()*4);
        while remaining>0{
            check(cancel)?;let take=remaining.min(buf.len() as u64) as usize;
            let n=src.read(&mut buf[..take])?;if n==0{break}
            bytes.clear();for v in &buf[..n]{bytes.extend_from_slice(&v.to_le_bytes());}
            out.write_all(&bytes)?;remaining-=n as u64;
        }
        out.flush()?;
        if count-remaining < (cfg.rate*1e6*0.12) as u64{bail!("Not enough RF samples at requested offset")}
        Ok((path,"f32le".into()))
    }else{
        let size=match cfg.format.as_str(){"u8"|"s8"=>1,"s16le"|"u16le"=>2,"f32le"=>4,_=>bail!("Unknown raw format")};
        let mut input=File::open(&cfg.input)?;input.seek(SeekFrom::Start(start.checked_mul(size).context("Offset overflow")?))?;
        let mut bytes=vec![0;262144];let mut left=count*size;
        while left>0{
            check(cancel)?;let take=left.min(bytes.len() as u64) as usize;let n=input.read(&mut bytes[..take])?;
            if n==0{break}out.write_all(&bytes[..n])?;left-=n as u64;
        }
        out.flush()?;
        if (count*size-left)/size < (cfg.rate*1e6*0.12) as u64{bail!("Not enough RF samples at requested offset")}
        Ok((path,cfg.format.clone()))
    }
}
fn has_fir(p:&Value)->bool{p.pointer("/decoder_params/video_custom_luma_filters").and_then(Value::as_array).is_some_and(|a|a.iter().any(|f|f["kind"]=="Fir"))}
fn decode(cfg:&Config,p:&Value,dir:&Path,input:&Path,format:&str,name:&str,cancel:&AtomicBool)->Result<Decoded>{
    let profile=dir.join(format!("{name}.json"));let y=dir.join(format!("{name}.tbc"));let c=dir.join(format!("{name}_chroma.tbc"));let m=dir.join(format!("{name}.tbc.json"));
    fs::write(&profile,serde_json::to_vec(p)?)?;
    let mut cmd=Command::new(&cfg.decoder);
    cmd.arg("decode").arg("--profile-file").arg(profile).arg("--frequency").arg(cfg.rate.to_string())
       .args(["--input-format",format,"--ire0-adjust","backporch","--mt-threads","0","--overwrite"])
       .arg("--luma-out").arg(&y).arg("--chroma-out").arg(&c).arg("--metadata-out").arg(&m);
    if cfg.legacy{cmd.arg("--legacy-chroma-agc");}if cfg.crosshatch{cmd.arg("--crosshatch-remove");}
    if has_fir(p){cmd.arg("--luma-fir-eq");}
    cmd.arg(input);launch(&mut cmd,&dir.join(format!("{name}.log")),cancel)?;
    let meta:Value=serde_json::from_reader(File::open(m)?)?;let v=&meta["videoParameters"];
    let integer=|k:&str|->Result<usize>{Ok(v[k].as_u64().with_context(||format!("Missing {k}"))? as usize)};
    let num=|k:&str|->Result<f64>{v[k].as_f64().with_context(||format!("Missing {k}"))};
    let system=match v["system"].as_str(){Some("PAL")=>System::PAL,Some("NTSC")=>System::NTSC,_=>bail!("Only PAL and NTSC preview are supported")};
    let g=Geometry{system,width:integer("fieldWidth")?,height:integer("fieldHeight")?,sample_rate:num("sampleRate")?,x0:integer("activeVideoStart")?,x1:integer("activeVideoEnd")?};
    if g.width>2048||g.height>1024||g.height<32||g.x0>=g.x1||g.x1>g.width{bail!("Invalid TBC geometry")}
    let levels=Levels{black:num("black16bIre")?,white:num("white16bIre")?,burst_start:Some(integer("colourBurstStart")?),burst_end:Some(integer("colourBurstEnd")?)};
    if levels.white<=levels.black{bail!("Invalid video levels")}
    let fields=meta["fields"].as_array().context("Missing fields")?.clone();
    if fields.len()<6{bail!("Too few decoded fields; use a longer sample")}
    let expected=(g.samples()*2) as u64*fields.len() as u64;
    if fs::metadata(&y)?.len()!=expected||fs::metadata(&c)?.len()!=expected{bail!("TBC size does not match metadata")}
    Ok(Decoded{g,levels,fields,y,c})
}
fn read_field(path:&Path,n:usize,index:usize)->Result<Vec<u16>>{
    let mut f=File::open(path)?;f.seek(SeekFrom::Start((n*index*2) as u64))?;let mut bytes=vec![0;n*2];f.read_exact(&mut bytes)?;
    Ok(bytes.chunks_exact(2).map(|p|u16::from_le_bytes([p[0],p[1]])).collect())
}
fn compatible(a:&Decoded,b:&Decoded)->bool{
    a.g.width==b.g.width&&a.g.height==b.g.height&&a.g.x0==b.g.x0&&a.g.x1==b.g.x1&&a.fields.len()==b.fields.len()&&
    a.fields.iter().zip(&b.fields).all(|(x,y)|x["isFirstField"]==y["isFirstField"]&&x["isDuplicateField"]==y["isDuplicateField"]&&match(x["fileLoc"].as_f64(),y["fileLoc"].as_f64()){(Some(x),Some(y))=>(x-y).abs()<4.0,_=>false})
}
fn frame(d:&Decoded,index:usize)->Result<Frame>{
    let g=d.g;let y=read_field(&d.y,g.samples(),index)?;let c=read_field(&d.c,g.samples(),index)?;
    let (top,bottom)=g.bounds();let mut active=Vec::new();for r in top..bottom{active.extend_from_slice(&y[r*g.width+g.x0..r*g.width+g.x1]);}
    let mut gray=Vec::with_capacity(active.len()*3);
    for &v in &active{let u=((v as f64-d.levels.black)/(d.levels.white-d.levels.black)*255.0).round().clamp(0.0,255.0) as u8;gray.extend([u;3]);}
    let rgb=preview_color::decode(&g,d.levels,&c,&active,&active).map(|p|p.original_rgb);
    Ok(Frame{width:g.x1-g.x0,height:bottom-top,rgb,gray})
}
#[derive(Clone)]
struct Edge{r:usize,x:usize,sign:f64,lo:f64,hi:f64}
fn avg(row:&[u16],a:usize,b:usize)->f64{row[a..b].iter().map(|&v|v as f64).sum::<f64>()/(b-a) as f64}
fn edges(d:&Decoded,i:usize)->Result<Vec<Edge>>{
    let g=d.g;let data=read_field(&d.y,g.samples(),i)?;let (top,bottom)=g.bounds();let mut out=Vec::new();
    let scale=d.levels.white-d.levels.black;
    for r in (top..bottom).step_by(2){
        let row=&data[r*g.width..(r+1)*g.width];let mut x=g.x0+32;
        while x+32<g.x1{
            let lo=avg(row,x-28,x-18);let hi=avg(row,x+18,x+28);let diff=hi-lo;
            let stable=(avg(row,x-32,x-28)-lo).abs()+(avg(row,x+28,x+32)-hi).abs();
            let grad=(row[x+2] as f64-row[x-2] as f64)*diff.signum();
            if diff.abs()>0.12*scale&&stable<diff.abs()*0.10&&grad>diff.abs()*0.25{
                // Require a coherent edge across adjacent lines, not isolated noise.
                let next=&data[(r+1)*g.width..(r+2)*g.width];
                if (avg(next,x+18,x+28)-avg(next,x-28,x-18))*diff.signum()>diff.abs()*0.55{
                    out.push(Edge{r,x,sign:diff.signum(),lo,hi});x+=32;continue
                }
            }x+=2;
        }
    }
    Ok(out)
}
fn score(d:&Decoded,i:usize,edges:&[Edge])->Result<f64>{
    let data=read_field(&d.y,d.g.samples(),i)?;let mut sum=0.0;
    for e in edges{
        let row=&data[e.r*d.g.width..(e.r+1)*d.g.width];let x=e.x;
        let span=(e.hi-e.lo).abs();let mut ring=0.0;
        for j in 5..18{
            ring+=((row[x-j] as f64-e.lo)/span).powi(2)+((row[x+j] as f64-e.hi)/span).powi(2);
        }
        let slope=(row[x+2] as f64-row[x-2] as f64)*e.sign/span;
        let midpoint=(row[x] as f64-(e.lo+e.hi)*0.5)/span;
        let plateau=((avg(row,x-28,x-18)-e.lo)/span).powi(2)+((avg(row,x+18,x+28)-e.hi)/span).powi(2);
        sum+=ring/26.0+0.12*(0.6-slope).max(0.0).powi(2)+0.04*midpoint.powi(2)+0.5*plateau;
    }
    Ok(sum/edges.len().max(1) as f64)
}
fn candidate(base:&Value,rate:f64,delay:usize,even:f64,odd:f64)->Result<Value>{
    let mut p=base.clone();let dp=p.get_mut("decoder_params").and_then(Value::as_object_mut).context("Missing decoder_params")?;
    let filters=dp.entry("video_custom_luma_filters").or_insert(json!([]));if filters.is_null(){*filters=json!([]);}
    let a=filters.as_array_mut().context("Invalid custom filter list")?;
    a.retain(|v|v["kind"]!="Fir");
    let mut taps=vec![0.0;delay*2+1];taps[0]=even-odd;taps[delay]=1.0-2.0*even;taps[2*delay]=even+odd;
    a.push(json!({"kind":"Fir","sample_rate_hz":rate*1e6,"anchor":delay,"taps":taps}));
    Ok(p)
}
fn without_fir(mut p:Value)->Value{
    if let Some(a)=p.pointer_mut("/decoder_params/video_custom_luma_filters").and_then(Value::as_array_mut){a.retain(|v|v["kind"]!="Fir");}p
}
pub fn run(cfg:Config,mode:Mode,cancel:&AtomicBool,tx:&Sender<Event>,ctx:&eframe::egui::Context)->Result<()>{
    let tmp=tempfile::tempdir()?;let dir=tmp.path();
    if mode==Mode::Load{let p=load(&cfg,dir,cancel)?;send(tx,ctx,Event::Profile(serde_json::to_string_pretty(&p)?));return Ok(())}
    send(tx,ctx,Event::Status("Extracting bounded RF sample...".into()));
    let (input,format)=extract(&cfg,dir,cancel)?;
    let reference_profile=load(&cfg,dir,cancel)?;
    send(tx,ctx,Event::Status("Decoding reference...".into()));
    let reference=decode(&cfg,&reference_profile,dir,&input,&format,"reference",cancel)?;
    let index=reference.fields.len()/2;
    send(tx,ctx,Event::Reference(frame(&reference,index)?));
    let initial=decode(&cfg,&cfg.profile,dir,&input,&format,"initial",cancel)?;
    if !compatible(&reference,&initial){bail!("Candidate field positions differ from reference; A/B comparison rejected")}
    send(tx,ctx,Event::Candidate(frame(&initial,index)?,String::new(),"Initial profile".into()));
    if mode==Mode::Preview{return Ok(())}
    // Reference edge locations stay fixed. Search on one field and validate
    // on a separate same-parity field. Never accept a worse validation score.
    let train=index.saturating_sub(2);let valid=index+2;
    let e1=edges(&initial,train)?;let e2=edges(&initial,valid)?;
    if e1.len()<20||e2.len()<20{bail!("Too few reliable edges for automatic optimization")}
    let start1=score(&initial,train,&e1)?;let start2=score(&initial,valid,&e2)?;
    let mut best=start1;let mut best_valid=start2;
    let base=without_fir(cfg.profile.clone());
    let mut candidates=vec![base.clone()];
    for us in [0.12,0.25,0.45,0.7]{
        let d=(us*cfg.rate).round().clamp(1.0,64.0) as usize;
        for (even,odd) in [(-0.035,0.0),(0.035,0.0),(0.0,-0.05),(0.0,0.05),(-0.025,-0.05),(-0.025,0.05)]{
            candidates.push(candidate(&base,cfg.rate,d,even,odd)?);
        }
    }
    let total=candidates.len();
    for (i,p) in candidates.into_iter().enumerate(){
        check(cancel)?;
        send(tx,ctx,Event::Status(format!("FIR trial {}/{}",i+1,total)));
        let trial=decode(&cfg,&p,dir,&input,&format,"trial",cancel)?;
        if !compatible(&initial,&trial){continue}
        let s1=score(&trial,train,&e1)?;let s2=score(&trial,valid,&e2)?;
        if s1<best*0.995&&s2<=best_valid&&s2<start2*0.995{
            best=s1;best_valid=s2;
            send(tx,ctx,Event::Candidate(frame(&trial,index)?,serde_json::to_string_pretty(&p)?,format!("Edge score: {:.2}% / validation {:.2}% of initial",100.0*best/start1.max(1e-12),100.0*best_valid/start2.max(1e-12))));
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn write_profile_uses_positional_destination(){
        let mut cfg=Config::default();
        cfg.base="PAL_VHS_LP".into();
        let out=Path::new("base profile.json");
        let args=|cfg:&Config|{
            write_profile_command(cfg,out).get_args().map(|a|a.to_string_lossy().into_owned()).collect::<Vec<_>>()
        };
        assert_eq!(args(&cfg),["write-profile","--profile","PAL_VHS_LP","--overwrite","base profile.json"].map(str::to_owned).to_vec());
        cfg.base_file="custom profile.json".into();
        assert_eq!(args(&cfg),["write-profile","--profile-file","custom profile.json","--overwrite","base profile.json"].map(str::to_owned).to_vec());
    }
    #[test]fn candidate_unity_dc(){
        let p=candidate(&json!({"decoder_params":{"video_custom_luma_filters":null}}),40.0,28,-0.025,0.05).unwrap();
        let f=&p["decoder_params"]["video_custom_luma_filters"][0];
        let taps=f["taps"].as_array().unwrap();assert_eq!(taps.len(),57);
        assert!((taps.iter().map(|v|v.as_f64().unwrap()).sum::<f64>()-1.0).abs()<1e-12);
        assert_eq!(f["sample_rate_hz"],40000000.0);
    }
}
