use anyhow::{bail, Context, Result};
use serde_json::{Value,json};
use std::{fs::{self,File},io::{Read,Write,Seek,SeekFrom,BufWriter},path::{Path,PathBuf},process::{Command,Stdio},sync::{atomic::{AtomicBool,Ordering},mpsc::Sender},thread,time::Duration};
use crate::{Geometry,System,preview_color::{self,Levels}};
#[derive(Clone)]
pub struct Config{
    pub decoder:String,pub input:String,pub base:String,pub base_file:String,pub rate:f64,
    pub start:f64,pub duration:f64,pub format:String,pub legacy:bool,pub crosshatch:bool,pub profile:Value,
    pub exporter:String,pub ffmpeg:String,pub export_args:String,pub export_color:bool,
}
impl Default for Config{
    fn default()->Self{
        let exe=std::env::current_exe().ok().and_then(|p|p.parent().map(|p|p.join(if cfg!(windows){"tape-decode.exe"}else{"tape-decode"})));
        let decoder=exe.filter(|p|p.is_file()).map(|p|p.to_string_lossy().into_owned()).unwrap_or_else(||"tape-decode".into());
        Self{decoder,input:String::new(),base:"PAL_VHS_LP".into(),base_file:String::new(),rate:40.0,start:0.0,duration:0.6,format:"flac".into(),legacy:true,crosshatch:true,profile:Value::Null,
            exporter:tool_path("tbc-video-export"),ffmpeg:tool_path("ffmpeg"),export_args:String::new(),export_color:true}
    }
}
fn tool_path(name:&str)->String{
    let filename=if cfg!(windows){format!("{name}.exe")}else{name.to_owned()};
    std::env::current_exe().ok().and_then(|p|p.parent().map(|p|p.join(&filename))).filter(|p|p.is_file())
        .map(|p|p.to_string_lossy().into_owned()).unwrap_or(filename)
}
fn raw_size(format:&str)->Result<u64>{
    Ok(match format{"u8"|"s8"=>1,"s16le"|"u16le"=>2,"f32le"=>4,_=>bail!("Unknown raw format")})
}
// FLAC STREAMINFO stores a 36-bit total sample count independently of its
// nominal audio clock, which often is only a placeholder on RF captures.
pub fn sample_count(input:&str,format:&str)->Result<Option<u64>>{
    let mut file=File::open(input)?;
    if format!="flac"{return Ok(Some(file.metadata()?.len()/raw_size(format)?))}
    let mut header=[0u8;42];file.read_exact(&mut header)?;
    if &header[..4]!=b"fLaC"||header[4]&127!=0||header[5..8]!=[0,0,34]{bail!("Missing FLAC STREAMINFO")}
    let packed=u64::from_be_bytes(header[18..26].try_into().unwrap());
    let count=packed&0xF_FFFF_FFFF;
    Ok((count!=0).then_some(count))
}
#[derive(Clone,Copy,PartialEq,Eq)]
pub enum Mode{Load,Preview,Optimize}
pub enum Event{Profile(String),Reference(Frame),Candidate(Frame,String,String),Status(String),Summary(String),Done(std::result::Result<(),String>)}
pub struct Frame{pub width:usize,pub height:usize,pub rgb:Option<RgbFrame>,pub gray:Vec<u8>,pub color_error:Option<String>}
pub struct RgbFrame{pub width:usize,pub height:usize,pub pixels:Vec<u8>}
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
fn ppm(bytes:&[u8])->Result<RgbFrame>{
    // FFmpeg P6 PPM header; consume exactly one separator after maxval,
    // never discard binary pixels that happen to be whitespace.
    let mut i=0;
    let mut token=||->Result<&[u8]>{
        loop{
            while i<bytes.len()&&bytes[i].is_ascii_whitespace(){i+=1;}
            if bytes.get(i)!=Some(&b'#'){break}
            while i<bytes.len()&&bytes[i]!=b'\n'{i+=1;}
        }
        let start=i;
        while i<bytes.len()&&!bytes[i].is_ascii_whitespace(){i+=1;}
        if start==i{bail!("Incomplete PPM header")}
        Ok(&bytes[start..i])
    };
    if token()?!=b"P6"{bail!("Expected binary RGB PPM")}
    let width:usize=std::str::from_utf8(token()?)?.parse()?;
    let height:usize=std::str::from_utf8(token()?)?.parse()?;
    if token()?!=b"255"||width==0||height==0||width>4096||height>4096{bail!("Unsupported RGB image geometry")}
    if !bytes.get(i).is_some_and(|b|b.is_ascii_whitespace()){bail!("Missing PPM delimiter")}
    if bytes.get(i..i+2)==Some(b"\r\n"){i+=2;}else{i+=1;}
    if bytes.len()-i!=width*height*3{bail!("Incorrect PPM pixel count")}
    Ok(RgbFrame{width,height,pixels:bytes[i..].to_vec()})
}
fn export_rgb(cfg:&Config,d:&Decoded,index:usize,cancel:&AtomicBool)->Result<RgbFrame>{
    let dir=d.y.parent().context("Missing TBC parent")?;
    let stem=d.y.file_stem().context("Missing TBC name")?.to_string_lossy();
    let video=dir.join(format!("{stem}-preview.mkv"));
    let image=dir.join(format!("{stem}-preview.ppm"));
    // Never accidentally display an old result from a previous trial.
    for p in [&video,&image]{
        if p.exists(){fs::remove_file(p)?;}
    }
    // Export the entire short excerpt so temporal color decoding gets
    // context on both sides. Use the same exporter/settings as final export.
    let mut cmd=Command::new(&cfg.exporter);
    cmd.arg("--overwrite").arg("--no-progress");
    // One argument per line, so paths with spaces require no shell quoting.
    for arg in cfg.export_args.lines().map(str::trim).filter(|s|!s.is_empty()){cmd.arg(arg);}
    cmd.arg(&d.y).arg(&video);
    launch(&mut cmd,&dir.join(format!("{stem}-export.log")),cancel).context("Final color export failed (check tbc-video-export and its dependencies)")?;
    if !video.is_file(){bail!("Expected MKV output from tbc-video-export; use an MKV export profile")}
    // Pair first/second fields, accounting for an initial orphan second field.
    let offset=usize::from(d.fields.first().and_then(|v|v["isFirstField"].as_bool())==Some(false));
    let frame_index=index.saturating_sub(offset)/2;
    let mut ff=Command::new(&cfg.ffmpeg);
    ff.args(["-hide_banner","-loglevel","error","-y","-i"]).arg(&video)
        .arg("-vf").arg(format!("select=eq(n\\,{frame_index})"))
        .args(["-frames:v","1","-an","-c:v","ppm","-pix_fmt","rgb24","-f","image2","-update","1"]).arg(&image);
    launch(&mut ff,&dir.join(format!("{stem}-rgb.log")),cancel).context("FFmpeg RGB preview failed")?;
    ppm(&fs::read(image)?)
}
fn frame(cfg:&Config,d:&Decoded,index:usize,cancel:&AtomicBool)->Result<Frame>{
    let g=d.g;let y=read_field(&d.y,g.samples(),index)?;
    let (top,bottom)=g.bounds();let mut active=Vec::new();for r in top..bottom{active.extend_from_slice(&y[r*g.width+g.x0..r*g.width+g.x1]);}
    let mut gray=Vec::with_capacity(active.len()*3);
    for &v in &active{let u=((v as f64-d.levels.black)/(d.levels.white-d.levels.black)*255.0).round().clamp(0.0,255.0) as u8;gray.extend([u;3]);}
    let (rgb,color_error)=if cfg.export_color{
        match export_rgb(cfg,d,index,cancel){
            Ok(rgb)=>(Some(rgb),None),
            Err(e)=>{check(cancel)?;(None,Some(format!("{e:#}")))}
        }
    }else{(None,None)};
    Ok(Frame{width:g.x1-g.x0,height:bottom-top,rgb,gray,color_error})
}
#[derive(Clone)]
struct Edge{r:usize,x:usize,sign:f64,lo:f64,hi:f64,slope:f64,midpoint:f64}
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
                    // Align the reference edge to its half-height crossing.
                    // Freeze the location for every candidate, so a shift
                    // cannot masquerade as a ringing improvement.
                    let mid=(lo+hi)*0.5;
                    let center=(x-4..=x+4).min_by(|&a,&b|
                        (row[a] as f64-mid).abs().total_cmp(&(row[b] as f64-mid).abs())).unwrap();
                    let slope=(row[center+2] as f64-row[center-2] as f64)*diff.signum()/diff.abs();
                    if center>=g.x0+32&&center+32<g.x1&&slope>0.20{
                        out.push(Edge{r,x:center,sign:diff.signum(),lo,hi,slope,midpoint:(row[center] as f64-mid)/diff.abs()});
                        x+=32;continue
                    }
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
        // Penalize loss of the actual reference slope and displacement
        // from the original crossing, rather than demanding arbitrary sharpening.
        sum+=ring/26.0+0.30*(e.slope*0.98-slope).max(0.0).powi(2)
            +0.10*(midpoint-e.midpoint).powi(2)+0.5*plateau;
    }
    Ok(sum/edges.len().max(1) as f64)
}
// Measure coherent horizontal detail, not raw high-frequency energy.
 // Average four adjacent field lines and correlate horizontal gradients
 // between successive groups. Incoherent noise contributes much less than
 // structure; a four-line average also suppresses alternating crosshatch.
 // Use fixed 32x20 tiles and the strongest reference quartile at each scale.
const DETAIL_LAGS:[usize;4]=[1,2,4,8];
#[derive(Debug)]
struct DetailScale{lag:usize,tiles:Vec<(usize,f64)>}
#[derive(Debug)]
struct DetailReference{width:usize,groups:usize,scales:Vec<DetailScale>}
fn detail_plane(g:Geometry,data:&[u16],scale:f64)->(usize,usize,Vec<f64>){
    let (top,bottom)=g.bounds();
    let w=g.x1-g.x0;
    let groups=(bottom-top)/20*5;
    let mut plane=vec![0.0;w*groups];
    for r in 0..groups{
        for x in 0..w{
            plane[r*w+x]=(0..4).map(|j|data[(top+r*4+j)*g.width+g.x0+x] as f64).sum::<f64>()/(4.0*scale);
        }
    }
    (w,groups,plane)
}
fn tile_coherence(plane:&[f64],w:usize,groups:usize,lag:usize)->Vec<f64>{
    if w<=lag||groups<5{return Vec::new()}
    let cols=(w-lag)/32;
    let mut out=Vec::with_capacity(cols*(groups/5));
    for r in 0..groups/5{
        for c in 0..cols{
            let mut s=0.0;
            for dy in 0..4{
                let y=(r*5+dy)*w;
                for x in c*32..c*32+32{
                    let a=plane[y+x+lag]-plane[y+x];
                    let b=plane[y+w+x+lag]-plane[y+w+x];
                    s+=a*b;
                }
            }
            out.push(s);
        }
    }
    out
}
fn quantile(mut data:Vec<f64>,fraction:f64)->f64{
    if data.is_empty(){return 1.0}
    data.sort_by(f64::total_cmp);
    data[((data.len()-1) as f64*fraction).floor() as usize]
}
fn detail_reference(g:Geometry,data:&[u16],scale:f64)->DetailReference{
    let (width,groups,plane)=detail_plane(g,data,scale);
    let scales=DETAIL_LAGS.into_iter().map(|lag|{
        let energy=tile_coherence(&plane,width,groups,lag);
        let threshold=quantile(energy.clone(),0.75).max(0.002);
        let tiles=energy.into_iter().enumerate().filter(|&(_,v)|v>=threshold).collect();
        DetailScale{lag,tiles}
    }).collect();
    DetailReference{width,groups,scales}
}
#[derive(Clone,Copy,Debug)]
struct DetailCheck{global_min:f64,local_min:f64,global_max:f64,ok:bool}
fn check_detail(reference:&DetailReference,g:Geometry,data:&[u16],scale:f64)->DetailCheck{
    let (w,groups,plane)=detail_plane(g,data,scale);
    let mut result=DetailCheck{global_min:1.0,local_min:1.0,global_max:1.0,ok:true};
    if w!=reference.width||groups!=reference.groups{result.ok=false;return result}
    let mut measured=0;
    for s in &reference.scales{
        if s.tiles.len()<8{continue}
        measured+=1;
        let energy=tile_coherence(&plane,w,groups,s.lag);
        let mut sum=0.0;let mut baseline=0.0;let mut local=Vec::with_capacity(s.tiles.len());
        for &(i,v) in &s.tiles{
            let b=energy[i];
            sum+=b;baseline+=v;local.push((b/v).max(0.0).sqrt());
        }
        let global=(sum/baseline).max(0.0).sqrt();
        let lower=quantile(local,0.10);
        // Hard acceptance guard, not a weighted objective that can be
        // traded away for a better edge score. Slight band-specific
        // attenuation is allowed, but not widespread detail loss.
        let local_floor=match s.lag{1|2=>0.70,4=>0.80,_=>0.88};
        let global_floor=if s.lag<=2{0.95}else{0.96};
        result.ok&=global>=global_floor&&global<=1.20&&lower>=local_floor;
        result.global_min=result.global_min.min(global);
        result.local_min=result.local_min.min(lower);
        result.global_max=result.global_max.max(global);
    }
    // A flat or nearly blank scene cannot validate texture preservation.
    result.ok&=measured>=3;
    result
}
fn edge_retention(d:&Decoded,index:usize,edges:&[Edge])->Result<(f64,f64)>{
    let data=read_field(&d.y,d.g.samples(),index)?;
    let ratios:Vec<f64>=edges.iter().map(|e|{
        let row=&data[e.r*d.g.width..(e.r+1)*d.g.width];
        (row[e.x+2] as f64-row[e.x-2] as f64)*e.sign/((e.hi-e.lo).abs()*e.slope)
    }).collect();
    Ok((quantile(ratios.clone(),0.50),quantile(ratios,0.10)))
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
// Add a unity-DC even/odd basis to the current best FIR. The
// coefficients accumulate across delays: this is not a three-tap
// replacement search. Preserve the reference rate of imported FIRs.
fn perturb(profile:&Value,rate:f64,us:f64,even:f64,odd:f64)->Result<Option<Value>>{
    let existing=profile.pointer("/decoder_params/video_custom_luma_filters")
        .and_then(Value::as_array).and_then(|a|a.iter().find(|f|f["kind"]=="Fir"));
    let (reference,anchor,taps)=if let Some(f)=existing{
        let r=f["sample_rate_hz"].as_f64().context("Missing FIR reference rate")?;
        let a=f["anchor"].as_u64().context("Missing FIR anchor")? as usize;
        let t=f["taps"].as_array().context("Missing FIR taps")?.iter()
            .map(|v|v.as_f64().context("Invalid FIR tap")).collect::<Result<Vec<_>>>()?;
        if t.is_empty()||t.len()>129||a>=t.len()||!r.is_finite()||r<=0.0{bail!("Invalid existing FIR")}
        (r,a,t)
    }else{(rate*1e6,0,vec![1.0])};
    let d=(us*reference/1e6).round().clamp(1.0,64.0) as usize;
    let left=anchor.max(d);let right=(taps.len()-1-anchor).max(d);
    if left+right+1>129{return Ok(None)}
    let mut result=vec![0.0;left+right+1];
    let start=left-anchor;
    result[start..start+taps.len()].copy_from_slice(&taps);
    result[left-d]+=even-odd;result[left]-=2.0*even;result[left+d]+=even+odd;
    let dc=result.iter().sum::<f64>();result[left]+=1.0-dc;
    // Keep correction energy bounded. The decoder also validates L1 <= 4.
    let correction=result.iter().enumerate().map(|(i,&v)|(v-if i==left{1.0}else{0.0}).abs()).sum::<f64>();
    if correction>1.0||result.iter().map(|v|v.abs()).sum::<f64>()>4.0{return Ok(None)}
    let mut p=without_fir(profile.clone());
    let dp=p.get_mut("decoder_params").and_then(Value::as_object_mut).context("Missing decoder_params")?;
    let a=dp.entry("video_custom_luma_filters").or_insert(json!([]));
    if a.is_null(){*a=json!([])}
    a.as_array_mut().context("Invalid custom filter list")?.push(json!({"kind":"Fir","sample_rate_hz":reference,"anchor":left,"taps":result}));
    Ok(Some(p))
}
fn y_difference(a:&Decoded,b:&Decoded,index:usize)->Result<String>{
    let x=read_field(&a.y,a.g.samples(),index)?;let y=read_field(&b.y,b.g.samples(),index)?;
    let (top,bottom)=a.g.bounds();let mut changed=0usize;let mut total=0usize;let mut sum=0u64;let mut max=0u16;
    for r in top..bottom{for i in a.g.x0..a.g.x1{
        let j=r*a.g.width+i;let diff=x[j].abs_diff(y[j]);
        total+=1;changed+=usize::from(diff!=0);sum+=diff as u64;max=max.max(diff);
    }}
    let ire=100.0/(a.levels.white-a.levels.black);
    Ok(format!("Y change: {:.2}% samples, mean {:.3} IRE, peak {:.3} IRE",
        100.0*changed as f64/total.max(1) as f64, sum as f64/total.max(1) as f64*ire,max as f64*ire))
}
fn ratio(v:f64,base:f64)->f64{v/base.max(1e-12)}
fn accepted(train:f64,valid:f64,base_train:f64,base_valid:f64,best:f64)->bool{
    // Permit a balanced tradeoff relative to the previous best, but never
    // accept a candidate that fails to improve either original field.
    let a=ratio(train,base_train);let b=ratio(valid,base_valid);
    a<0.999&&b<0.999&&(a+b)*0.5<best-0.0005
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
    send(tx,ctx,Event::Reference(frame(&cfg,&reference,index,cancel)?));
    let initial=decode(&cfg,&cfg.profile,dir,&input,&format,"initial",cancel)?;
    if !compatible(&reference,&initial){bail!("Candidate field positions differ from reference; A/B comparison rejected")}
    send(tx,ctx,Event::Candidate(frame(&cfg,&initial,index,cancel)?,String::new(),"Initial profile".into()));
    if mode==Mode::Preview{return Ok(())}
    // Include the displayed field in training; use two surrounding
    // same-parity fields for validation, with frozen reference edges.
    let train=index;
    let v1=index.saturating_sub(2);let v2=index+2;
    let e1=edges(&initial,train)?;let ev1=edges(&initial,v1)?;let ev2=edges(&initial,v2)?;
    if e1.len()<20||ev1.len()+ev2.len()<40{
        send(tx,ctx,Event::Summary(format!("No FIR change: insufficient reliable edges (preview {}, validation {}). Choose a segment with strong contours.",e1.len(),ev1.len()+ev2.len())));
        return Ok(())
    }
    let measure=|d:&Decoded|->Result<(f64,f64)>{
        let a=score(d,train,&e1)?;
        let b=(score(d,v1,&ev1)?*ev1.len() as f64+score(d,v2,&ev2)?*ev2.len() as f64)/(ev1.len()+ev2.len()) as f64;
        Ok((a,b))
    };
    let fields=[train,v1,v2];
    let detail_refs=fields.iter().map(|&i|{
        let data=read_field(&initial.y,initial.g.samples(),i)?;
        Ok(detail_reference(initial.g,&data,initial.levels.white-initial.levels.black))
    }).collect::<Result<Vec<_>>>()?;
    let (start1,start2)=measure(&initial)?;
    if start1<=1e-12||start2<=1e-12{
        send(tx,ctx,Event::Summary("No FIR change: reference edge error is already negligible.".into()));return Ok(())
    }
    let mut best=1.0;let mut best_train=1.0;let mut best_valid=1.0;
    let mut best_profile=cfg.profile.clone();
    let mut tested=0usize;let mut rejected_sync=0usize;let mut rejected_detail=0usize;let mut improved=0usize;
    let mut best_measured:Option<(f64,f64)>=None;
    let mut last_diff=String::new();let mut last_detail=String::new();
    // Try removing an imported FIR, then accumulate corrections around
    // the best profile over a coarse and fine coordinate search.
    // 1 + 6*8 + 4*4 = at most 65 native decode trials.
    let stages=[(0.12,0.035),(0.25,0.035),(0.45,0.035),(0.70,0.035),(0.95,0.025),(1.2,0.02),
        (0.12,0.012),(0.25,0.012),(0.45,0.012),(0.70,0.012)];
    let mut plans:Vec<(f64,f64,f64)>=vec![(0.0,0.0,0.0)];
    for (i,(delay,step)) in stages.into_iter().enumerate(){
        for (even,odd) in [(-1.0,0.0),(1.0,0.0),(0.0,-1.0),(0.0,1.0),(-0.5,-1.0),(-0.5,1.0),(0.5,-1.0),(0.5,1.0)].into_iter().take(if i<6{8}else{4}){
            plans.push((delay,step*even,step*odd));
        }
    }
    let total=plans.len();
    let mut stage_seed=best_profile.clone();let mut prev_delay=-1.0;let mut prev_step_group=0usize;
    for (i,(delay,even,odd)) in plans.into_iter().enumerate(){
        check(cancel)?;
        let group=if i==0{0}else if i<=48{1}else{2};
        if delay!=prev_delay||group!=prev_step_group{stage_seed=best_profile.clone();prev_delay=delay;prev_step_group=group;}
        let p=if i==0{without_fir(cfg.profile.clone())}else{
            match perturb(&stage_seed,cfg.rate,delay,even,odd)?{Some(p)=>p,None=>continue}
        };
        if p==cfg.profile||p==best_profile{continue}
        send(tx,ctx,Event::Status(format!("FIR trial {}/{} | tested {} | accepted {} | alignment rejects {} | detail rejects {} | best edge error {:.2}% / {:.2}%",
            i+1,total,tested,improved,rejected_sync,rejected_detail,100.0*best_train,100.0*best_valid)));
        let trial=decode(&cfg,&p,dir,&input,&format,"trial",cancel)?;
        tested+=1;
        if !compatible(&initial,&trial){rejected_sync+=1;continue}
        let (s1,s2)=measure(&trial)?;
        let (r1,r2)=(ratio(s1,start1),ratio(s2,start2));
        if best_measured.is_none_or(|(a,b)|r1+r2<a+b){best_measured=Some((r1,r2));}
        if accepted(s1,s2,start1,start2,best){
            // Evaluate the actual native decoded candidate on each field,
            // not an approximation of the FIR response. Reject even if the
            // edge-error score is excellent whenever structure is lost.
            let mut min_detail=1.0_f64;let mut min_local=1.0_f64;
            let mut min_slope=1.0_f64;let mut detail_ok=true;
            for (j,&idx) in fields.iter().enumerate(){
                let data=read_field(&trial.y,trial.g.samples(),idx)?;
                let q=check_detail(&detail_refs[j],trial.g,&data,trial.levels.white-trial.levels.black);
                let ed=match j{0=>&e1,1=>&ev1,_=>&ev2};
                let (median,lower)=edge_retention(&trial,idx,ed)?;
                min_detail=min_detail.min(q.global_min);min_local=min_local.min(q.local_min);
                min_slope=min_slope.min(median);
                detail_ok&=q.ok&&median>=0.97&&lower>=0.85&&median<=1.20;
            }
            if !detail_ok{rejected_detail+=1;continue}
            last_detail=format!("Coherent detail >= {:.1}% | local >= {:.1}% | median edge slope >= {:.1}%",
                100.0*min_detail,100.0*min_local,100.0*min_slope);
            best=(r1+r2)*0.5;best_train=r1;best_valid=r2;best_profile=p.clone();improved+=1;
            last_diff=y_difference(&initial,&trial,index)?;
            let info=format!("Accepted {} | edge-score improvement {:.2}% / validation {:.2}% | {} | {}",improved,100.0*(1.0-r1),100.0*(1.0-r2),last_detail,last_diff);
            send(tx,ctx,Event::Candidate(frame(&cfg,&trial,index,cancel)?,serde_json::to_string_pretty(&p)?,info));
        }
    }
    let summary=if improved==0{
        let detail=best_measured.map(|(a,b)|format!(" Best measured edge error {:.2}% / validation {:.2}% of input.",100.0*a,100.0*b)).unwrap_or_else(||" No aligned candidates could be measured.".into());
        format!("No FIR change: {} tested, {} alignment rejects, {} detail rejects, 0 accepted. Original profile retained.{}",tested,rejected_sync,rejected_detail,detail)
    }else{
        format!("FIR complete: {} tested, {} accepted, {} alignment rejects, {} detail rejects. Edge-score improvement {:.2}% / validation {:.2}%. {} | {}",tested,improved,rejected_sync,rejected_detail,100.0*(1.0-best_train),100.0*(1.0-best_valid),last_detail,last_diff)
    };
    send(tx,ctx,Event::Summary(summary));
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
    #[test]fn flac_sample_count_uses_all_36_bits(){
        let mut f=tempfile::NamedTempFile::new().unwrap();
        let mut h=[0u8;42];h[..4].copy_from_slice(b"fLaC");h[7]=34;
        let count=0x9_1234_5678u64;
        h[18..26].copy_from_slice(&((48000u64<<44)|count).to_be_bytes());
        f.write_all(&h).unwrap();f.flush().unwrap();
        assert_eq!(sample_count(f.path().to_str().unwrap(),"flac").unwrap(),Some(count));
    }
    #[test]fn ppm_preserves_first_pixel_whitespace(){
        let mut p=b"P6\n# test\n2 1\n255\n".to_vec();p.extend([10,32,255,1,2,3]);
        let rgb=ppm(&p).unwrap();assert_eq!((rgb.width,rgb.height),(2,1));assert_eq!(rgb.pixels,[10,32,255,1,2,3]);
    }
    #[test]fn accumulates_multiple_physical_delays(){
        let base=json!({"decoder_params":{"video_custom_luma_filters":null}});
        let a=perturb(&base,40.0,0.12,-0.05,0.03).unwrap().unwrap();
        let b=perturb(&a,40.0,0.7,0.02,-0.04).unwrap().unwrap();
        let f=&b["decoder_params"]["video_custom_luma_filters"][0];
        let taps=f["taps"].as_array().unwrap();let center=f["anchor"].as_u64().unwrap() as usize;
        assert_eq!(center,28);
        assert!(taps[center-5].as_f64().unwrap().abs()>0.01);
        assert!(taps[center+28].as_f64().unwrap().abs()>0.01);
        assert!((taps.iter().map(|v|v.as_f64().unwrap()).sum::<f64>()-1.0).abs()<1e-12);
        let c=perturb(&b,17.8977273,0.25,0.02,0.0).unwrap().unwrap();
        assert_eq!(c["decoder_params"]["video_custom_luma_filters"][0]["sample_rate_hz"],40000000.0);
    }
    #[test]fn acceptance_requires_both_baselines_to_improve(){
        assert!(!accepted(0.8,1.01,1.0,1.0,1.0));
        assert!(!accepted(1.0,0.8,1.0,1.0,1.0));
        assert!(accepted(0.8,0.9,1.0,1.0,1.0));
        assert!(!accepted(0.8,0.9,1.0,1.0,0.84));
    }
    #[test]fn coherent_detail_guard_rejects_blur_and_preserves_identity(){
        let g=Geometry{system:System::PAL,width:1135,height:313,sample_rate:17734375.0,x0:185,x1:1107};
        let mut a=vec![0u16;g.samples()];
        for r in 0..g.height{
            for x in 0..g.width{
                let phase=x as f64*0.8;
                let signal=phase.sin()*3500.0+(x as f64*0.24).sin()*4500.0;
                a[r*g.width+x]=(30000.0+signal) as u16;
            }
        }
        let scale=44672.0;
        let reference=detail_reference(g,&a,scale);
        assert!(check_detail(&reference,g,&a,scale).ok);
        let mut blurred=a.clone();
        for r in 0..g.height{
            for x in 4..g.width-4{
                let sum=(x-4..=x+4).map(|j|a[r*g.width+j] as u32).sum::<u32>();
                blurred[r*g.width+x]=(sum/9) as u16;
            }
        }
        let q=check_detail(&reference,g,&blurred,scale);
        assert!(!q.ok&&q.global_min<0.90,"{q:?}");
    }
    #[test]fn candidate_unity_dc(){
        let p=candidate(&json!({"decoder_params":{"video_custom_luma_filters":null}}),40.0,28,-0.025,0.05).unwrap();
        let f=&p["decoder_params"]["video_custom_luma_filters"][0];
        let taps=f["taps"].as_array().unwrap();assert_eq!(taps.len(),57);
        assert!((taps.iter().map(|v|v.as_f64().unwrap()).sum::<f64>()-1.0).abs()<1e-12);
        assert_eq!(f["sample_rate_hz"],40000000.0);
    }
}
