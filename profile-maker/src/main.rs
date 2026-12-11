#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]
mod flac;
mod reader;
mod preview_color;
mod engine;
use eframe::egui;
use std::{sync::{Arc, atomic::{AtomicBool, Ordering}, mpsc}, thread};
use engine::{Config, Event, Frame};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum System { PAL, NTSC }
#[derive(Clone, Copy, Debug)]
struct Geometry { system: System, width: usize, height: usize, sample_rate: f64, x0: usize, x1: usize }
impl Geometry {
    fn bounds(&self) -> (usize, usize) {
        (if self.system == System::PAL {24} else {20}, self.height - if self.system == System::PAL {3} else {4})
    }
    fn samples(&self) -> usize { self.width * self.height }
}

struct App {
    cfg: Config, json: String, status: String, rx: Option<mpsc::Receiver<Event>>,
    cancel: Arc<AtomicBool>, original: Option<Frame>, current: Option<Frame>,
    tex_a: Option<egui::TextureHandle>, tex_b: Option<egui::TextureHandle>, tex_diff:Option<egui::TextureHandle>,
    color: bool, zoom: f32, best: String, fit: bool,
    split:f32,view:u8, timeline_key:(String,String),samples:Option<u64>,timeline_error:String,
    shown_start:Option<f64>, pending_seek:bool, color_error:String, duration_override:f64,
}
impl Default for App {
    fn default() -> Self {
        Self {cfg: Config::default(), json:String::new(), status:"Select an RF capture and load a base profile.".into(),
            rx:None, cancel:Arc::new(AtomicBool::new(false)), original:None,current:None,
            tex_a:None,tex_b:None,tex_diff:None,color:true,zoom:1.0,best:String::new(),fit:true,
            split:0.5,view:0,timeline_key:(String::new(),String::new()),samples:None,timeline_error:String::new(),
            shown_start:None,pending_seek:false,color_error:String::new(),duration_override:0.0}
    }
}
impl App {
    fn start(&mut self, ctx: &egui::Context, mode: engine::Mode) {
        if self.rx.is_some(){return}
        let mut cfg=self.cfg.clone();
        if mode != engine::Mode::Load {
            match serde_json::from_str(&self.json) {
                Ok(p)=>cfg.profile=p, Err(e)=>{self.status=format!("Invalid profile JSON: {e}");return}
            }
        }
        if mode!=engine::Mode::Load{
            cfg.export_color=self.color;
            self.original=None;self.current=None;self.tex_a=None;self.tex_b=None;self.tex_diff=None;
            self.color_error.clear();self.shown_start=Some(cfg.start);
        }
        let (tx,rx)=mpsc::channel();
        self.rx=Some(rx);
        self.cancel=Arc::new(AtomicBool::new(false));
        let cancel=self.cancel.clone();
        let ctx=ctx.clone();
        self.status="Working...".into();
        self.best.clear();
        thread::spawn(move||{
            let result=engine::run(cfg,mode,&cancel,&tx,&ctx);
            let _=tx.send(Event::Done(result.map_err(|e|format!("{e:#}"))));
            ctx.request_repaint();
        });
    }
    fn refresh(&mut self,ctx:&egui::Context){
        let use_color=self.color&&match (&self.original,&self.current){
            (Some(a),Some(b))=>match (&a.rgb,&b.rgb){(Some(a),Some(b))=>a.width==b.width&&a.height==b.height,_=>false},_=>false
        };
        self.color_error=if self.color{
            self.original.as_ref().and_then(|f|f.color_error.clone()).or_else(||self.current.as_ref().and_then(|f|f.color_error.clone())).or_else(||{
                match (&self.original,&self.current){
                    (Some(a),Some(b))=>match (&a.rgb,&b.rgb){
                        (Some(a),Some(b)) if a.width!=b.width||a.height!=b.height=>Some("Exported image dimensions differ; cannot overlay color frames.".into()),
                        _=>None,
                    },_=>None,
                }
            }).unwrap_or_default()
        }else{String::new()};
        let texture=|name:&str,f:&Frame| {
            let (size,pixels)=if use_color{
                let rgb=f.rgb.as_ref().unwrap();([rgb.width,rgb.height],&rgb.pixels)
            }else{([f.width,f.height],&f.gray)};
            ctx.load_texture(name,egui::ColorImage::from_rgb(size,pixels),egui::TextureOptions::LINEAR)
        };
        self.tex_a=self.original.as_ref().map(|f|texture("reference",f));
        self.tex_b=self.current.as_ref().map(|f|texture("candidate",f));
        self.tex_diff=match (&self.original,&self.current){
            (Some(a),Some(b)) if a.width==b.width&&a.height==b.height=>{
                let pixels:Vec<u8>=a.gray.iter().zip(&b.gray).map(|(&x,&y)|x.abs_diff(y).saturating_mul(8)).collect();
                Some(ctx.load_texture("Y difference x8",egui::ColorImage::from_rgb([a.width,a.height],&pixels),egui::TextureOptions::NEAREST))
            },_=>None,
        };
    }
}
fn timecode(t:f64)->String{
    let ms=(t.max(0.0)*1000.0).round() as u64;
    format!("{:02}:{:02}:{:02}.{:03}",ms/3_600_000,ms/60_000%60,ms/1000%60,ms%1000)
}
fn file_row(ui:&mut egui::Ui,label:&str,path:&mut String) {
    ui.horizontal(|ui|{
        ui.label(label);ui.add(egui::TextEdit::singleline(path).desired_width(460.0));
        if ui.button("Browse").clicked(){if let Some(p)=rfd::FileDialog::new().pick_file(){*path=p.to_string_lossy().into_owned();}}
    });
}
impl eframe::App for App {
    fn update(&mut self,ctx:&egui::Context,_:&mut eframe::Frame){
        let mut refresh=false;let mut done=false;
        if let Some(rx)=&self.rx {
            while let Ok(event)=rx.try_recv(){
                match event{
                    Event::Profile(s)=>self.json=s,
                    Event::Reference(f)=>{self.original=Some(f);refresh=true;}
                    Event::Candidate(f,s,info)=>{self.current=Some(f);self.best=info;if !s.is_empty(){self.json=s;}refresh=true;}
                    Event::Status(s)=>self.status=s,
                    Event::Summary(s)=>{self.status=s.clone();self.best=s;}
                    Event::Done(r)=>{self.status=match r{Ok(()) if self.status.starts_with("FIR complete:")||self.status.starts_with("No FIR change:")=>self.status.clone(),Ok(())=>"Finished".into(),Err(e)=>e};done=true;}
                }
            }
        }
        if done{self.rx=None;}
        if refresh{self.refresh(ctx);}
        let busy=self.rx.is_some();
        let mut seek=false;
        egui::TopBottomPanel::top("inputs").show(ctx,|ui|{
            ui.heading("Tape Decode Profile Maker 0.1.0-alpha.4");
            ui.add_enabled_ui(!busy,|ui|{
                file_row(ui,"Decoder",&mut self.cfg.decoder);
                file_row(ui,"RF capture",&mut self.cfg.input);
                ui.horizontal(|ui|{
                    ui.label("RF MSPS");ui.add(egui::DragValue::new(&mut self.cfg.rate).speed(0.1).range(2.0..=1000.0));
                    ui.label("Start (s)");ui.add(egui::DragValue::new(&mut self.cfg.start).speed(0.1).range(0.0..=1e7));
                    ui.label("Duration (s)");ui.add(egui::DragValue::new(&mut self.cfg.duration).speed(0.1).range(0.25..=2.0));
                    egui::ComboBox::from_id_salt("format").selected_text(&self.cfg.format).show_ui(ui,|ui|{
                        for f in ["flac","s16le","u16le","u8","s8","f32le"]{ui.selectable_value(&mut self.cfg.format,f.into(),f);}
                    });
                    ui.checkbox(&mut self.cfg.legacy,"Legacy chroma AGC");
                    ui.checkbox(&mut self.cfg.crosshatch,"Crosshatch");
                });
                let key=(self.cfg.input.clone(),self.cfg.format.clone());
                if key!=self.timeline_key{
                    self.timeline_key=key;self.samples=None;self.timeline_error.clear();self.duration_override=0.0;self.pending_seek=false;
                    self.cfg.start=0.0;
                    if !self.cfg.input.is_empty(){match engine::sample_count(&self.cfg.input,&self.cfg.format){
                        Ok(Some(n))=>self.samples=Some(n),Ok(None)=>self.timeline_error="FLAC total sample count unknown; enter capture length override for timeline.".into(),
                        Err(e)=>self.timeline_error=format!("Timeline unavailable: {e}"),
                    }}
                }
                if !self.cfg.input.is_empty(){
                    ui.horizontal(|ui|{
                        ui.label("Capture length override (s; 0 = automatic)");
                        ui.add(egui::DragValue::new(&mut self.duration_override).speed(1.0).range(0.0..=1e7));
                    });
                }
                let total=if self.duration_override>0.0{Some(self.duration_override)}else{self.samples.map(|n|n as f64/(self.cfg.rate*1e6))};
                if let Some(total)=total{
                    let end=(total-self.cfg.duration).max(0.0);
                    self.cfg.start=self.cfg.start.clamp(0.0,end);
                    ui.horizontal(|ui|{
                        ui.label(timecode(self.cfg.start));
                        let response=ui.add_sized([ui.available_width().max(120.0)-120.0,20.0],egui::Slider::new(&mut self.cfg.start,0.0..=end).show_value(false));
                        if response.changed(){self.pending_seek=true;}
                        if self.pending_seek&&(response.drag_stopped()||(!response.is_pointer_button_down_on()&&response.changed())){
                            self.pending_seek=false;seek=true;
                        }
                        ui.label(timecode(total));
                    });
                }else if !self.timeline_error.is_empty(){ui.label(&self.timeline_error);}
                ui.collapsing("Final color export settings",|ui|{
                    file_row(ui,"tbc-video-export",&mut self.cfg.exporter);
                    file_row(ui,"FFmpeg",&mut self.cfg.ffmpeg);
                    ui.label("Optional export arguments, one token per line (MKV output; same settings as final export).");
                    ui.add(egui::TextEdit::multiline(&mut self.cfg.export_args).desired_rows(3));
                });
                ui.horizontal(|ui|{
                    ui.label("Built-in profile");ui.text_edit_singleline(&mut self.cfg.base);
                    if ui.button("Load built-in").clicked(){self.cfg.base_file.clear();self.start(ctx,engine::Mode::Load);}
                    if ui.button("Open JSON").clicked(){if let Some(p)=rfd::FileDialog::new().add_filter("JSON",&["json"]).pick_file(){self.cfg.base_file=p.to_string_lossy().into_owned();self.start(ctx,engine::Mode::Load);}}
                    if ui.button("Decode A/B").clicked(){self.start(ctx,engine::Mode::Preview);}
                    if ui.button("Auto FIR").clicked(){self.start(ctx,engine::Mode::Optimize);}
                });
            });
            ui.horizontal(|ui|{
                if ui.add_enabled(busy,egui::Button::new("Stop")).clicked(){self.cancel.store(true,Ordering::Relaxed);self.status="Stopping...".into();}
                if ui.add_enabled(!self.json.is_empty(),egui::Button::new("Save JSON")).clicked(){
                    if let Some(p)=rfd::FileDialog::new().set_file_name("optimized-profile.json").save_file(){
                        self.status=match serde_json::from_str::<serde_json::Value>(&self.json).map_err(|e|e.to_string()).and_then(|v|std::fs::write(p,serde_json::to_string_pretty(&v).unwrap()).map_err(|e|e.to_string())){Ok(())=>"Profile saved".into(),Err(e)=>e};
                    }
                }
                if ui.add_enabled(!busy,egui::Checkbox::new(&mut self.color,"Final export color")).changed(){
                    self.refresh(ctx);
                    if self.color&&self.original.as_ref().is_some_and(|f|f.rgb.is_none()){seek=true;}
                }
                ui.selectable_value(&mut self.view,0,"Split");
                ui.selectable_value(&mut self.view,1,"Reference");
                ui.selectable_value(&mut self.view,2,"Candidate");
                ui.selectable_value(&mut self.view,3,"Y Difference ×8");
                ui.checkbox(&mut self.fit,"Fit");
                ui.add(egui::Slider::new(&mut self.zoom,0.5..=3.0).text("Zoom"));
            });
            if !self.best.is_empty()&&self.best!=self.status{ui.label(&self.best);}
            if self.view==0{ui.add(egui::Slider::new(&mut self.split,0.0..=1.0).text("Reference / candidate"));}
            ui.label(&self.status);
            if let Some(t)=self.shown_start{ui.label(format!("Preview excerpt starts at {}",timecode(t)));}
            if self.color&&!self.color_error.is_empty(){
                ui.colored_label(egui::Color32::YELLOW,"Final color unavailable — both images use Y-only. Expand for details.");
                ui.collapsing("Color export error",|ui|{ui.label(&self.color_error);});
            }
        });
        if seek&&!busy&&!self.json.is_empty(){self.start(ctx,engine::Mode::Preview);}
        egui::SidePanel::right("json").resizable(true).default_width(340.0).show(ctx,|ui|{
            ui.heading("Profile JSON");
            ui.label("Edit any decoder parameter, then Decode A/B.");
            egui::ScrollArea::vertical().show(ui,|ui|{
                ui.add_enabled(!busy,egui::TextEdit::multiline(&mut self.json).code_editor().desired_width(f32::INFINITY).desired_rows(35));
            });
        });
        egui::CentralPanel::default().show(ctx,|ui|{
            let available=ui.available_size();
            egui::ScrollArea::both().drag_to_scroll(self.view!=0).show(ui,|ui|{
                if let (Some(a),Some(b))=(&self.tex_a,&self.tex_b){
                    let color=self.color&&self.original.as_ref().is_some_and(|f|f.rgb.is_some())&&self.current.as_ref().is_some_and(|f|f.rgb.is_some())&&self.color_error.is_empty();
                    let aspect=if self.view==3{self.tex_diff.as_ref().map(|d|d.size_vec2().x/(d.size_vec2().y*2.0)).unwrap_or(4.0/3.0)}else if color{4.0/3.0}else{a.size_vec2().x/(a.size_vec2().y*2.0)};
                    let width=if self.fit{available.x.min(available.y*aspect).max(80.0)}else{a.size_vec2().x*self.zoom};
                    let size=egui::vec2(width,width/aspect);
                    ui.horizontal(|ui|{ui.label("Reference");ui.add_space((width-150.0).max(0.0));ui.label("Candidate");});
                    let (rect,response)=ui.allocate_exact_size(size,egui::Sense::click_and_drag());
                    let uv=egui::Rect::from_min_max(egui::pos2(0.0,0.0),egui::pos2(1.0,1.0));
                    if self.view==0{
                        if response.dragged()||response.clicked(){if let Some(pos)=response.interact_pointer_pos(){self.split=((pos.x-rect.left())/rect.width()).clamp(0.0,1.0);}}
                        let x=rect.left()+rect.width()*self.split;
                        ui.painter().image(b.id(),rect,uv,egui::Color32::WHITE);
                        let left=egui::Rect::from_min_max(rect.min,egui::pos2(x,rect.bottom()));
                        ui.painter().with_clip_rect(left.intersect(ui.clip_rect())).image(a.id(),rect,uv,egui::Color32::WHITE);
                        ui.painter().line_segment([egui::pos2(x,rect.top()),egui::pos2(x,rect.bottom())],egui::Stroke::new(1.5,egui::Color32::WHITE));
                    }else if self.view==3{
                        if let Some(d)=&self.tex_diff{ui.painter().image(d.id(),rect,uv,egui::Color32::WHITE);}
                    }else{
                        ui.painter().image(if self.view==1{a.id()}else{b.id()},rect,uv,egui::Color32::WHITE);
                    }
                }else{ui.label("Decode A/B to display matched images.");}
            });
        });
        if busy{ctx.request_repaint_after(std::time::Duration::from_millis(100));}
    }
}
fn main()->eframe::Result<()>{
    eframe::run_native("Tape Decode Profile Maker",eframe::NativeOptions{viewport:egui::ViewportBuilder::default().with_inner_size([1440.0,850.0]),..Default::default()},Box::new(|_|Ok(Box::new(App::default()))))
}
