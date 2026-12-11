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
    tex_a: Option<egui::TextureHandle>, tex_b: Option<egui::TextureHandle>,
    color: bool, zoom: f32, best: String, fit: bool,
}
impl Default for App {
    fn default() -> Self {
        Self {cfg: Config::default(), json:String::new(), status:"Select an RF capture and load a base profile.".into(),
            rx:None, cancel:Arc::new(AtomicBool::new(false)), original:None,current:None,
            tex_a:None,tex_b:None,color:true,zoom:1.0,best:String::new(),fit:true}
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
        let texture=|name:&str,f:&Frame| {
            let rgb=if self.color { f.rgb.as_ref().unwrap_or(&f.gray) }else{&f.gray};
            ctx.load_texture(name,egui::ColorImage::from_rgb([f.width,f.height],rgb),egui::TextureOptions::LINEAR)
        };
        self.tex_a=self.original.as_ref().map(|f|texture("reference",f));
        self.tex_b=self.current.as_ref().map(|f|texture("candidate",f));
    }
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
                    Event::Done(r)=>{self.status=match r{Ok(())=>"Finished".into(),Err(e)=>e};done=true;}
                }
            }
        }
        if done{self.rx=None;}
        if refresh{self.refresh(ctx);}
        let busy=self.rx.is_some();
        egui::TopBottomPanel::top("inputs").show(ctx,|ui|{
            ui.heading("Tape Decode Profile Maker 0.1.0-alpha.1");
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
                if ui.checkbox(&mut self.color,"Color preview").changed(){self.refresh(ctx);}
                ui.checkbox(&mut self.fit,"Fit");
                ui.add(egui::Slider::new(&mut self.zoom,0.5..=3.0).text("Zoom"));
                ui.label(&self.best);
            });
            ui.label(&self.status);
        });
        egui::SidePanel::right("json").resizable(true).default_width(340.0).show(ctx,|ui|{
            ui.heading("Profile JSON");
            ui.label("Edit any decoder parameter, then Decode A/B.");
            egui::ScrollArea::vertical().show(ui,|ui|{
                ui.add_enabled(!busy,egui::TextEdit::multiline(&mut self.json).code_editor().desired_width(f32::INFINITY).desired_rows(35));
            });
        });
        egui::CentralPanel::default().show(ctx,|ui|{
            let w=(ui.available_width()-12.0)/2.0;
            egui::ScrollArea::both().show(ui,|ui|{
                ui.horizontal_top(|ui|{
                    for (label,tex) in [("Reference",&self.tex_a),("Candidate",&self.tex_b)]{
                        ui.vertical(|ui|{
                            ui.heading(label);
                            if let Some(t)=tex{
                                let size=t.size_vec2();let width=if self.fit{w.max(100.0)}else{size.x*self.zoom};
                                // Display a single PAL/NTSC field with doubled vertical geometry.
                                ui.add(egui::Image::new((t.id(),egui::vec2(width,width*size.y/size.x*2.0))));
                            }else{ui.label("No decoded field");}
                        });
                    }
                });
            });
        });
        if busy{ctx.request_repaint_after(std::time::Duration::from_millis(100));}
    }
}
fn main()->eframe::Result<()>{
    eframe::run_native("Tape Decode Profile Maker",eframe::NativeOptions{viewport:egui::ViewportBuilder::default().with_inner_size([1440.0,850.0]),..Default::default()},Box::new(|_|Ok(Box::new(App::default()))))
}
