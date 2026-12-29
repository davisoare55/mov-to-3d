using System;
using System.IO;
using System.IO.Compression;
using System.Security.Cryptography;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Collections.Generic;
using System.Threading.Tasks;
using System.Windows.Forms;
// The first window: opens the studio at once when it is installed, installs it when it is not.
public class Pill:Button {
 public bool quiet;bool over;
 public Pill(){SetStyle(ControlStyles.UserPaint|ControlStyles.AllPaintingInWmPaint|ControlStyles.OptimizedDoubleBuffer,true);Cursor=Cursors.Hand;}
 protected override void OnMouseEnter(EventArgs e){over=true;base.OnMouseEnter(e);Invalidate();}
 protected override void OnMouseLeave(EventArgs e){over=false;base.OnMouseLeave(e);Invalidate();}
 protected override void OnPaint(PaintEventArgs e){
 var g=e.Graphics;g.Clear(Parent.BackColor);g.SmoothingMode=SmoothingMode.AntiAlias;
 var fill=quiet?(over?Color.FromArgb(53,53,53):Color.FromArgb(42,42,42)):(over?Color.FromArgb(156,240,219):Start.Mint);
 int d=Height-1;
 using(var p=new GraphicsPath())using(var b=new SolidBrush(fill)){
 p.AddArc(0,0,d,d,90,180);p.AddArc(Width-1-d,0,d,d,270,180);p.CloseFigure();g.FillPath(b,p);
 if(Focused&&ShowFocusCues)using(var pen=new Pen(Color.White,2))g.DrawPath(pen,p);
 }
 TextRenderer.DrawText(g,Text,Font,ClientRectangle,quiet?Start.Ink:Color.FromArgb(17,17,17),TextFormatFlags.HorizontalCenter|TextFormatFlags.VerticalCenter);
 }
}
public class Start:Form {
 public static readonly Color Mint=Color.FromArgb(124,230,203),Ink=Color.FromArgb(242,242,242),Dim=Color.FromArgb(155,155,155),Bad=Color.FromArgb(255,141,122),Back=Color.FromArgb(19,19,19),Line=Color.FromArgb(53,53,53);
 static readonly string[] Keys={"Engine","Vision","NVIDIA","Check"},Names={"Motor de rastreio","Profundidade, objetos e corpo","Aceleração da placa NVIDIA","Conferência final"};
 static readonly string Own=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"MOV3D"),Note=Path.Combine(Own,"folder.txt");
 readonly string root=AppDomain.CurrentDomain.BaseDirectory;
 readonly bool nvidia=File.Exists(Path.Combine(Environment.SystemDirectory,"nvidia-smi.exe"));
 public Pill go=new Pill(),move=new Pill{quiet=true};
 public Label title=new Label(),about=new Label(),place=new Label(),time=new Label();
 public LinkLabel light=new LinkLabel();
 Timer clock=new Timer{Interval=1000};
 public string folder;public int step=-1;public bool failed;
 Process setup;DateTime began;long free;bool busy;
 // Why an NVIDIA card stays unused, as told by engine-setup.ps1: old driver, old card, or it failed the check.
 string note="";
 string Why{get{return note=="driver"?"o driver da NVIDIA é antigo":note=="card"?"esta placa NVIDIA é antiga demais":"a placa NVIDIA não passou na conferência";}}
 static string Driver(){try{return "driver "+FileVersionInfo.GetVersionInfo(Path.Combine(Environment.SystemDirectory,"nvidia-smi.exe")).FileVersion;}catch(FileNotFoundException){return "driver";}}
 int Need{get{return nvidia?16:9;}}
 static long Room(string path){try{return new DriveInfo(Path.GetPathRoot(path)).AvailableFreeSpace>>30;}catch{return 0;}}
 // The folder chosen before; else the user's own folder, or the roomiest fixed disk when Windows' disk is short.
 string Folder(){
 try{string saved=File.ReadAllText(Note).Trim();if(Path.IsPathRooted(saved)&&Directory.Exists(Path.GetPathRoot(saved)))return saved;}catch(IOException){}catch(UnauthorizedAccessException){}catch(ArgumentException){}
 string best=Own;long most=Room(Own);
 if(most<Need+8)foreach(var d in DriveInfo.GetDrives())try{if(d.IsReady&&d.DriveType==DriveType.Fixed&&d.DriveFormat=="NTFS"&&d.AvailableFreeSpace>>30>most+8){best=Path.Combine(d.Name,"MOV3D");most=d.AvailableFreeSpace>>30;}}catch(IOException){}catch(UnauthorizedAccessException){}
 return best;
 }
 public string Home(){
 using(var h=SHA256.Create())using(var f=File.OpenRead(Path.Combine(root,"engine.zip")))
 return Path.Combine(folder,"engine-"+BitConverter.ToString(h.ComputeHash(f)).Replace("-","").Substring(0,8).ToLowerInvariant());
 }
 void Put(Control c,string text,int x,int y,int w,int h,float size,Color color,bool bold=false){
 c.Text=text;c.SetBounds(x,y,w,h);c.Font=new Font("Segoe UI",size,bold?FontStyle.Bold:FontStyle.Regular);c.ForeColor=color;c.BackColor=Back;Controls.Add(c);
 }
 public Start(string chosen=null){
 Text="MOV.3D";BackColor=Back;ForeColor=Ink;AutoScaleDimensions=new SizeF(96,96);AutoScaleMode=AutoScaleMode.Dpi;ClientSize=new Size(720,520);
 StartPosition=FormStartPosition.CenterScreen;FormBorderStyle=FormBorderStyle.FixedSingle;MaximizeBox=false;DoubleBuffered=true;
 try{Icon=Icon.ExtractAssociatedIcon(Application.ExecutablePath);}catch{}
 folder=chosen??Folder();
 Put(title,"",48,112,624,40,18,Ink,true);Put(about,"",48,156,624,52,10,Dim);
 Put(place,"",48,418,470,40,9,Dim);Put(time,"",48,396,470,22,9,Dim);
 Put(move,"Trocar pasta…",540,410,132,34,9,Ink);Put(go,"",48,464,240,38,10.5f,Ink);
 Put(light,"Usar o modo leve, sem baixar nada",400,472,272,24,9,Dim);light.TextAlign=ContentAlignment.MiddleRight;light.LinkColor=light.ActiveLinkColor=Dim;light.LinkBehavior=LinkBehavior.HoverUnderline;
 light.Visible=File.Exists(Path.Combine(root,"video.cjs"));
 light.LinkClicked+=(s,e)=>{Hide();using(var w=new Studio())w.ShowDialog();if(!IsDisposed)Show();};
 move.Click+=(s,e)=>{using(var f=new FolderBrowserDialog{Description="Onde guardar o motor e os modelos"})if(f.ShowDialog(this)==DialogResult.OK){folder=Path.GetFileName(f.SelectedPath).StartsWith("MOV3D",StringComparison.OrdinalIgnoreCase)?f.SelectedPath:Path.Combine(f.SelectedPath,"MOV3D");Welcome();}};
 go.Click+=async(s,e)=>await Go(true);
 clock.Tick+=(s,e)=>Clock();
 FormClosing+=(s,e)=>{if(setup!=null)Stop(setup);};
 Shown+=async(s,e)=>{if(Ready())await Go(false);};
 Welcome();
 }
 // Installed without the card because of its driver: a new driver asks for the installation again, now with the card.
 bool Ready(){try{string s=File.ReadAllText(Path.Combine(Home(),"ready.ok"));return !s.StartsWith("driver")||s==Driver();}catch(IOException){return false;}}
 public void Welcome(){
 step=-1;failed=false;bool ready=Ready();
 title.Text=ready?"Abrindo o estúdio…":"Vamos preparar o seu estúdio";title.ForeColor=Ink;
 about.Text=ready?"A tela abre em alguns segundos.":"Câmera, corpo, mãos, rosto, objetos e Gaussian 4D, com exportação para After Effects, Blender e Fusion. É preciso baixar o motor uma única vez.";
 place.Text="Pasta: "+folder+"\n"+Need+" GB necessários, "+Room(folder)+" GB livres";time.Text="";
 place.Visible=move.Visible=go.Visible=!ready;go.Text="Instalar o estúdio";Invalidate();
 }
 void Fail(string text){
 failed=true;clock.Stop();title.Text="A instalação parou";title.ForeColor=Bad;about.Text=text;go.Text="Tentar de novo";
 go.Visible=place.Visible=move.Visible=true;time.Text="O que já baixou fica guardado.";Invalidate();
 }
 void Clock(){
 var t=DateTime.Now-began;double got=0;
 try{got=Math.Max(0,(free-new DriveInfo(Path.GetPathRoot(folder)).AvailableFreeSpace)/1073741824.0);}catch(IOException){}
 time.Text=(t.TotalMinutes<1?"menos de 1 minuto":(int)t.TotalMinutes+" min")+(got>.1?"  ·  cerca de "+got.ToString("0.0")+" GB instalados":"");Invalidate();
 }
 protected override void OnPaint(PaintEventArgs e){
 base.OnPaint(e);var g=e.Graphics;g.SmoothingMode=SmoothingMode.AntiAlias;float k=ClientSize.Width/720f;g.ScaleTransform(k,k);
 using(var pen=new Pen(Mint,2.6f){StartCap=LineCap.Round,EndCap=LineCap.Round}){
 foreach(var c in new[]{new[]{48,48,1,1},new[]{76,48,-1,1},new[]{48,76,1,-1},new[]{76,76,-1,-1}}){g.DrawLine(pen,c[0],c[1],c[0]+8*c[2],c[1]);g.DrawLine(pen,c[0],c[1],c[0],c[1]+8*c[3]);}
 }
 using(var f=new Font("Segoe UI",15*96f/g.DpiY,FontStyle.Bold))using(var b=new SolidBrush(Ink))g.DrawString("MOV.3D",f,b,88,47);
 if(step<0)return;
 int y=226;
 for(int i=0;i<4;i++,y+=38){
 bool done=i<step,now=i==step;
 using(var b=new SolidBrush(done?Mint:Back))using(var pen=new Pen(done||now?(failed&&now?Bad:Mint):Line,2)){g.FillEllipse(b,49,y,20,20);g.DrawEllipse(pen,49,y,20,20);}
 if(done)using(var pen=new Pen(Color.FromArgb(17,17,17),2.2f))g.DrawLines(pen,new[]{new PointF(54,y+10.5f),new PointF(57.5f,y+14),new PointF(64,y+6.5f)});
 using(var f=new Font("Segoe UI",10.5f*96f/g.DpiY))using(var b=new SolidBrush(done||now?Ink:Dim))g.DrawString(Names[i]+(i!=2?"":!nvidia?" (não há placa NVIDIA)":note!=""?" ("+Why+")":""),f,b,80,y-1);
 }
 using(var b=new SolidBrush(Line))g.FillRectangle(b,48,384,624,4);
 using(var b=new SolidBrush(failed?Bad:Mint))g.FillRectangle(b,48,384,624*Math.Min(1f,step/4f+(failed||step>3?0:.02f+.2f*(float)(1-Math.Exp(-(DateTime.Now-began).TotalMinutes/4)))),4);
 }
 static void Stop(Process p){
 try{using(var k=Process.Start(new ProcessStartInfo("taskkill.exe","/T /F /PID "+p.Id){UseShellExecute=false,CreateNoWindow=true}))k.WaitForExit(5000);}catch{}
 }
 // The archive is unpacked over a folder left by an interrupted install, and only names inside it are accepted.
 static void Unpack(string zip,string home){
 string inside=Path.GetFullPath(home)+"\\";
 using(var z=ZipFile.OpenRead(zip))foreach(var row in z.Entries){
 string name=row.FullName.StartsWith("mov-to-3d/")?row.FullName.Substring(10):row.FullName;
 string to=Path.GetFullPath(Path.Combine(home,name));
 if(!to.StartsWith(inside,StringComparison.OrdinalIgnoreCase))throw new IOException("Arquivo do motor inválido.");
 Directory.CreateDirectory(Path.GetDirectoryName(to));row.ExtractToFile(to,true);
 }
 }
 void Install(string home){
 Unpack(Path.Combine(root,"engine.zip"),home);
 File.Copy(Path.Combine(root,"uv.exe"),Path.Combine(home,"uv.exe"),true);
 var info=new ProcessStartInfo("powershell.exe","-NoProfile -NonInteractive -ExecutionPolicy Bypass -File windows\\engine-setup.ps1"){UseShellExecute=false,CreateNoWindow=true,WorkingDirectory=home,RedirectStandardOutput=true,RedirectStandardError=true};
 if(folder!=Own){info.EnvironmentVariables["UV_CACHE_DIR"]=Path.Combine(folder,"uv-cache");info.EnvironmentVariables["UV_PYTHON_INSTALL_DIR"]=Path.Combine(folder,"uv-python");}
 string tail="";note="";
 using(var write=new StreamWriter(Path.Combine(home,"install.log"),true))using(var p=Process.Start(info)){
 setup=p;
 Action<string> line=t=>{
 if(t==null)return;
 lock(write){write.WriteLine(t);write.Flush();if(t.StartsWith("ERROR "))tail=t.Substring(6);if(t.StartsWith("NOTE "))note=t.Substring(5);}
 var a=t.Split(' ');int i=a.Length==4&&a[0]=="STEP"?Array.IndexOf(Keys,a[3]):-1;
 if(i>=0)try{BeginInvoke((Action)(()=>{step=i;Invalidate();}));}catch(InvalidOperationException){}
 };
 p.OutputDataReceived+=(s,e)=>line(e.Data);p.ErrorDataReceived+=(s,e)=>line(e.Data);
 p.BeginOutputReadLine();p.BeginErrorReadLine();p.WaitForExit();
 setup=null;
 if(p.ExitCode!=0)throw new Exception("Confira a internet e o espaço em disco e tente de novo.\n"+(tail.Length>140?tail.Substring(0,140):tail));
 }
 File.WriteAllText(Path.Combine(home,"ready.ok"),note=="driver"?Driver():"ok");
 }
 public async Task Go(bool may){
 if(busy)return;busy=true;
 try{
 if(!File.Exists(Path.Combine(root,"engine.zip")))throw new Exception("Falta um arquivo do programa. Execute o instalador do MOV.3D de novo.");
 string home=Home();
 if(!Ready()){
 if(!may)return;
 if(!File.Exists(Path.Combine(Environment.SystemDirectory,"msvcp140.dll"))){
 Process.Start(new ProcessStartInfo("https://aka.ms/vs/17/release/vc_redist.x64.exe"){UseShellExecute=true});
 throw new Exception("Falta um componente gratuito da Microsoft (Visual C++). Instale o arquivo que o navegador baixou e tente de novo.");
 }
 if(!Directory.Exists(home)&&Room(folder)<Need)throw new Exception("O estúdio precisa de "+Need+" GB livres. Escolha outra pasta ou libere espaço.");
 Directory.CreateDirectory(Own);File.WriteAllText(Note,folder);
 failed=false;step=0;began=DateTime.Now;free=new DriveInfo(Path.GetPathRoot(folder)).AvailableFreeSpace;
 title.Text="Instalando o estúdio";title.ForeColor=Ink;about.Text="Pode continuar usando o computador. Se fechar esta janela, a instalação continua de onde parou na próxima vez.";
 go.Visible=place.Visible=move.Visible=light.Visible=false;Clock();clock.Start();
 await Task.Run(()=>Install(home));
 clock.Stop();step=4;
 if(note!="")MessageBox.Show(this,"O estúdio está pronto, mas vai usar o processador, que é mais lento: "+Why+"."+(note=="driver"?"\n\nPara usar a placa, atualize o driver no site da NVIDIA (versão 580 ou mais nova) e abra o MOV.3D de novo.":""),"MOV.3D",MessageBoxButtons.OK,MessageBoxIcon.Information);
 }
 title.Text="Abrindo o estúdio…";about.Text="A tela abre em alguns segundos.";time.Text="";go.Visible=place.Visible=move.Visible=false;Invalidate();
 var info=new ProcessStartInfo(Path.Combine(home,".venv","Scripts","python.exe"),"-m mov_to_3d studio"){UseShellExecute=false,CreateNoWindow=true,WorkingDirectory=home};
 foreach(var name in new[]{"PYTHONPATH","PYTHONHOME","PYTHONSTARTUP"})info.EnvironmentVariables.Remove(name);
 info.EnvironmentVariables["PYTHONUTF8"]="1";
 if(folder!=Own)info.EnvironmentVariables["MOV_TO_3D_HOME"]=Path.Combine(folder,"MOVto3D");
 await Task.Run(()=>{using(var p=Process.Start(info))if(p.WaitForExit(5000)&&p.ExitCode!=0){File.Delete(Path.Combine(home,"ready.ok"));throw new Exception("O estúdio não abriu. Tente de novo para reparar a instalação.");}});
 Close();
 }catch(Exception e){if(!IsDisposed)Fail(e.Message);}
 finally{busy=false;setup=null;}
 }
 [STAThread] public static void Main(string[] args){
 Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
 if(Array.IndexOf(args,"/leve")>=0)Application.Run(new Studio());else Application.Run(new Start());
 }
}
