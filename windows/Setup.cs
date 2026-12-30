using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Drawing.Text;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;
[assembly: AssemblyVersion("0.5.0.6")]
// MOV3D-Setup.exe [/quiet] [/dir <folder>]. With /dir nothing outside that folder is touched.
static class Setup {
 const string Build="Build6";
 const long Spare=200L<<20;
 static readonly Assembly Self=Assembly.GetExecutingAssembly();
 static readonly Dictionary<string,string> expected=new Dictionary<string,string>();
 static string root,dest,menu;
 public static volatile bool Stop;
 public static volatile string Status;
 public static long Done,Total;
 [DllImport("user32.dll")] static extern bool SetProcessDPIAware();
 [DllImport("kernel32.dll",CharSet=CharSet.Unicode)] static extern bool GetDiskFreeSpaceEx(string folder,out ulong free,out ulong total,out ulong all);
 // In the language of Windows.
 public static string L(string pt,string en){return CultureInfo.CurrentUICulture.TwoLetterISOLanguageName=="pt"?pt:en;}

 [STAThread] static int Main(string[] args){
  bool quiet=Array.IndexOf(args,"/quiet")>=0;
  try{
   string dir=null;
   for(int i=0;i<args.Length;i++){
    if(args[i]=="/quiet")continue;
    // A wrong argument must never fall back to the folder of the user.
    if(args[i]!="/dir"||i+1>=args.Length||args[i+1].Trim()==""||args[i+1].StartsWith("/"))throw new ArgumentException(L("Uso: MOV3D-Setup.exe [/quiet] [/dir <pasta>]","Usage: MOV3D-Setup.exe [/quiet] [/dir <folder>]"));
    dir=Path.GetFullPath(args[++i]);
   }
   if(!Environment.Is64BitOperatingSystem || Convert.ToInt32(Registry.GetValue(@"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\NET Framework Setup\NDP\v4\Full","Release",0))<528040)throw new Exception(L("Use Windows 11 com .NET Framework 4.8 ou superior. Verifique o Windows Update.","Use Windows 11 with .NET Framework 4.8 or later. Check Windows Update."));
   root=dir??Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"MOV3D");
   dest=Path.Combine(root,Build);
   menu=dir!=null?Path.Combine(dir,"menu"):Environment.GetFolderPath(Environment.SpecialFolder.Programs);
   if(quiet)Install();
   else{
    SetProcessDPIAware();
    var window=new Window(Install);
    Application.Run(window);
    if(window.Error is OperationCanceledException)return 1;
    if(window.Error!=null)throw window.Error;
   }
   string app=Path.Combine(dest,"MOV3D.exe");
   if(!quiet||dir!=null)try{Shortcut(app);}
    catch(Exception e){if(quiet)Console.Error.WriteLine(e.Message);else Process.Start("explorer.exe","\""+dest+"\"");}
   if(!quiet)Process.Start(new ProcessStartInfo(app){WorkingDirectory=dest});
   return 0;
  }catch(Exception e){if(quiet)Console.Error.WriteLine(e.Message);else MessageBox.Show(e.Message,"MOV.3D");return 1;}
 }

 static void Install(){
  Directory.CreateDirectory(root);
  FileStream guard;
  try{guard=File.Open(Path.Combine(root,"install.lock"),FileMode.OpenOrCreate,FileAccess.Write,FileShare.None);}
  catch(IOException){throw new IOException(L("O instalador do MOV.3D já está aberto.","The MOV.3D installer is already open."));}
  using(guard){
   // What an interrupted run of this build left behind.
   foreach(var d in Directory.GetDirectories(root,Build+".*"))if(Regex.IsMatch(Path.GetFileName(d),"^"+Build+@"\.(new|old)-[0-9a-f]{32}$"))Retire(d);
   if(Intact(dest))return;
   if(InUse(dest))throw Open();
   Space();
   string temp=dest+".new-"+Guid.NewGuid().ToString("N");
   try{
    Extract(temp);
    if(!Intact(temp))throw new IOException(L("Falha de integridade nos arquivos instalados. Abra o instalador de novo.","The installed files failed the integrity check. Open the installer again."));
    Check();
    Swap(temp);
   }finally{if(Directory.Exists(temp))Retire(temp);}
  }
 }
 static Exception Open(){return new IOException(L("Feche o MOV.3D e abra o instalador de novo.","Close MOV.3D and open the installer again."));}
 static void Check(){if(Stop)throw new OperationCanceledException();}
 static void Phase(string status,long total){Status=status;Interlocked.Exchange(ref Done,0);Interlocked.Exchange(ref Total,total);}
 static Stream Resource(string name){return Self.GetManifestResourceStream(name);}
 static long Size(string name){using(var s=Resource(name))return s.Length;}
 static long Bytes(){long n=0;foreach(var name in Self.GetManifestResourceNames())n+=Size(name);return n;}
 static string Hash(Stream s){
  using(var h=new SHA256Cng()){
   var buffer=new byte[1<<20];int n;
   while((n=s.Read(buffer,0,buffer.Length))>0){Check();h.TransformBlock(buffer,0,n,null,0);Interlocked.Add(ref Done,n);}
   h.TransformFinalBlock(buffer,0,0);return BitConverter.ToString(h.Hash);
  }
 }
 // Every file there, with the same size and the same hash.
 static bool Intact(string folder){
  var names=Self.GetManifestResourceNames();
  long total=0;
  foreach(var name in names){
   var f=new FileInfo(Path.Combine(folder,name));
   if(!f.Exists||f.Length!=Size(name))return false;
   total+=f.Length*(expected.ContainsKey(name)?1:2);
  }
  Phase(L("Conferindo os arquivos…","Checking files…"),total);
  foreach(var name in names){
   if(!expected.ContainsKey(name))using(var s=Resource(name))expected[name]=Hash(s);
   try{using(var f=File.OpenRead(Path.Combine(folder,name)))if(Hash(f)!=expected[name])return false;}
   catch(IOException){return false;}
  }
  return true;
 }
 // A running program cannot be opened for writing.
 static bool InUse(string folder){
  if(!Directory.Exists(folder))return false;
  foreach(var f in Directory.GetFiles(folder)){
   if(!Regex.IsMatch(f,@"\.(exe|dll|node)$",RegexOptions.IgnoreCase)||(File.GetAttributes(f)&FileAttributes.ReadOnly)!=0)continue;
   try{using(File.Open(f,FileMode.Open,FileAccess.ReadWrite,FileShare.None)){}}
   catch(IOException){return true;}
   catch(UnauthorizedAccessException){return true;}
  }
  return false;
 }
 static void Space(){
  ulong free,a,b;
  long need=Bytes()+Spare;
  if(GetDiskFreeSpaceEx(root,out free,out a,out b)&&free<(ulong)need)
   throw new IOException(string.Format(L("Falta espaço em disco. Libere pelo menos {0} MB em {1} e abra o instalador de novo.","Not enough disk space. Free at least {0} MB on {1} and open the installer again."),(need+(1<<20)-1)>>20,Path.GetPathRoot(root)));
 }
 static void Extract(string folder){
  Phase(L("Instalando…","Installing…"),Bytes());
  Directory.CreateDirectory(folder);
  var buffer=new byte[1<<20];
  foreach(var name in Self.GetManifestResourceNames())
   using(var input=Resource(name))
   using(var output=File.Open(Path.Combine(folder,name),FileMode.CreateNew)){
    int n;
    while((n=input.Read(buffer,0,buffer.Length))>0){Check();output.Write(buffer,0,n);Interlocked.Add(ref Done,n);}
   }
 }
 // The old installation leaves its place only when the new one is ready, and comes back if that fails.
 static void Swap(string temp){
  string old=null;
  if(Directory.Exists(dest)){
   if(InUse(dest))throw Open();
   old=dest+".old-"+Guid.NewGuid().ToString("N");
   try{Directory.Move(dest,old);}
   catch(IOException){throw Open();}
   catch(UnauthorizedAccessException){throw Open();}
  }
  try{
   // An antivirus may hold a file just written for a moment.
   for(int i=0;;i++)try{Directory.Move(temp,dest);break;}
    catch(Exception){if(i==9)throw;Thread.Sleep(300);}
  }catch{if(old!=null)Directory.Move(old,dest);throw;}
  if(old!=null)Retire(old);
 }
 // Removes a folder of this build. A depth AI copied into it moves to where the app also looks.
 static void Retire(string folder){
  try{
   string model=Path.Combine(folder,"depth.onnx"),kept=Path.Combine(root,"depth.onnx");
   if(File.Exists(model)&&!File.Exists(kept))File.Move(model,kept);
   Directory.Delete(folder,true);
  }catch{}
 }
 // One shortcut without the build in its name; the ones of earlier installers into this folder go.
 static void Shortcut(string app){
  Directory.CreateDirectory(menu);
  dynamic shell=Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
  dynamic link=shell.CreateShortcut(Path.Combine(menu,"MOV.3D.lnk"));
  link.TargetPath=app;link.WorkingDirectory=dest;link.Save();
  foreach(var f in Directory.GetFiles(menu,"MOV.3D Build *.lnk")){
   if(!Regex.IsMatch(Path.GetFileName(f),@"^MOV\.3D Build \d+\.lnk$",RegexOptions.IgnoreCase))continue;
   try{
    string target=shell.CreateShortcut(f).TargetPath;
    if(target.StartsWith(root.TrimEnd('\\')+"\\",StringComparison.OrdinalIgnoreCase))File.Delete(f);
   }catch{}
  }
 }
}

// The small window shown while the work runs on another thread.
class Window:Form {
 [DllImport("dwmapi.dll")] static extern int DwmSetWindowAttribute(IntPtr window,int attribute,ref int value,int size);
 public Exception Error;
 readonly Thread worker;
 readonly System.Windows.Forms.Timer timer=new System.Windows.Forms.Timer{Interval=30};
 readonly float k;
 readonly Icon icon;
 readonly Bitmap art;
 // Pixels the content moves down to make room for the art.
 readonly int top;
 public Window(Action work){
  Text="MOV.3D";BackColor=Color.FromArgb(0x11,0x14,0x16);FormBorderStyle=FormBorderStyle.FixedSingle;MaximizeBox=false;
  StartPosition=FormStartPosition.CenterScreen;DoubleBuffered=true;AutoScaleMode=AutoScaleMode.None;
  using(var g=CreateGraphics())k=g.DpiX/96f;
  ClientSize=new Size((int)(420*k),(int)(150*k));
  art=Art();
  if(art!=null){top=art.Height;ClientSize=new Size(ClientSize.Width,ClientSize.Height+top);}
  using(var s=Assembly.GetExecutingAssembly().GetManifestResourceStream("MOV3D.ico"))if(s!=null){Icon=new Icon(s);icon=new Icon(Icon,(int)(32*k),(int)(32*k));}
  worker=new Thread(()=>{try{work();}catch(Exception e){Error=e;}});
  timer.Tick+=(o,e)=>{Invalidate();if(!worker.IsAlive){timer.Stop();Close();}};
 }
 // The art already at its final size, or null: not embedded, unreadable or too tall for the screen.
 Bitmap Art(){
  try{
   using(var s=Assembly.GetExecutingAssembly().GetManifestResourceStream("Setup.jpg")){
    if(s==null)return null;
    int w=ClientSize.Width,h=(int)Math.Round(w*944/1680.0);
    if(SizeFromClientSize(new Size(w,ClientSize.Height+h)).Height>Screen.PrimaryScreen.WorkingArea.Height)return null;
    var result=new Bitmap(w,h,PixelFormat.Format32bppPArgb);
    using(var screen=CreateGraphics())result.SetResolution(screen.DpiX,screen.DpiY);
    using(var source=Image.FromStream(s))
    using(var g=Graphics.FromImage(result))
    using(var edges=new ImageAttributes()){
     g.InterpolationMode=InterpolationMode.HighQualityBicubic;g.PixelOffsetMode=PixelOffsetMode.HighQuality;
     edges.SetWrapMode(WrapMode.TileFlipXY);
     g.DrawImage(source,new Rectangle(0,0,w,h),0,0,source.Width,source.Height,GraphicsUnit.Pixel,edges);
    }
    return result;
   }
  }catch(Exception){return null;}
 }
 protected override void OnHandleCreated(EventArgs e){
  base.OnHandleCreated(e);
  int dark=1;DwmSetWindowAttribute(Handle,20,ref dark,4);
 }
 protected override void OnShown(EventArgs e){base.OnShown(e);worker.Start();timer.Start();}
 // Closing only asks the work to stop; the window leaves when it has cleaned up.
 protected override void OnFormClosing(FormClosingEventArgs e){
  if(worker.IsAlive){
   Setup.Stop=true;
   if(e.CloseReason==CloseReason.UserClosing){e.Cancel=true;Invalidate();}else worker.Join(3000);
  }
  base.OnFormClosing(e);
 }
 protected override void OnPaint(PaintEventArgs e){
  var g=e.Graphics;g.SmoothingMode=SmoothingMode.AntiAlias;g.TextRenderingHint=TextRenderingHint.ClearTypeGridFit;
  if(art!=null)g.DrawImageUnscaled(art,0,0);
  if(icon!=null)g.DrawIcon(icon,new Rectangle((int)(24*k),(int)(22*k)+top,(int)(32*k),(int)(32*k)));
  long total=Interlocked.Read(ref Setup.Total),done=Interlocked.Read(ref Setup.Done);
  double part=total>0?Math.Min(1.0,(double)done/total):0;
  using(var name=new Font("Segoe UI Semibold",18*k,GraphicsUnit.Pixel))
  using(var small=new Font("Segoe UI",13*k,GraphicsUnit.Pixel))
  using(var text=new SolidBrush(Color.FromArgb(0xea,0xef,0xf1)))
  using(var muted=new SolidBrush(Color.FromArgb(0xa7,0xb3,0xb9)))
  using(var right=new StringFormat{Alignment=StringAlignment.Far}){
   g.DrawString("MOV.3D",name,text,64*k,19*k+top);
   g.DrawString("0.5.0 · Build 6",small,muted,65*k,41*k+top);
   g.DrawString(Setup.Stop?Setup.L("Cancelando…","Cancelling…"):Setup.Status??"",small,text,21*k,80*k+top);
   g.DrawString((int)(part*100)+"%",small,muted,new RectangleF(0,80*k+top,397*k,24*k),right);
  }
  Bar(g,24*k,110*k+top,372*k,8*k,Color.FromArgb(0x24,0x2a,0x2e));
  if(part>0)Bar(g,24*k,110*k+top,Math.Max(8*k,(float)(372*k*part)),8*k,Color.FromArgb(0x4a,0xe8,0xc9));
 }
 static void Bar(Graphics g,float x,float y,float w,float h,Color color){
  using(var path=new GraphicsPath())using(var brush=new SolidBrush(color)){
   path.AddArc(x,y,h,h,90,180);path.AddArc(x+w-h,y,h,h,270,180);path.CloseFigure();g.FillPath(brush,path);
  }
 }
}
