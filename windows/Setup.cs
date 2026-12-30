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
using System.Security.Principal;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;
[assembly: AssemblyVersion("0.5.0.6")]
// MOV3D-Setup.exe [/quiet] [/dir <folder>]. With /dir nothing outside that folder is touched.
// /to <folder> [/start] [/desktop] [/at x,y] installs straight away: what the elevated copy of this program receives.
static class Setup {
 const string Build="Build6";
 const string Key=@"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\MOV3D";
 const long Spare=200L<<20;
 static readonly Assembly Self=Assembly.GetExecutingAssembly();
 static readonly Dictionary<string,string> expected=new Dictionary<string,string>();
 static string root,dest;
 // With /dir: nothing outside the folder, and no entry in Windows.
 static bool portable,quiet;
 public static bool Start,Desktop;
 public static string Root{get{return root;}}
 public static volatile bool Stop;
 public static volatile string Status;
 public static long Done,Total;
 [DllImport("user32.dll")] static extern bool SetProcessDPIAware();
 [DllImport("kernel32.dll",CharSet=CharSet.Unicode)] static extern bool GetDiskFreeSpaceEx(string folder,out ulong free,out ulong total,out ulong all);
 // In the language of Windows.
 public static string L(string pt,string en){return CultureInfo.CurrentUICulture.TwoLetterISOLanguageName=="pt"?pt:en;}

 [STAThread] static int Main(string[] args){
  quiet=Array.IndexOf(args,"/quiet")>=0;
  bool direct=false;
  try{
   string dir=null,to=null;Point? at=null;bool start=false,desktop=false;
   for(int i=0;i<args.Length;i++){
    string a=args[i],value=i+1<args.Length&&args[i+1].Trim()!=""&&!args[i+1].StartsWith("/")?args[i+1]:null;
    if(a=="/quiet")continue;
    if(a=="/start"){start=true;continue;}
    if(a=="/desktop"){desktop=true;continue;}
    Match m;
    if(a=="/at"&&value!=null&&(m=Regex.Match(value,@"^(-?\d{1,6}),(-?\d{1,6})$")).Success){at=new Point(int.Parse(m.Groups[1].Value),int.Parse(m.Groups[2].Value));i++;continue;}
    if(a=="/dir"&&value!=null&&dir==null){dir=Path.GetFullPath(value);i++;continue;}
    if(a=="/to"&&value!=null&&to==null){direct=true;to=Clean(value);i++;continue;}
    // A wrong argument must never fall back to the folder of the user.
    throw Usage();
   }
   if(dir!=null&&to!=null||to==null&&(start||desktop||at!=null))throw Usage();
   if(!Environment.Is64BitOperatingSystem || Convert.ToInt32(Registry.GetValue(@"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\NET Framework Setup\NDP\v4\Full","Release",0))<528040)throw new Exception(L("Use Windows 11 com .NET Framework 4.8 ou superior. Verifique o Windows Update.","Use Windows 11 with .NET Framework 4.8 or later. Check Windows Update."));
   portable=dir!=null;Start=start||portable;Desktop=desktop;
   SetRoot(dir??to??DefaultRoot());
   if(quiet){
    if(!portable&&!Writable())throw Denied();
    Work();return 0;
   }
   SetProcessDPIAware();
   bool options=dir==null&&to==null;
   if(to!=null&&!Writable())throw Denied();
   var window=new Window(options,at);
   Application.Run(window);
   if(options)return window.Finished?0:1;
   if(window.Error is OperationCanceledException)return 1;
   if(window.Error!=null)throw window.Error;
   if(portable)Launch();
   return 0;
  }catch(Exception e){if(quiet)Console.Error.WriteLine(e.Message);else MessageBox.Show(e.Message,"MOV.3D");return direct&&!quiet?2:1;}
 }
 static Exception Usage(){return new ArgumentException(L("Uso: MOV3D-Setup.exe [/quiet] [/dir <pasta>]","Usage: MOV3D-Setup.exe [/quiet] [/dir <folder>]"));}
 static Exception Denied(){return new UnauthorizedAccessException(string.Format(L("Sem permissão para gravar em {0}. Abra o instalador como administrador.","No permission to write to {0}. Run the installer as administrator."),root));}

 public static void SetRoot(string folder){root=folder;dest=Path.Combine(root,Build);}
 // A full path, without a trailing backslash except for the root of a drive.
 public static string Clean(string folder){string full=Path.GetFullPath(folder);return full.Length>3?full.TrimEnd('\\'):full;}
 // What the user typed or picked: a folder on a disk of this computer, ending in MOV3D. Null if it will not do.
 public static string Chosen(string text){
  try{
   string t=text.Trim().Trim('"').Trim().Replace('/','\\');
   if(!Regex.IsMatch(t,@"^[A-Za-z]:\\")||t.Substring(2).IndexOfAny(new[]{':','*','?','"','<','>','|'})>=0)return null;
   string full=Clean(t),last=Path.GetFileName(full);
   if(new DriveInfo(full.Substring(0,1)).DriveType!=DriveType.Fixed)return null;
   return Same(last,"MOV3D")||Same(last,"MOV.3D")?full:Path.Combine(full,"MOV3D");
  }catch(Exception){return null;}
 }
 public static string DefaultRoot(){
  foreach(var hive in new[]{RegistryHive.LocalMachine,RegistryHive.CurrentUser}){
   string old=Registered(hive);
   try{if(old!=null&&Regex.IsMatch(old,@"^[A-Za-z]:\\"))return Clean(old);}catch(Exception){}
  }
  return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),"MOV3D");
 }
 static string Registered(RegistryHive hive){
  using(var b=RegistryKey.OpenBaseKey(hive,RegistryView.Registry64))
  using(var k=b.OpenSubKey(Key))return k==null?null:k.GetValue("InstallLocation") as string;
 }
 static bool Same(string a,string b){return a!=null&&b!=null&&string.Equals(a.TrimEnd('\\'),b.TrimEnd('\\'),StringComparison.OrdinalIgnoreCase);}
 static bool Under(string path,string folder){return Same(path,folder)||path!=null&&path.StartsWith(folder.TrimEnd('\\')+"\\",StringComparison.OrdinalIgnoreCase);}
 public static bool Admin(){using(var id=WindowsIdentity.GetCurrent())return new WindowsPrincipal(id).IsInRole(WindowsBuiltInRole.Administrator);}
 static string UserFolder(){return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"MOV3D");}
 // Tries with a file of its own; the folders it had to create go away again.
 public static bool Writable(){
  var made=new List<string>();
  try{
   for(var d=root;d!=null&&!Directory.Exists(d);d=Path.GetDirectoryName(d))made.Add(d);
   Directory.CreateDirectory(root);
   foreach(var folder in new[]{root,dest})if(Directory.Exists(folder))
    using(File.Create(Path.Combine(folder,"mov3d-"+Guid.NewGuid().ToString("N")+".tmp"),1,FileOptions.DeleteOnClose)){}
   return true;
  }catch(UnauthorizedAccessException){return false;}
  finally{foreach(var d in made)try{Directory.Delete(d);}catch{}}
 }
 // The window has to elevate: no permission, or an installation that belongs to all users.
 public static bool NeedsAdmin(){return !Admin()&&(!Writable()||Same(Registered(RegistryHive.LocalMachine),root));}
 public static string Quote(string s){return "\""+Regex.Replace(s,@"(\\+)$","$1$1")+"\"";}

 public static void Work(){
  Install();
  // Past this point there is nothing left to cancel: what was installed gets registered.
  if(!portable)Register();
  try{
   bool all=!portable&&Admin();
   if(Start)Shortcut(portable?Path.Combine(root,"menu"):Environment.GetFolderPath(all?Environment.SpecialFolder.CommonPrograms:Environment.SpecialFolder.Programs));
   if(Desktop&&!portable)Shortcut(Environment.GetFolderPath(all?Environment.SpecialFolder.CommonDesktopDirectory:Environment.SpecialFolder.DesktopDirectory));
  }catch(Exception e){if(quiet)Console.Error.WriteLine(e.Message);else Explorer(dest);}
 }
 static void Explorer(string what){Process.Start(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Windows),"explorer.exe"),Quote(what));}
 // Never as administrator: the Explorer of the user opens it.
 public static void Launch(){
  string app=Path.Combine(dest,"MOV3D.exe");
  if(Admin())Explorer(app);else Process.Start(new ProcessStartInfo(app){WorkingDirectory=dest});
 }
 // The entry in "Installed apps".
 static void Register(){
  bool all=Admin();
  if(!all&&Same(Registered(RegistryHive.LocalMachine),root))return;
  if(all&&Same(Registered(RegistryHive.CurrentUser),root))using(var b=RegistryKey.OpenBaseKey(RegistryHive.CurrentUser,RegistryView.Registry64))b.DeleteSubKeyTree(Key,false);
  using(var b=RegistryKey.OpenBaseKey(all?RegistryHive.LocalMachine:RegistryHive.CurrentUser,RegistryView.Registry64))
  using(var k=b.CreateSubKey(Key)){
   string remove=Quote(Path.Combine(dest,"MOV3D-Uninstall.exe"));
   k.SetValue("DisplayName","MOV.3D");k.SetValue("DisplayVersion","0.5.0 Build 6");k.SetValue("Publisher","MOV.3D");
   k.SetValue("DisplayIcon",Path.Combine(dest,"MOV3D.exe"));k.SetValue("InstallLocation",root);
   k.SetValue("UninstallString",remove);k.SetValue("QuietUninstallString",remove+" /quiet");
   k.SetValue("EstimatedSize",(int)(Bytes()/1024),RegistryValueKind.DWord);
   k.SetValue("NoModify",1,RegistryValueKind.DWord);k.SetValue("NoRepair",1,RegistryValueKind.DWord);
   k.SetValue("URLInfoAbout","https://github.com/davisoare55/mov-to-3d");
   k.SetValue("InstallDate",DateTime.Now.ToString("yyyyMMdd",CultureInfo.InvariantCulture));
  }
 }
 public static long Need(){return Bytes()+Spare;}
 public static long Free(string folder){
  ulong free,a,b;
  return GetDiskFreeSpaceEx(Path.GetPathRoot(folder),out free,out a,out b)?(long)free:-1;
 }

 static void Install(){
  Status=null;
  Directory.CreateDirectory(root);
  FileStream guard;
  try{guard=File.Open(Path.Combine(root,"install.lock"),FileMode.OpenOrCreate,FileAccess.Write,FileShare.None);}
  catch(IOException){throw new IOException(L("O instalador do MOV.3D já está aberto.","The MOV.3D installer is already open."));}
  using(guard){
   Sweep();
   if(Intact(dest))return;
   if(InUse(dest))throw Open();
   Space();
   string temp=dest+".new-"+Guid.NewGuid().ToString("N");
   try{
    Extract(temp);
    if(!Intact(temp))throw new IOException(L("Falha de integridade nos arquivos instalados. Abra o instalador de novo.","The installed files failed the integrity check. Open the installer again."));
    Check();
    Swap(temp);
    // A folder kept for its depth AI can go now that there is a new one.
    Sweep();
   }finally{if(Directory.Exists(temp))Retire(temp);}
  }
 }
 // What an interrupted run of this build left behind.
 static void Sweep(){
  foreach(var d in Directory.GetDirectories(root,Build+".*"))if(Regex.IsMatch(Path.GetFileName(d),"^"+Build+@"\.(new|old)-[0-9a-f]{32}$"))Retire(d);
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
 // Removes a folder of this build. A depth AI copied into it moves to where the app also looks:
 // beside it in the folder of the user, otherwise into the new installation. The only copy is never deleted.
 static void Retire(string folder){
  try{
   bool beside=portable||Same(root,UserFolder());
   string model=Path.Combine(folder,"depth.onnx"),kept=Path.Combine(beside?root:dest,"depth.onnx");
   if(File.Exists(model)&&!File.Exists(kept))File.Move(model,kept);
   Directory.Delete(folder,true);
  }catch{}
 }
 // The installation the earlier installers left in the folder of the user, with its shortcuts.
 // Preferences and everything else there stay. A failure here is not an error.
 static void RetireOld(string home,string[] links){
  try{
   string old=Path.Combine(home,Build),model=Path.Combine(old,"depth.onnx"),kept=Path.Combine(home,"depth.onnx");
   if(!Directory.Exists(old)||Under(dest,old)||InUse(old))return;
   using(File.Open(Path.Combine(home,"install.lock"),FileMode.OpenOrCreate,FileAccess.Write,FileShare.None)){
    if(File.Exists(model)&&!File.Exists(kept))File.Move(model,kept);
    // Renaming first: with something still open, nothing is half deleted.
    string gone=old+".old-"+Guid.NewGuid().ToString("N");
    Directory.Move(old,gone);
    Directory.Delete(gone,true);
   }
   foreach(var folder in links){
    string link=Path.Combine(folder,"MOV.3D.lnk");
    if(File.Exists(link)&&Under(Target(link),old))File.Delete(link);
   }
  }catch{}
 }
 public static void RetireOld(){RetireOld(UserFolder(),new[]{Environment.GetFolderPath(Environment.SpecialFolder.Programs),Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory)});}
 static string Target(string link){
  try{
   dynamic shell=Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
   return shell.CreateShortcut(link).TargetPath;
  }catch(Exception){return null;}
 }
 // A desktop shortcut of another copy of MOV.3D is not taken over without asking.
 public static bool OtherDesktop(){
  foreach(var place in new[]{Environment.SpecialFolder.DesktopDirectory,Environment.SpecialFolder.CommonDesktopDirectory}){
   string link=Path.Combine(Environment.GetFolderPath(place),"MOV.3D.lnk");
   if(!File.Exists(link))continue;
   string target=Target(link);
   // The old installation in the folder of the user is replaced by this one.
   if(!Under(target,root)&&!Under(target,Path.Combine(UserFolder(),Build)))return true;
  }
  return false;
 }
 // One shortcut without the build in its name; the ones of earlier installers into this folder go.
 static void Shortcut(string folder){
  Directory.CreateDirectory(folder);
  dynamic shell=Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
  dynamic link=shell.CreateShortcut(Path.Combine(folder,"MOV.3D.lnk"));
  link.TargetPath=Path.Combine(dest,"MOV3D.exe");link.WorkingDirectory=dest;link.Save();
  foreach(var f in Directory.GetFiles(folder,"MOV.3D Build *.lnk")){
   if(!Regex.IsMatch(Path.GetFileName(f),@"^MOV\.3D Build \d+\.lnk$",RegexOptions.IgnoreCase))continue;
   if(Under(Target(f),root))try{File.Delete(f);}catch{}
  }
 }
}

// One window for the three screens: options, progress and done.
class Window:Form {
 [DllImport("dwmapi.dll")] static extern int DwmSetWindowAttribute(IntPtr window,int attribute,ref int value,int size);
 static readonly Color Back=Color.FromArgb(0x11,0x14,0x16),Ink=Color.FromArgb(0xea,0xef,0xf1),Muted=Color.FromArgb(0xa7,0xb3,0xb9),
  Line=Color.FromArgb(0x24,0x2a,0x2e),Accent=Color.FromArgb(0x4a,0xe8,0xc9);
 public Exception Error;
 public bool Finished;
 Thread worker;
 // The elevated copy that is installing while this window is hidden.
 Process child;
 readonly System.Windows.Forms.Timer timer=new System.Windows.Forms.Timer{Interval=30};
 readonly float k;
 readonly Icon icon;
 readonly Bitmap art;
 // Pixels the content moves down to make room for the art.
 readonly int top;
 readonly bool options;
 // 0 options, 1 progress, 2 done.
 int screen;
 readonly TextBox path=new TextBox();
 readonly Key change=new Key(),cancel=new Key(),install=new Key{Primary=true},close=new Key(),open=new Key{Primary=true};
 readonly Tick start=new Tick(),desktop=new Tick();
 readonly string fallback;
 public Window(bool options,Point? at){
  this.options=options;screen=options?0:1;
  Text="MOV.3D";BackColor=Back;FormBorderStyle=FormBorderStyle.FixedSingle;MaximizeBox=false;
  StartPosition=FormStartPosition.Manual;DoubleBuffered=true;AutoScaleMode=AutoScaleMode.None;
  using(var g=CreateGraphics())k=g.DpiX/96f;
  ClientSize=new Size(S(420),S(262));
  art=Art();
  if(art!=null){top=art.Height;ClientSize=new Size(ClientSize.Width,ClientSize.Height+top);}
  using(var s=Assembly.GetExecutingAssembly().GetManifestResourceStream("MOV3D.ico"))if(s!=null){Icon=new Icon(s);icon=new Icon(Icon,S(32),S(32));}
  // Only now: the handle already exists, and Windows would center the size it had before.
  if(at!=null)Location=at.Value;else CenterToScreen();
  timer.Tick+=(o,e)=>Step();
  if(!options)return;
  fallback=Setup.Root;
  Font=new Font("Segoe UI",13*k,GraphicsUnit.Pixel);
  path.Font=Font;path.BorderStyle=BorderStyle.None;path.BackColor=Color.FromArgb(0x1b,0x20,0x23);path.ForeColor=Ink;path.Text=fallback;
  // The height the box picks by itself cuts the tail of a g.
  path.AutoSize=false;int tall=Math.Max(path.PreferredHeight,Font.Height+S(2));
  path.SetBounds(S(31),top+S(99)+(S(30)-tall)/2,S(258),tall);
  path.TextChanged+=(o,e)=>Invalidate();path.GotFocus+=(o,e)=>Invalidate();path.LostFocus+=(o,e)=>Invalidate();
  Place(change,Setup.L("Alterar…","Change…"),301,96,101,36);
  Place(start,Setup.L("Atalho no menu Iniciar","Start menu shortcut"),20,157,380,24);
  Place(desktop,Setup.L("Atalho na Área de Trabalho","Desktop shortcut"),20,182,380,24);
  Place(cancel,Setup.L("Cancelar","Cancel"),168,212,101,38);
  Place(install,Setup.L("Instalar","Install"),272,212,127,38);
  Place(close,Setup.L("Fechar","Close"),139,212,101,38);
  Place(open,Setup.L("Abrir o MOV.3D","Open MOV.3D"),243,212,156,38);
  start.Checked=true;desktop.Checked=!Setup.OtherDesktop();
  Controls.AddRange(new Control[]{path,change,start,desktop,cancel,install,close,open});
  for(int i=0;i<Controls.Count;i++)Controls[i].TabIndex=i;
  change.Click+=(o,e)=>Browse();
  cancel.Click+=(o,e)=>Close();close.Click+=(o,e)=>Close();
  install.Click+=(o,e)=>Accept();
  open.Click+=(o,e)=>{try{Setup.Launch();Close();}catch(Exception x){Say(x.Message);}};
  Display(0);
 }
 int S(float v){return (int)Math.Round(v*k);}
 void Place(Control c,string text,int x,int y,int w,int h){c.Text=text;c.SetBounds(S(x),top+S(y),S(w),S(h));}
 void Display(int which){
  screen=which;
  foreach(Control c in Controls)c.Visible=c==close||c==open?which==2:which==0;
  AcceptButton=which==2?open:which==0?install:null;
  ActiveControl=which==2?open:which==0?install:null;
  Invalidate();
 }
 void Say(string message){MessageBox.Show(this,message,"MOV.3D");}
 void Browse(){
  using(var dialog=new FolderBrowserDialog{Description=Setup.L("Escolha onde instalar o MOV.3D","Choose where to install MOV.3D")}){
   try{for(var d=path.Text;!string.IsNullOrEmpty(d);d=Path.GetDirectoryName(d))if(Directory.Exists(d)){dialog.SelectedPath=d;break;}}catch(Exception){}
   if(dialog.ShowDialog(this)!=DialogResult.OK)return;
   path.Text=Setup.Chosen(dialog.SelectedPath)??dialog.SelectedPath;
  }
 }
 // The default stays as it is; anything typed or picked goes through the rules.
 string Folder(){
  return string.Equals(path.Text.Trim().TrimEnd('\\'),fallback.TrimEnd('\\'),StringComparison.OrdinalIgnoreCase)?fallback:Setup.Chosen(path.Text);
 }
 void Accept(){
  try{
   string folder=Folder();
   if(folder==null){Say(Setup.L("Escolha um caminho completo num disco deste computador, como C:\\Programas.","Choose a full path on a disk of this computer, such as C:\\Programs."));path.Focus();return;}
   path.Text=folder;Setup.SetRoot(folder);
   Setup.Start=start.Checked;Setup.Desktop=desktop.Checked;Setup.Stop=false;
   if(Setup.NeedsAdmin())Elevate();else Run();
  }catch(Exception e){Say(e.Message);}
 }
 void Elevate(){
  string args="/to "+Setup.Quote(Setup.Root)+(Setup.Start?" /start":"")+(Setup.Desktop?" /desktop":"")+" /at "+Left+","+Top;
  try{child=Process.Start(new ProcessStartInfo(Application.ExecutablePath,args){Verb="runas",UseShellExecute=true});}
  catch(Win32Exception e){if(e.NativeErrorCode!=1223)throw;return;}
  Hide();timer.Start();
 }
 void Run(){
  Error=null;
  Interlocked.Exchange(ref Setup.Done,0);Interlocked.Exchange(ref Setup.Total,0);
  if(options)Display(1);
  worker=new Thread(()=>{try{Setup.Work();}catch(Exception e){Error=e;}});
  worker.SetApartmentState(ApartmentState.STA);
  worker.Start();timer.Start();
 }
 void Step(){
  if(child!=null){
   if(!child.HasExited)return;
   int code=child.ExitCode;
   child.Dispose();child=null;timer.Stop();
   Show();TopMost=true;TopMost=false;Activate();
   // 1: cancelled there. 2: the error was already shown there.
   if(code==0)Complete();
   else if(code!=1&&code!=2)Say(Setup.L("A instalação não terminou. Tente de novo.","The installation did not finish. Try again."));
   return;
  }
  Invalidate();
  if(worker.IsAlive)return;
  timer.Stop();
  if(!options){Close();return;}
  if(Error==null){Complete();return;}
  if(!(Error is OperationCanceledException))Say(Error.Message);
  Display(0);
 }
 void Complete(){
  Finished=true;
  Setup.RetireOld();
  Display(2);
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
 protected override void OnShown(EventArgs e){base.OnShown(e);if(!options)Run();}
 // Esc cancels on the progress screen too, where there is no button.
 protected override bool ProcessDialogKey(Keys key){
  if(key==Keys.Escape){Close();return true;}
  return base.ProcessDialogKey(key);
 }
 // Closing only asks the work to stop; the window leaves or goes back when it has cleaned up.
 protected override void OnFormClosing(FormClosingEventArgs e){
  if(worker!=null&&worker.IsAlive){
   Setup.Stop=true;
   if(e.CloseReason==CloseReason.UserClosing){e.Cancel=true;Invalidate();}else worker.Join(3000);
  }
  base.OnFormClosing(e);
 }
 protected override void OnPaint(PaintEventArgs e){
  var g=e.Graphics;g.SmoothingMode=SmoothingMode.AntiAlias;g.TextRenderingHint=TextRenderingHint.ClearTypeGridFit;
  if(art!=null)g.DrawImageUnscaled(art,0,0);
  if(icon!=null)g.DrawIcon(icon,new Rectangle(S(24),S(22)+top,S(32),S(32)));
  using(var name=new Font("Segoe UI Semibold",18*k,GraphicsUnit.Pixel))
  using(var small=new Font("Segoe UI",13*k,GraphicsUnit.Pixel))
  using(var text=new SolidBrush(Ink))
  using(var muted=new SolidBrush(Muted)){
   g.DrawString("MOV.3D",name,text,64*k,19*k+top);
   g.DrawString("0.5.0 · Build 6",small,muted,65*k,41*k+top);
   if(screen==0){
    g.DrawString(Setup.L("Instalar em","Install to"),small,text,21*k,75*k+top);
    using(var box=Round(S(24),S(99)+top,S(272),S(30),S(5)))using(var fill=new SolidBrush(path.BackColor))using(var edge=new Pen(path.Focused?Accent:Line,Math.Max(1,k))){g.FillPath(fill,box);g.DrawPath(edge,box);}
    g.DrawString(Room(),small,muted,21*k,134*k+top);
   }else if(screen==1){
    long total=Interlocked.Read(ref Setup.Total),done=Interlocked.Read(ref Setup.Done);
    double part=total>0?Math.Min(1.0,(double)done/total):0;
    using(var right=new StringFormat{Alignment=StringAlignment.Far}){
     g.DrawString(Setup.Stop?Setup.L("Cancelando…","Cancelling…"):Setup.Status??"",small,text,21*k,112*k+top);
     g.DrawString((int)(part*100)+"%",small,muted,new RectangleF(0,112*k+top,397*k,24*k),right);
    }
    Bar(g,24*k,142*k+top,372*k,8*k,Line);
    if(part>0)Bar(g,24*k,142*k+top,Math.Max(8*k,(float)(372*k*part)),8*k,Accent);
   }else{
    g.DrawString(Setup.L("MOV.3D instalado","MOV.3D is installed"),name,text,21*k,104*k+top);
    TextRenderer.DrawText(g,Setup.Root,small,new Rectangle(S(21),S(136)+top,S(378),S(22)),Muted,TextFormatFlags.PathEllipsis|TextFormatFlags.NoPrefix);
   }
  }
 }
 // What is needed, and what the disk of the chosen folder has.
 string Room(){
  string need=string.Format(Setup.L("Precisa de {0} MB","Needs {0} MB"),(Setup.Need()+(1<<20)-1)>>20);
  string folder=Folder();
  long free=folder==null?-1:Setup.Free(folder);
  return free<0?need:need+" · "+string.Format(CultureInfo.CurrentUICulture,Setup.L("{0:0.#} GB livres","{0:0.#} GB free"),free/1073741824.0);
 }
 static void Bar(Graphics g,float x,float y,float w,float h,Color color){
  using(var path=Round(x,y,w,h,h/2))using(var brush=new SolidBrush(color))g.FillPath(brush,path);
 }
 public static GraphicsPath Round(float x,float y,float w,float h,float r){
  var path=new GraphicsPath();float d=2*r;
  path.AddArc(x,y,d,d,180,90);path.AddArc(x+w-d,y,d,d,270,90);path.AddArc(x+w-d,y+h-d,d,d,0,90);path.AddArc(x,y+h-d,d,d,90,90);path.CloseFigure();
  return path;
 }
}

// A button drawn for the dark window, with a ring around it while it has the keyboard.
class Key:Button {
 public bool Primary;
 bool over;
 public Key(){SetStyle(ControlStyles.UserPaint|ControlStyles.AllPaintingInWmPaint|ControlStyles.OptimizedDoubleBuffer,true);}
 protected override void OnMouseEnter(EventArgs e){over=true;Invalidate();base.OnMouseEnter(e);}
 protected override void OnMouseLeave(EventArgs e){over=false;Invalidate();base.OnMouseLeave(e);}
 protected override void OnPaint(PaintEventArgs e){
  var g=e.Graphics;g.Clear(Parent.BackColor);g.SmoothingMode=SmoothingMode.AntiAlias;
  float k=g.DpiX/96f,m=3*k;
  Color fill=Primary?Color.FromArgb(0x4a,0xe8,0xc9):Color.FromArgb(0x24,0x2a,0x2e);
  using(var path=Window.Round(m,m,Width-2*m,Height-2*m,5*k))using(var brush=new SolidBrush(over?ControlPaint.Light(fill,0.25f):fill))g.FillPath(brush,path);
  if(Focused&&ShowFocusCues)using(var path=Window.Round(k,k,Width-2*k,Height-2*k,7*k))using(var pen=new Pen(Color.FromArgb(0xea,0xef,0xf1),1.5f*k))g.DrawPath(pen,path);
  TextRenderer.DrawText(g,Text,Font,ClientRectangle,Primary?Color.FromArgb(0x06,0x23,0x1d):Color.FromArgb(0xea,0xef,0xf1),TextFormatFlags.HorizontalCenter|TextFormatFlags.VerticalCenter|TextFormatFlags.NoPrefix);
 }
}

// A check box for the dark window.
class Tick:CheckBox {
 public Tick(){SetStyle(ControlStyles.UserPaint|ControlStyles.AllPaintingInWmPaint|ControlStyles.OptimizedDoubleBuffer,true);}
 protected override void OnPaint(PaintEventArgs e){
  var g=e.Graphics;g.Clear(Parent.BackColor);g.SmoothingMode=SmoothingMode.AntiAlias;
  float k=g.DpiX/96f,side=16*k,x=4*k,y=(Height-side)/2;
  using(var path=Window.Round(x,y,side,side,3*k)){
   if(Checked){
    using(var brush=new SolidBrush(Color.FromArgb(0x4a,0xe8,0xc9)))g.FillPath(brush,path);
    using(var pen=new Pen(Color.FromArgb(0x06,0x23,0x1d),2*k))g.DrawLines(pen,new[]{new PointF(x+3.5f*k,y+8*k),new PointF(x+6.5f*k,y+11*k),new PointF(x+12.5f*k,y+5*k)});
   }else using(var pen=new Pen(Color.FromArgb(0xa7,0xb3,0xb9),k))g.DrawPath(pen,path);
  }
  var size=TextRenderer.MeasureText(g,Text,Font,Size,TextFormatFlags.NoPrefix);
  var text=new Rectangle((int)(x+side+6*k),0,size.Width,Height);
  TextRenderer.DrawText(g,Text,Font,text,Color.FromArgb(0xea,0xef,0xf1),TextFormatFlags.VerticalCenter|TextFormatFlags.NoPrefix);
  if(Focused&&ShowFocusCues)using(var path=Window.Round(k,2*k,text.Right+2*k,Height-4*k,4*k))using(var pen=new Pen(Color.FromArgb(0xea,0xef,0xf1),k))g.DrawPath(pen,path);
 }
}
