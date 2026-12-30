using System;
using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Principal;
using System.Text.RegularExpressions;
using System.Windows.Forms;
using Microsoft.Win32;
[assembly: AssemblyVersion("0.5.0.6")]
// MOV3D-Uninstall.exe [/quiet], run from inside the installed folder. /admin <folder> is the elevated copy of itself.
static class Uninstall {
 const string Key=@"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\MOV3D";
 static string self,dest,root;
 [DllImport("user32.dll")] static extern bool SetProcessDPIAware();
 static string L(string pt,string en){return CultureInfo.CurrentUICulture.TwoLetterISOLanguageName=="pt"?pt:en;}

 [STAThread] static int Main(string[] args){
  bool quiet=Array.IndexOf(args,"/quiet")>=0;
  try{
   int at=Array.IndexOf(args,"/admin");
   bool child=at>=0&&at+1<args.Length;
   if(!child)foreach(var a in args)if(a!="/quiet")throw new ArgumentException(L("Uso: MOV3D-Uninstall.exe [/quiet]","Usage: MOV3D-Uninstall.exe [/quiet]"));
   SetProcessDPIAware();
   self=Assembly.GetExecutingAssembly().Location;
   dest=Path.GetDirectoryName(self);
   root=Path.GetDirectoryName(dest);
   // Only an installed folder is ever touched, and never through a link.
   if(root==null||!Regex.IsMatch(Path.GetFileName(dest),@"^Build\d+$",RegexOptions.IgnoreCase)||!File.Exists(Path.Combine(dest,"MOV3D.exe"))||Linked(dest))
    throw new Exception(L("O desinstalador só funciona dentro da pasta instalada do MOV.3D.","The uninstaller only works inside the installed MOV.3D folder."));
   // The folder must not be held by this process.
   Environment.CurrentDirectory=Environment.SystemDirectory;
   string keep=child?args[at+1]:Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"MOV3D");
   if(!child){
    Idle();
    if(!quiet&&MessageBox.Show(L("Remover o MOV.3D deste computador? As suas preferências e a IA de profundidade baixada ficam em %LOCALAPPDATA%\\MOV3D.","Remove MOV.3D from this computer? Your preferences and the downloaded depth AI stay in %LOCALAPPDATA%\\MOV3D."),"MOV.3D",MessageBoxButtons.YesNo,MessageBoxIcon.Question,MessageBoxDefaultButton.Button2)!=DialogResult.Yes)return 1;
   }
   Idle();
   if(!child&&!Admin()&&(Same(Registered(RegistryHive.LocalMachine),root)||!Writable(dest)||!Writable(root))){
    int code=Elevate(keep,quiet);
    if(code<0)return 1;
    if(code!=0)throw new Exception(L("Não foi possível remover o MOV.3D. Feche o programa e tente de novo.","MOV.3D could not be removed. Close the program and try again."));
    // What belongs to this user, who may not be the administrator.
    Forget();
   }else Remove(keep);
   if(!quiet&&!child)MessageBox.Show(L("MOV.3D removido.","MOV.3D was removed."),"MOV.3D");
   return 0;
  }catch(Exception e){if(quiet)Console.Error.WriteLine(e.Message);else MessageBox.Show(e.Message,"MOV.3D");return 1;}
 }
 // The exit code of the elevated copy, or -1 when the user refused it (or quiet, with no permission).
 static int Elevate(string keep,bool quiet){
  if(quiet){Console.Error.WriteLine(L("Sem permissão para remover. Abra como administrador.","No permission to remove. Run as administrator."));return -1;}
  try{
   using(var p=Process.Start(new ProcessStartInfo(self,"/quiet /admin "+Quote(keep)){Verb="runas",UseShellExecute=true,WorkingDirectory=Environment.SystemDirectory})){p.WaitForExit();return p.ExitCode;}
  }catch(Win32Exception e){if(e.NativeErrorCode==1223)return -1;throw;}
 }
 static void Remove(string keep){
  using(File.Open(Path.Combine(root,"install.lock"),FileMode.OpenOrCreate,FileAccess.Write,FileShare.None)){
   Keep(keep);
   // MOV3D.exe goes last, so that a failed removal can be tried again.
   string app=Path.Combine(dest,"MOV3D.exe");
   foreach(var f in Directory.GetFiles(dest))if(!Same(f,self)&&!Same(f,app))Delete(f);
   foreach(var d in Directory.GetDirectories(dest))Tree(d);
   Delete(app);
  }
  Delete(Path.Combine(root,"install.lock"));
  Forget();
  Last();
 }
 // A depth AI copied into the program folder is never lost. A copy takes the permissions of its new place.
 static void Keep(string folder){
  string model=Path.Combine(dest,"depth.onnx"),kept=Path.Combine(folder,"depth.onnx");
  if(!File.Exists(model)||File.Exists(kept))return;
  Directory.CreateDirectory(folder);
  string part=kept+"."+Guid.NewGuid().ToString("N")+".part";
  try{File.Copy(model,part);File.Move(part,kept);}finally{if(File.Exists(part))File.Delete(part);}
 }
 static void Delete(string file){
  if(!File.Exists(file))return;
  File.SetAttributes(file,FileAttributes.Normal);File.Delete(file);
 }
 static bool Linked(string folder){return (File.GetAttributes(folder)&FileAttributes.ReparsePoint)!=0;}
 // A junction or a symbolic link leaves; what it points to stays.
 static void Tree(string folder){
  if(!Linked(folder)){
   foreach(var f in Directory.GetFiles(folder))Delete(f);
   foreach(var d in Directory.GetDirectories(folder))Tree(d);
  }
  Directory.Delete(folder);
 }
 // Shortcuts into this folder and the entry of Windows that names it.
 static void Forget(){
  foreach(var place in new[]{Environment.SpecialFolder.Programs,Environment.SpecialFolder.DesktopDirectory,Environment.SpecialFolder.CommonPrograms,Environment.SpecialFolder.CommonDesktopDirectory})
   try{
    string link=Path.Combine(Environment.GetFolderPath(place),"MOV.3D.lnk");
    if(!File.Exists(link))continue;
    dynamic shell=Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
    string target=shell.CreateShortcut(link).TargetPath;
    if(target.StartsWith(root.TrimEnd('\\')+"\\",StringComparison.OrdinalIgnoreCase))File.Delete(link);
   }catch{}
  foreach(var hive in new[]{RegistryHive.CurrentUser,RegistryHive.LocalMachine})
   try{
    if(Same(Registered(hive),root))using(var b=RegistryKey.OpenBaseKey(hive,RegistryView.Registry64))b.DeleteSubKeyTree(Key,false);
   }catch{}
 }
 // A running program cannot delete itself: cmd waits for this one to end. rmdir without /s only takes empty folders.
 static void Last(){
  var start=new ProcessStartInfo(Path.Combine(Environment.SystemDirectory,"cmd.exe"),
   "/d /v:on /s /c \"(for /l %n in (1,1,3600) do @if exist \"!MOV3D_SELF!\" (\"!MOV3D_PING!\" -n 2 127.0.0.1 >nul & del /f /q \"!MOV3D_SELF!\")) & rmdir \"!MOV3D_DEST!\" & rmdir \"!MOV3D_ROOT!\"\""){UseShellExecute=false,CreateNoWindow=true,WorkingDirectory=Environment.SystemDirectory};
  // Paths travel in variables, so that & and % in them mean nothing to cmd.
  start.EnvironmentVariables["MOV3D_SELF"]=self;start.EnvironmentVariables["MOV3D_DEST"]=dest;start.EnvironmentVariables["MOV3D_ROOT"]=root;
  start.EnvironmentVariables["MOV3D_PING"]=Path.Combine(Environment.SystemDirectory,"PING.EXE");
  Process.Start(start).Dispose();
 }
 // A running program cannot be opened for writing.
 static void Idle(){
  foreach(var f in Directory.GetFiles(dest)){
   if(Same(f,self)||!Regex.IsMatch(f,@"\.(exe|dll|node)$",RegexOptions.IgnoreCase)||(File.GetAttributes(f)&FileAttributes.ReadOnly)!=0)continue;
   try{using(File.Open(f,FileMode.Open,FileAccess.ReadWrite,FileShare.None)){}}
   catch(IOException){throw Open();}
   // No permission is not the same as in use: that is for the elevated copy to find out.
   catch(UnauthorizedAccessException){if(Admin())throw Open();}
  }
  foreach(var p in Process.GetProcesses())using(p){
   try{if(p.Id!=Process.GetCurrentProcess().Id&&p.MainModule.FileName.StartsWith(dest+"\\",StringComparison.OrdinalIgnoreCase)&&!Same(p.MainModule.FileName,self))throw Open();}
   catch(Win32Exception){}
   catch(InvalidOperationException){}
  }
 }
 static Exception Open(){return new IOException(L("Feche o MOV.3D e tente de novo.","Close MOV.3D and try again."));}
 static bool Writable(string folder){
  try{using(File.Create(Path.Combine(folder,"mov3d-"+Guid.NewGuid().ToString("N")+".tmp"),1,FileOptions.DeleteOnClose)){}return true;}
  catch(UnauthorizedAccessException){return false;}
 }
 static bool Admin(){using(var id=WindowsIdentity.GetCurrent())return new WindowsPrincipal(id).IsInRole(WindowsBuiltInRole.Administrator);}
 static string Registered(RegistryHive hive){
  using(var b=RegistryKey.OpenBaseKey(hive,RegistryView.Registry64))
  using(var k=b.OpenSubKey(Key))return k==null?null:k.GetValue("InstallLocation") as string;
 }
 static bool Same(string a,string b){return a!=null&&b!=null&&string.Equals(a.TrimEnd('\\'),b.TrimEnd('\\'),StringComparison.OrdinalIgnoreCase);}
 static string Quote(string s){return "\""+Regex.Replace(s,@"(\\+)$","$1$1")+"\"";}
}
