using System;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Diagnostics;
using System.Windows.Forms;
using System.Security.Cryptography;
using Microsoft.Win32;
[assembly: AssemblyVersion("0.2.1.5")]
class Setup {
 // In the language of Windows.
 static string L(string pt,string en){return CultureInfo.CurrentUICulture.TwoLetterISOLanguageName=="pt"?pt:en;}
 static string hash(Stream s){using(var h=SHA256.Create())return BitConverter.ToString(h.ComputeHash(s));}
 static bool valid(string dest){
 foreach(var name in Assembly.GetExecutingAssembly().GetManifestResourceNames()){
 string f=Path.Combine(dest,name);
 if(!File.Exists(f))return false;
 using(var a=File.OpenRead(f))using(var b=Assembly.GetExecutingAssembly().GetManifestResourceStream(name))if(hash(a)!=hash(b))return false;
 }
 return true;
 }
 [STAThread] static int Main(string[] args){
 bool quiet=args.Length==1&&args[0]=="/quiet";
 try{
 if(!Environment.Is64BitOperatingSystem || Convert.ToInt32(Registry.GetValue(@"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\NET Framework Setup\NDP\v4\Full","Release",0))<528040)throw new Exception(L("Use Windows 11 com .NET Framework 4.8 ou superior. Verifique o Windows Update.","Use Windows 11 with .NET Framework 4.8 or later. Check Windows Update."));
 string root=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"MOV3D");
 Directory.CreateDirectory(root);
 using(var guard=File.Open(Path.Combine(root,"install.lock"),FileMode.OpenOrCreate,FileAccess.Write,FileShare.None)){
 string dest=Path.Combine(root,"Build5");
 if(!valid(dest)){
 if(Directory.Exists(dest))dest+="-"+Assembly.GetExecutingAssembly().ManifestModule.ModuleVersionId.ToString("N");
 if(!valid(dest)){
 string temp=dest+"-"+Guid.NewGuid().ToString("N");
 Directory.CreateDirectory(temp);
 foreach(var name in Assembly.GetExecutingAssembly().GetManifestResourceNames())
 using(var input=Assembly.GetExecutingAssembly().GetManifestResourceStream(name))
 using(var output=File.Open(Path.Combine(temp,name),FileMode.CreateNew))input.CopyTo(output);
 if(!valid(temp))throw new IOException(L("Falha de integridade","Integrity check failed"));
 if(Directory.Exists(dest))Directory.Move(dest,dest+".bak-"+Guid.NewGuid().ToString("N"));
 Directory.Move(temp,dest);
 }}
 string app=Path.Combine(dest,"MOV3D.exe");
 if(!quiet){
 try{
 dynamic shell=Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
 dynamic link=shell.CreateShortcut(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs),"MOV.3D Build 5.lnk"));
 link.TargetPath=app;link.WorkingDirectory=dest;link.Save();
 }catch{Process.Start("explorer.exe","\""+dest+"\"");}
 Process.Start(new ProcessStartInfo(app){WorkingDirectory=dest});
 }
 return 0;
 }
 }catch(Exception e){if(!quiet)MessageBox.Show(e.Message,"MOV.3D");return 1;}
 }
}
