using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Web.Script.Serialization;
// A process in its own job object: it and everything it starts die on Kill, or when the app goes away.
class Child:IDisposable {
 [StructLayout(LayoutKind.Sequential)] struct Limits {
  public long ProcessTime,JobTime;public uint Flags;public UIntPtr MinSet,MaxSet;public uint Active;public UIntPtr Affinity;public uint Priority,Scheduling;
  public ulong ReadOps,WriteOps,OtherOps,ReadBytes,WriteBytes,OtherBytes;public UIntPtr ProcessMemory,JobMemory,PeakProcess,PeakJob;
 }
 [DllImport("kernel32.dll")] static extern IntPtr CreateJobObject(IntPtr security,string name);
 [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(IntPtr job,int kind,ref Limits info,int size);
 [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(IntPtr job,IntPtr process);
 [DllImport("kernel32.dll")] static extern bool TerminateJobObject(IntPtr job,uint code);
 [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);
 public static readonly string Root=AppDomain.CurrentDomain.BaseDirectory;
 public Process Process;
 public bool Killed;
 IntPtr job;
 public static Child Start(string program,string args,params string[] environment){
  var info=new ProcessStartInfo(Path.Combine(Root,program),args){UseShellExecute=false,CreateNoWindow=true,WorkingDirectory=Root,RedirectStandardOutput=true,RedirectStandardError=true,StandardOutputEncoding=Encoding.UTF8,StandardErrorEncoding=Encoding.UTF8};
  info.EnvironmentVariables.Remove("NODE_OPTIONS");info.EnvironmentVariables.Remove("NODE_PATH");
  info.EnvironmentVariables.Remove("MOV3D_RANGE");info.EnvironmentVariables.Remove("MOV3D_WIREFRAME");
  // The engines speak the language of the window.
  info.EnvironmentVariables["MOV3D_LANG"]=T.En?"en":"pt";
  for(int i=0;i+1<environment.Length;i+=2)info.EnvironmentVariables[environment[i]]=environment[i+1];
  var child=new Child();
  child.job=CreateJobObject(IntPtr.Zero,null);
  var limits=new Limits{Flags=0x2000};// kill on job close
  SetInformationJobObject(child.job,9,ref limits,Marshal.SizeOf(typeof(Limits)));
  child.Process=System.Diagnostics.Process.Start(info);
  AssignProcessToJobObject(child.job,child.Process.Handle);
  return child;
 }
 public void Kill(){
  lock(this){Killed=true;if(job!=IntPtr.Zero)TerminateJobObject(job,1);}
  try{if(!Process.HasExited)Process.Kill();}catch{}
 }
 // Reads a program that says when it is finished. One that then does not close within five seconds is ended here:
 // its work is done, and only the graphics card is holding it.
 public int Listen(Action<string> line,out string error){
  string last="";
  Process.ErrorDataReceived+=(s,e)=>{if(e.Data!=null&&e.Data.Trim().Length>0)last=e.Data.Trim();};Process.BeginErrorReadLine();
  string text;int finished=-1;bool told=false;
  while(!told&&(text=Process.StandardOutput.ReadLine())!=null){
   if(text.StartsWith("{\"finished\":")){finished=int.Parse(text.Substring(12).TrimEnd('}'),CultureInfo.InvariantCulture);told=true;}
   else line(text);
  }
  if(told&&!Process.WaitForExit(5000)){
   lock(this){if(job!=IntPtr.Zero)TerminateJobObject(job,1);}
   try{if(!Process.HasExited)Process.Kill();}catch{}
  }
  Process.WaitForExit();
  error=last;
  return told?finished:Process.ExitCode;
 }
 public void Dispose(){
  lock(this){if(job!=IntPtr.Zero)CloseHandle(job);job=IntPtr.Zero;}
  Process.Dispose();
 }
 public static string Quote(string path){return "\""+path+"\"";}
}

static class Json {
 public static object Read(string text){return new JavaScriptSerializer{MaxJsonLength=int.MaxValue,RecursionLimit=100}.DeserializeObject(text);}
 public static string Write(object value){return new JavaScriptSerializer{MaxJsonLength=int.MaxValue}.Serialize(value);}
 public static double Number(object value){return Convert.ToDouble(value,CultureInfo.InvariantCulture);}
 public static double[] Numbers(object value){
  var a=(object[])value;var r=new double[a.Length];
  for(int i=0;i<a.Length;i++)r[i]=Number(a[i]);
  return r;
 }
 public static object Get(Dictionary<string,object> d,string key){object v;return d.TryGetValue(key,out v)?v:null;}
}

class Video {
 public string Path;
 public int Width,Height;
 public double Fps;
 public double[] Times;
 public int Count{get{return Times==null?0:Times.Length;}}
 public double Length{get{return Count==0?0:Times[Count-1]+1/Fps;}}
 // Frames sit on a regular grid. Otherwise the rate varies and only the real times count.
 public bool Constant{get{for(int i=0;i<Count;i++)if(Math.Abs(Times[i]*Fps-i)>=.25)return false;return true;}}
 // H:MM:SS:FF as After Effects shows it, counting frames at the rounded rate. i may be Count, for the total.
 public string Stamp(int i,bool constant){
  int rate=Math.Max(1,(int)Math.Round(Fps));
  long frames=i;
  if(!constant){
   double t=i<Count?Times[i]:Length;long whole=(long)Math.Floor(t+1e-6);
   frames=whole*rate+Math.Max(0,Math.Min(rate-1,(int)Math.Floor((t-whole)*rate+1e-3)));
  }
  long s=frames/rate;
  return string.Format("{0}:{1:00}:{2:00}:{3:00}",s/3600,s/60%60,s%60,frames%rate);
 }
 public double End(int i){return i+1<Count?Times[i+1]:Length;}
 // Last frame that starts at or before t.
 public int At(double t){
  int low=0,high=Count-1;
  while(low<high){int mid=(low+high+1)/2;if(Times[mid]<=t+1e-6)low=mid;else high=mid-1;}
  return low;
 }
}

class Pose {public double[] C,R;}

// The camera mode JSON written by video.cjs.
class Track {
 public string File;
 public double F,Error=double.NaN;
 public int Width=480,Height=270;
 public bool Rotation,Measured,Crowded;
 public Pose[] Frames;
 public double[][] Cloud,Seen;
 public int[] Range;
 int[] order;
 public int Count{get{int n=0;foreach(var p in Frames)if(p!=null)n++;return n;}}
 public static Track Load(string file,Video video){
  var d=(Dictionary<string,object>)Json.Read(System.IO.File.ReadAllText(file,Encoding.UTF8));
  var t=new Track{File=file,F=Json.Number(d["f"])};
  if(d.ContainsKey("width")){t.Width=(int)Json.Number(d["width"]);t.Height=(int)Json.Number(d["height"]);}
  if(!(t.F>0&&t.Width>0&&t.Height>0)||Math.Abs((double)video.Width*t.Height/(video.Height*(double)t.Width)-1)>.004)throw new Exception(T.BadTrack);
  var frames=(object[])d["frames"];
  if(frames.Length!=video.Count)throw new Exception(T.BadTrack);
  t.Range=Prefs.Range(d,frames.Length);
  t.Frames=new Pose[frames.Length];
  for(int i=0;i<frames.Length;i++){
   var p=frames[i] as Dictionary<string,object>;
   if(p==null)continue;
   t.Frames[i]=new Pose{C=Json.Numbers(p["C"]),R=Json.Numbers(p["R"])};
   if(t.Frames[i].C.Length!=3||t.Frames[i].R.Length!=9)throw new Exception(T.BadTrack);
  }
  t.Cloud=Array.ConvertAll((object[])d["cloud"],Json.Numbers);
  if(d.ContainsKey("seen"))t.Seen=Array.ConvertAll((object[])d["seen"],Json.Numbers);
  t.Rotation=Json.Get(d,"motion") as string=="rotation";
  // Measured on a synthetic shot: with a walking camera and a large person the position was off by 20%.
  t.Crowded=!t.Rotation&&Json.Get(d,"people")!=null&&Json.Number(d["people"])>=.15;
  t.Measured=Json.Get(d,"focal") as string=="medida";
  var error=Json.Get(d,"error");
  if(error!=null)t.Error=Json.Number(error);
  // A fixed pseudo random order, so the same points are drawn in every frame.
  t.order=new int[t.Cloud.Length];var key=new uint[t.Cloud.Length];
  for(int j=0;j<t.order.Length;j++){t.order[j]=j;key[j]=unchecked((uint)(j+1)*2654435761u);}
  Array.Sort(key,t.order);
  return t;
 }
 // Where the cloud falls in frame i, as x,y pairs in analysis pixels. Unmeasured frames have nothing.
 public List<double> Project(int i){
  var r=new List<double>();
  var pose=Frames[i];
  if(pose==null)return r;
  var R=pose.R;var C=pose.C;
  foreach(int j in order){
   if(Seen!=null&&(i<Seen[j][0]||i>Seen[j][1]))continue;
   double x=Cloud[j][0]-C[0],y=Cloud[j][1]-C[1],z=Cloud[j][2]-C[2],depth=R[6]*x+R[7]*y+R[8]*z;
   if(!(depth>1e-6))continue;
   double u=F*(R[0]*x+R[1]*y+R[2]*z)/depth+Width/2.0,v=F*(R[3]*x+R[4]*y+R[5]*z)/depth+Height/2.0;
   if(u<0||v<0||u>Width||v>Height)continue;
   r.Add(u);r.Add(v);
   if(r.Count==600)break;
  }
  return r;
 }
}

// Names that never overwrite: file.ext, file (2).ext and so on.
static class Files {
 public static string Free(string path){
  if(!File.Exists(path)&&!Directory.Exists(path))return path;
  string folder=Path.GetDirectoryName(path),name=Path.GetFileNameWithoutExtension(path),ext=Path.GetExtension(path);
  for(int i=2;;i++){var p=Path.Combine(folder,name+" ("+i+")"+ext);if(!File.Exists(p)&&!Directory.Exists(p))return p;}
 }
 // Tracks saved next to a video, newest first.
 public static List<string> Tracks(string video){
  var found=new List<string>();
  try{
   string name=Path.GetFileName(video)+".mov3d";
   foreach(var f in Directory.GetFiles(Path.GetDirectoryName(video),"*.json")){
    var n=Path.GetFileName(f);
    if(!n.StartsWith(name,StringComparison.OrdinalIgnoreCase))continue;
    var rest=n.Substring(name.Length,n.Length-name.Length-5);
    if(System.Text.RegularExpressions.Regex.IsMatch(rest,@"^( \(\d+\))?$"))found.Add(f);
   }
   found.Sort((a,b)=>File.GetLastWriteTimeUtc(b).CompareTo(File.GetLastWriteTimeUtc(a)));
  }catch{}
  return found;
 }
 public static bool Writable(string path){
  try{using(new FileStream(path,FileMode.CreateNew)){}File.Delete(path);return true;}catch{return false;}
 }
}

class Recent {public string path,state,json,objects,people,depth;public int width,height;public double duration;}
static class Recents {
 public static readonly string Folder=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"MOV3D");
 static readonly string file=Path.Combine(Folder,"recentes.json");
 public static List<Recent> Load(){
  var list=new List<Recent>();
  try{
   foreach(Dictionary<string,object> d in (object[])Json.Read(File.ReadAllText(file,Encoding.UTF8)))
    if(list.Count<8)list.Add(new Recent{path=(string)d["path"],state=(string)d["state"],json=Json.Get(d,"json") as string,objects=Json.Get(d,"objects") as string,people=Json.Get(d,"people") as string,depth=Json.Get(d,"depth") as string,width=(int)Json.Number(d["width"]),height=(int)Json.Number(d["height"]),duration=Json.Number(d["duration"])});
  }catch{}
  return list;
 }
 static void Save(List<Recent> list){
  try{
   Directory.CreateDirectory(Folder);
   var tmp=file+".tmp";File.WriteAllText(tmp,Json.Write(list),new UTF8Encoding(false));
   if(File.Exists(file))File.Replace(tmp,file,null);else File.Move(tmp,file);
  }catch{}
 }
 public static Recent Find(string path){return Load().Find(r=>string.Equals(r.path,path,StringComparison.OrdinalIgnoreCase));}
 public static void Remove(string path){var list=Load();list.RemoveAll(r=>string.Equals(r.path,path,StringComparison.OrdinalIgnoreCase));Save(list);}
 public static void Clear(){Save(new List<Recent>());}
 public static void Put(Recent item){
  var list=Load();list.RemoveAll(r=>string.Equals(r.path,item.path,StringComparison.OrdinalIgnoreCase));
  list.Insert(0,item);
  if(list.Count>8)list.RemoveRange(8,list.Count-8);
  Save(list);
 }
}
