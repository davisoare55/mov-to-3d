using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Media.Imaging;
using Microsoft.Win32;
using Path=System.IO.Path;
// The depth map: its model (downloaded once, on request), the run of depth.cjs, the folder it makes and its preview.

// A folder of depth.cjs: one 16 bit PNG per frame plus depth.json.
class DepthMaps {
 public string Folder;
 // One file per video frame; null outside the stretch the map was made with.
 public string[] Frames;
 public int Count;
 // Null when the folder is not a complete map of this video.
 public static DepthMaps Load(string folder,Video video){
  try{
   var d=(Dictionary<string,object>)Json.Read(File.ReadAllText(Path.Combine(folder,"depth.json"),Encoding.UTF8));
   int count=(int)Json.Number(d["frames"]),first=Json.Get(d,"first")==null?0:(int)Json.Number(d["first"]);
   if((Json.Get(d,"first")==null?count!=video.Count:first<0||count<1||first+count>video.Count)||(int)Json.Number(d["width"])!=video.Width||(int)Json.Number(d["height"])!=video.Height)return null;
   var files=Directory.GetFiles(folder,"*.png").OrderBy(f=>f.Length).ThenBy(f=>f,StringComparer.Ordinal).ToArray();
   if(files.Length!=count)return null;
   var frames=new string[video.Count];files.CopyTo(frames,first);
   return new DepthMaps{Folder=folder,Frames=frames,Count=count};
  }catch{return null;}
 }
 // Next to the video: <video>-profundidade, or -depth when made in English, then (2), (3)... Both are found.
 public static List<string> Saved(string video){
  var found=new List<string>();
  try{
   string name=Path.GetFileName(video);
   foreach(var f in Directory.GetDirectories(Path.GetDirectoryName(video))){
    var n=Path.GetFileName(f);
    if(n.StartsWith(name,StringComparison.OrdinalIgnoreCase)&&System.Text.RegularExpressions.Regex.IsMatch(n.Substring(name.Length),@"^-(profundidade|depth)( \(\d+\))?$",System.Text.RegularExpressions.RegexOptions.IgnoreCase))found.Add(f);
   }
   found.Sort((a,b)=>Directory.GetLastWriteTimeUtc(b).CompareTo(Directory.GetLastWriteTimeUtc(a)));
  }catch{}
  return found;
 }
 public static string Suffix{get{return T.En?"-depth":"-profundidade";}}
 public static string Free(string path){
  var p=path;
  for(int i=2;File.Exists(p)||Directory.Exists(p);i++)p=path+" ("+i+")";
  return p;
 }
}

// The network of the depth map is too big for the installer. It is fetched once, only when asked, and checked.
static class DepthModel {
 public static string Url="https://huggingface.co/looplj/video-depth-anything-small-onnx/resolve/ff810849333df46d37ea18a885fc11689661fe96/video-depth-anything-small-dynamic-fp32.onnx";
 public const long Size=116528885;
 const string Hash="eb5926ad36741e911c43cb010cc2f74604aa524744feeaf57979c178ede4bb99";
 // %LOCALAPPDATA%\MOV3D
 public static string Folder=Recents.Folder;
 public static bool Present{get{return File.Exists(Path.Combine(Child.Root,"depth.onnx"))||File.Exists(Path.Combine(Folder,"depth.onnx"));}}
 public class Bad:Exception{public Bad(string message):base(message){}}
 // Into a temporary file, renamed only after size and hash agree. Abort the request to cancel.
 public static void Get(HttpWebRequest request,string part,Action<long> progress){
  request.Timeout=request.ReadWriteTimeout=30000;request.UserAgent="MOV3D";
  long total=0;
  using(var response=request.GetResponse())using(var input=response.GetResponseStream())using(var output=File.Open(part,FileMode.CreateNew))using(var sha=SHA256.Create()){
   var buffer=new byte[1<<17];int n;
   while((n=input.Read(buffer,0,buffer.Length))>0){
    total+=n;
    if(total>Size)throw new Bad(T.DownloadWrong);
    output.Write(buffer,0,n);sha.TransformBlock(buffer,0,n,null,0);progress(total);
   }
   sha.TransformFinalBlock(buffer,0,0);
   if(total<Size)throw new IOException(T.DownloadFailed);
   if(BitConverter.ToString(sha.Hash).Replace("-","").ToLowerInvariant()!=Hash)throw new Bad(T.DownloadWrong);
  }
  var final=Path.Combine(Folder,"depth.onnx");
  if(!File.Exists(final))File.Move(part,final);
 }
}

public partial class Studio {
 DepthMaps depth;
 readonly CheckBox depthView=Theme.Check(T.Depth);
 string depthQuality="rapida",depthNote,depthWarning;
 BitmapSource depthPicture;
 int depthShown=-1;

 void LoadDepth(){
  depth=null;depthNote=depthWarning=null;depthShown=-1;depthView.IsChecked=false;
  var folders=DepthMaps.Saved(videoPath);
  var recent=Recents.Find(videoPath);
  if(recent!=null&&recent.depth!=null&&Directory.Exists(recent.depth)&&!folders.Contains(recent.depth,StringComparer.OrdinalIgnoreCase))folders.Insert(0,recent.depth);
  foreach(var f in folders)if((depth=DepthMaps.Load(f,video))!=null)break;
 }
 // The map of a frame for the preview, decoded small; the last one is kept.
 BitmapSource DepthFrame(int i){
  if(depth==null||i<0||i>=depth.Frames.Length||depth.Frames[i]==null)return null;
  if(depthShown==i)return depthPicture;
  try{
   var image=new BitmapImage();
   image.BeginInit();image.CacheOption=BitmapCacheOption.OnLoad;image.CreateOptions=BitmapCreateOptions.IgnoreImageCache;
   image.DecodePixelWidth=Math.Max(2,(int)(video.Width*Math.Min(1.0,(double)FrameCache.Longest/Math.Max(video.Width,video.Height))));
   image.UriSource=new Uri(depth.Frames[i]);image.EndInit();image.Freeze();
   depthPicture=image;depthShown=i;return image;
  }catch{return null;}
 }

 // ---- panel ----
 void DrawDepthSection(){
  var section=Section(T.DepthTitle);
  bool free=detector==null&&export==null;
  var quality=new UniformGrid{Rows=1,Margin=new Thickness(0,8,0,0)};
  foreach(var q in new[]{new[]{"rapida",T.QualityFast,T.QualityFastNote},new[]{"alta",T.QualityHigh,T.QualityHighNote}}){
   var key=q[0];bool on=depthQuality==key;
   var b=Theme.Button(q[1],q[1]+": "+q[2],null,44);
   var text=new StackPanel();
   text.Children.Add(new TextBlock{Text=q[1],HorizontalAlignment=HorizontalAlignment.Center});
   text.Children.Add(new TextBlock{Text=q[2],FontSize=11,Foreground=Theme.Muted,HorizontalAlignment=HorizontalAlignment.Center});
   b.Content=text;b.BorderBrush=on?Theme.Accent:Theme.Line;b.BorderThickness=new Thickness(on?2:1);b.IsEnabled=free;
   if(quality.Children.Count>0)b.Margin=new Thickness(6,0,0,0);
   b.Click+=(s,e)=>{depthQuality=key;DrawPanel();};
   quality.Children.Add(b);
  }
  section.Children.Add(quality);
  bool there=DepthModel.Present;
  var go=Theme.Button(there?T.MakeDepth:T.GetDepthModel,null,null,36);go.IsEnabled=free;
  ((TextBlock)((StackPanel)go.Content).Children[0]).TextWrapping=TextWrapping.Wrap;
  go.Click+=(s,e)=>{if(DepthModel.Present)MakeDepth();else DownloadModel();};
  section.Children.Add(Gap(go,8));
  if(!there)section.Children.Add(Gap(Theme.Label(T.DepthModelNote,12,Theme.Muted),8));
  if(depthNote!=null)section.Children.Add(Gap(Theme.Label(depthNote,12,Theme.Amber),8));
  if(depth==null)return;
  if(depthWarning!=null)section.Children.Add(Gap(Theme.Label(depthWarning,12,Theme.Amber),8));
  var row=new DockPanel{Margin=new Thickness(0,8,0,0)};
  var folder=Theme.Button(T.OpenFolder,T.OpenDepthFolder,Theme.Folder,30);var path=depth.Folder;
  folder.Click+=(s,e)=>Process.Start("explorer.exe",Child.Quote(path));
  DockPanel.SetDock(folder,Dock.Right);row.Children.Add(folder);
  var name=Theme.Label(string.Format(T.DepthReady,depth.Count),12,Theme.Accent);name.ToolTip=path;name.Margin=new Thickness(0,0,8,0);row.Children.Add(name);
  section.Children.Add(row);
  section.Children.Add(Gap(Theme.Label(T.DepthOnlyAfter,12,Theme.Muted),8));
 }

 // ---- download ----
 void DownloadModel(){
  if(Busy||video==null||detector!=null)return;
  Play(false);depthNote=null;
  string part=Path.Combine(DepthModel.Folder,"depth.onnx."+Guid.NewGuid().ToString("N")+".part");
  HttpWebRequest request;
  try{
   Directory.CreateDirectory(DepthModel.Folder);
   // What an interrupted run left behind.
   foreach(var f in Directory.GetFiles(DepthModel.Folder,"depth.onnx.*.part"))try{File.Delete(f);}catch{}
   request=(HttpWebRequest)WebRequest.Create(DepthModel.Url);
  }catch(Exception e){depthNote=e.Message;DrawPanel();return;}
  int ticket=generation;bool canceled=false;Task task=null;
  StartJob(T.DownloadTitle,T.DepthModelNote,null,T.CancelDownload,T.ConfirmCloseDownload,()=>{canceled=true;request.Abort();},()=>{
   try{if(task!=null)task.Wait(5000);}catch{}
   Delete(part);
  });
  var last=Stopwatch.StartNew();
  task=Task.Run(()=>{
   string error=null;
   try{
    DepthModel.Get(request,part,done=>{
     if(last.ElapsedMilliseconds<200)return;
     last.Restart();
     Ui(ticket,()=>{if(state!=State.Job||canceled)return;jobPercent=done*100.0/DepthModel.Size;jobOf=string.Format(T.Megabytes,(done+500000)/1000000,(DepthModel.Size+500000)/1000000);ShowJob();});
    });
   }catch(DepthModel.Bad e){error=e.Message;}
   catch(Exception e){int code=System.Runtime.InteropServices.Marshal.GetHRForException(e)&0xFFFF;error=code==39||code==112?T.DownloadDisk:T.DownloadFailed;}
   Delete(part);
   Ui(ticket,()=>{
    EndJob();
    depthNote=canceled||DepthModel.Present?null:error;
    Go(jobFrom);
   });
  });
 }

 // ---- the run ----
 void MakeDepth(){
  if(Busy||video==null||detector!=null)return;
  Play(false);picking=false;screen.Cursor=null;depthNote=null;
  string target=DepthMaps.Free(videoPath+DepthMaps.Suffix);
  if(!Files.Writable(target+"."+Guid.NewGuid().ToString("N")+".tmp")){
   MessageBox.Show(this,T.SaveDepthElsewhere,T.App);
   var dialog=new SaveFileDialog{FileName=Path.GetFileName(videoPath)+DepthMaps.Suffix,OverwritePrompt=false};
   if(dialog.ShowDialog(this)!=true||!Files.Writable(dialog.FileName+"."+Guid.NewGuid().ToString("N")+".tmp")){depthNote=T.SaveCanceled;DrawPanel();return;}
   target=DepthMaps.Free(dialog.FileName);
  }
  Child child;
  try{child=Child.Start("node.exe","depth.cjs "+Child.Quote(videoPath)+" "+Child.Quote(target)+" "+depthQuality,new[]{"LOCALAPPDATA",Path.GetDirectoryName(DepthModel.Folder)}.Concat(RangeEnv()).ToArray());}
  catch(Exception e){depthNote=e.Message;DrawPanel();return;}
  int ticket=generation,id=child.Process.Id;string warning=null;relative=true;
  StartJob(T.DepthTitle,T.DepthLoading,T.FollowingDepth,T.CancelDepth,T.ConfirmCloseDepth,child.Kill,()=>{
   try{child.Process.WaitForExit(5000);}catch{}
   RemovePartial(target,id);
  });
  Task.Run(()=>{
   int code=-1;string error="";
   try{
    code=child.Listen(line=>{
     if(!line.StartsWith("{"))return;
     Dictionary<string,object> d;
     try{d=(Dictionary<string,object>)Json.Read(line);}catch{return;}
     var said=Json.Get(d,"warning") as string;
     if(said!=null)warning=said;
     Ui(ticket,()=>{if(state==State.Job&&!child.Killed)OnDepthStep(d);});
    },out error);
   }catch{}
   // A canceled or failed run leaves its working folder behind.
   if(code!=0||child.Killed){try{child.Process.WaitForExit(5000);}catch{}RemovePartial(target,id);}
   Ui(ticket,()=>{
    bool canceled=child.Killed;
    child.Dispose();EndJob();
    var made=canceled?null:DepthMaps.Load(target,video);
    if(made!=null){
     depth=made;depthShown=-1;depthWarning=warning;depthView.IsChecked=true;saved=exportError=null;
     var before=Recents.Find(videoPath);
     if(before!=null){before.depth=target;Recents.Put(before);}
    }else if(!canceled)depthNote=code==8?T.DepthNoModel:error.Length>0?error:T.DepthFailed;
    Go(jobFrom);
   });
  });
 }
 void OnDepthStep(Dictionary<string,object> d){
  var warning=Json.Get(d,"warning") as string;
  if(warning!=null){jobWarning=warning;ShowJob();return;}
  int at,total;bool write;
  try{at=(int)Json.Number(d["frame"]);total=(int)Json.Number(d["total"]);write=(string)d["step"]=="write";}catch{return;}
  jobPercent=total<1?-1:at*100.0/total;jobNote=write?T.DepthWriting:T.DepthModelRun;jobOf=string.Format(T.FrameOf,Math.Min(total,at),total);
  ShowJob();
  SetFrame(Math.Max(0,Math.Min(video.Count-1,At(at-1))));
 }
 // Only the working folder of that very process. The driver may hold a file for a moment.
 static void RemovePartial(string target,int id){
  var left=target+".parcial-"+id;
  for(int i=0;i<20&&Directory.Exists(left);i++)try{Directory.Delete(left,true);}catch{System.Threading.Thread.Sleep(250);}
 }
}
