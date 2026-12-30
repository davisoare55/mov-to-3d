using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using Path=System.IO.Path;
// The stretch of the video to work on, remembered per video, and the other choices kept between sessions.

static class Prefs {
 static string File_{get{return Path.Combine(Recents.Folder,"opcoes.json");}}
 static Dictionary<string,object> Load(){
  try{return (Dictionary<string,object>)Json.Read(File.ReadAllText(File_,Encoding.UTF8));}catch{return new Dictionary<string,object>();}
 }
 static void Save(Dictionary<string,object> d){
  try{Directory.CreateDirectory(Recents.Folder);File.WriteAllText(File_,Json.Write(d),new UTF8Encoding(false));}catch{}
 }
 // "pt" or "en". Without a choice: Portuguese on a Portuguese Windows, English elsewhere.
 public static string Language{
  get{var v=Json.Get(Load(),"language") as string;return v=="pt"||v=="en"?v:CultureInfo.CurrentUICulture.TwoLetterISOLanguageName=="pt"?"pt":"en";}
  set{var d=Load();d["language"]=value;Save(d);}
 }
 public static bool Wireframe{
  get{return Equals(Json.Get(Load(),"wireframe"),true);}
  set{var d=Load();d["wireframe"]=value;Save(d);}
 }
 static List<object> Stretches(Dictionary<string,object> d){var a=Json.Get(d,"trechos") as object[];return a==null?new List<object>():a.ToList();}
 static bool Of(object entry,string video){
  var e=entry as Dictionary<string,object>;
  return e!=null&&string.Equals(Json.Get(e,"path") as string,video,StringComparison.OrdinalIgnoreCase);
 }
 // First and last frame, or null for the whole video. A video with another number of frames starts afresh.
 public static int[] Stretch(string video,int count){
  try{
   foreach(var x in Stretches(Load()).Where(x=>Of(x,video))){
    var e=(Dictionary<string,object>)x;
    int a=(int)Json.Number(e["a"]),b=(int)Json.Number(e["b"]);
    if((int)Json.Number(e["frames"])==count&&a>=0&&b>a&&b<count)return new[]{a,b};
   }
  }catch{}
  return null;
 }
 public static void Stretch(string video,int count,int a,int b){
  var d=Load();var list=Stretches(d);
  list.RemoveAll(x=>Of(x,video));
  if(a>0||b<count-1)list.Insert(0,new Dictionary<string,object>{{"path",video},{"a",a},{"b",b},{"frames",count}});
  d["trechos"]=list.Take(200).ToArray();Save(d);
 }
 // The "range" of a saved JSON: the stretch it was made with. Null for the whole video.
 public static int[] Range(Dictionary<string,object> d,int count){
  var a=Json.Get(d,"range") as object[];
  if(a==null||a.Length!=2)return null;
  int first=(int)Json.Number(a[0]),last=(int)Json.Number(a[1]);
  return first>=0&&last>first&&last<count?new[]{first,last}:null;
 }
}

public partial class Studio {
 int rangeA,rangeB;
 // Whether the frame numbers of the running work count from the start of the stretch.
 bool relative;
 Border rangeRow;
 TextBlock rangeText;
 bool Ranged{get{return video!=null&&(rangeA>0||rangeB<video.Count-1);}}
 bool InStretch(int i){return i>=rangeA&&i<=rangeB;}
 // For the processes that take the stretch. Nothing at all for the whole video.
 string[] RangeEnv(){return Ranged?new[]{"MOV3D_RANGE",rangeA+"-"+rangeB}:new string[0];}
 // The video frame of a progress line. The counts are of the stretch; a number that can only be a video frame is taken as one.
 int At(int f){
  if(!Ranged)return f;
  if(f<rangeA)relative=true;else if(f>rangeB-rangeA)relative=false;
  return relative?rangeA+f:f;
 }
 // First and last frame a saved result covers, and how many that is.
 int[] Covered(int[] range){return range??new[]{0,video.Count-1};}
 int Length_(int[] range){var c=Covered(range);return c[1]-c[0]+1;}

 void LoadRange(){
  var saved=Prefs.Stretch(videoPath,video.Count);
  rangeA=saved==null?0:saved[0];rangeB=saved==null?video.Count-1:saved[1];
  ShowRange();
 }
 // At least two frames. done: the choice is settled, so it is saved and the panel redrawn.
 void SetRange(int a,int b,bool done){
  if(video==null||Working||video.Count<2)return;
  a=Math.Max(0,Math.Min(video.Count-2,a));b=Math.Max(a+1,Math.Min(video.Count-1,b));
  rangeA=a;rangeB=b;
  ShowRange();
  if(done){Prefs.Stretch(videoPath,video.Count,a,b);DrawPanel();}
  Refresh(true);
 }
 // I and O: the start or the end at the current frame. A mark past the other end opens that end again.
 void Mark(bool start){
  if(video==null)return;
  if(start)SetRange(frame,frame<rangeB?rangeB:video.Count-1,true);
  else SetRange(frame>rangeA?rangeA:0,frame,true);
 }
 Border RangeRow(){
  var row=new DockPanel();
  var whole=Theme.Button(T.WholeVideo,null,null,26,false,false,12);whole.ToolTip=T.WholeVideoHint;
  whole.Click+=(s,e)=>SetRange(0,video.Count-1,true);
  DockPanel.SetDock(whole,Dock.Right);row.Children.Add(whole);
  rangeText=Theme.Label("",12,Theme.Yellow);rangeText.TextWrapping=TextWrapping.NoWrap;rangeText.TextTrimming=TextTrimming.CharacterEllipsis;row.Children.Add(rangeText);
  return rangeRow=new Border{Background=Theme.Header,Padding=new Thickness(16,4,16,4),BorderBrush=Theme.Line,BorderThickness=new Thickness(0,1,0,0),Child=row,Visibility=Visibility.Collapsed};
 }
 void ShowRange(){
  rangeRow.Visibility=Ranged?Visibility.Visible:Visibility.Collapsed;
  if(!Ranged)return;
  rangeText.Text=string.Format(T.Culture,T.RangeLine,video.Times[rangeA].ToString("0.0",T.Culture),video.End(rangeB).ToString("0.0",T.Culture),rangeB-rangeA+1);
  ((Button)((DockPanel)rangeRow.Child).Children[0]).IsEnabled=!Working;
 }
}
