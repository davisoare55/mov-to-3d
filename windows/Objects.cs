using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using Microsoft.Win32;
using Path=System.IO.Path;
// Objects: what detect.cjs finds, what follow.cjs writes, and their part of the window.

class Found {public string Label,Name,Shape;public double[] Box;public double[][] Outline;}
// Guess: the position was predicted while the object entered or left the picture, not measured.
class ObjFrame {public double[] T,R,Box;public double[][] Outline;public bool Spin,Guess;}
class Tracked {
 public int Id;
 public string Name,Shape,Distance,Rotation;
 public double[] Size;
 // Radius along the axis, [y, r] in parts of the height, for a solid of revolution that is not a straight cylinder.
 public double[][] Profile;
 public ObjFrame[] Frames;
 public int Count{get{return Frames.Count(f=>f!=null);}}
}
// One chosen object. Result is null until it is tracked with its present shape.
class Item {
 public int Id,Frame;
 public string Name,Shape,Fallback;
 public double[] Box,Point;
 public double[][] Outline;
 public Tracked Result;
 public bool Renamed;
 // Where this object is in frame i, if known.
 public double[] BoxAt(int i){return Result==null?(i==Frame?Box:null):Result.Frames[i]==null?null:Result.Frames[i].Box;}
 // Keeps what is needed to track again: the box of the measured frame nearest to "near".
 public void Forget(int near,int first=0,int last=int.MaxValue){
  if(Result==null)return;
  var f=Result.Frames;
  Func<int,bool> usable=i=>i>=first&&i<=last&&i>=0&&i<f.Length&&f[i]!=null&&!f[i].Guess;
  for(int d=0;d<f.Length;d++){
   int i=usable(near-d)?near-d:usable(near+d)?near+d:-1;
   if(i<0)continue;
   Frame=i;Box=f[i].Box;Outline=f[i].Outline;Point=null;break;
  }
  Result=null;
 }
}

// The JSON written by follow.cjs, plus "track": the camera file its scale belongs to.
class ObjectFile {
 public string File,Camera,Track;
 public double F;
 public int Width,Height;
 public List<Tracked> Objects=new List<Tracked>();
 public int[] Range;
 public bool Still{get{return Camera=="still";}}
 public bool Fits(Track track){
  if(track==null)return Still;
  return !Still&&Width==track.Width&&Height==track.Height&&Math.Abs(F-track.F)<1e-6&&(Track==null||string.Equals(Track,Path.GetFileName(track.File),StringComparison.OrdinalIgnoreCase));
 }
 static double[][] Outline(object value){var a=value as object[];return a==null?null:Array.ConvertAll(a,Json.Numbers);}
 static double[] Sized(object value,int n){
  var r=Json.Numbers(value);
  if(r.Length!=n||r.Any(v=>double.IsNaN(v)||double.IsInfinity(v)))throw new Exception(T.BadObjects);
  return r;
 }
 public static ObjectFile Load(string file,Video video){
  var d=(Dictionary<string,object>)Json.Read(System.IO.File.ReadAllText(file,Encoding.UTF8));
  var o=new ObjectFile{File=file,F=Json.Number(d["f"]),Width=(int)Json.Number(d["width"]),Height=(int)Json.Number(d["height"]),Camera=(string)d["camera"],Track=Json.Get(d,"track") as string};
  if(!(o.F>0&&o.Width>0&&o.Height>0)||(o.Camera!="tracked"&&o.Camera!="still")||Math.Abs((double)video.Width*o.Height/(video.Height*(double)o.Width)-1)>.004)throw new Exception(T.BadObjects);
  o.Range=Prefs.Range(d,video.Count);
  foreach(Dictionary<string,object> j in (object[])d["objects"]){
   var t=new Tracked{Id=(int)Json.Number(j["id"]),Name=(string)j["name"],Shape=(string)j["shape"],Distance=Json.Get(j,"distance") as string,Rotation=Json.Get(j,"rotation") as string};
   int sizes=t.Shape=="cylinder"?2:t.Shape=="ball"?1:t.Shape=="box"?3:2;
   t.Size=Sized(j["size"],sizes);
   var shape=Json.Get(j,"profile") as object[];
   if(shape!=null&&t.Shape=="cylinder")t.Profile=Array.ConvertAll(shape,v=>Sized(v,2));
   var frames=(object[])j["frames"];
   if(frames.Length!=video.Count)throw new Exception(T.BadObjects);
   t.Frames=new ObjFrame[frames.Length];
   for(int i=0;i<frames.Length;i++){
    var p=frames[i] as Dictionary<string,object>;
    if(p==null)continue;
    var r=Json.Get(p,"R");
    t.Frames[i]=new ObjFrame{T=Sized(p["t"],3),R=r==null?null:Sized(r,9),Box=Sized(p["box"],4),Outline=Outline(Json.Get(p,"outline")),Spin=Equals(Json.Get(p,"spin"),true),Guess=Equals(Json.Get(p,"guess"),true)};
   }
   o.Objects.Add(t);
  }
  return o;
 }
 // Saved next to a video, newest first.
 public static List<string> Saved(string video){
  var found=new List<string>();
  try{
   string name=Path.GetFileName(video)+".mov3d.objetos";
   foreach(var f in Directory.GetFiles(Path.GetDirectoryName(video),"*.json")){
    var n=Path.GetFileName(f);
    if(n.StartsWith(name,StringComparison.OrdinalIgnoreCase)&&System.Text.RegularExpressions.Regex.IsMatch(n.Substring(name.Length),@"^( \(\d+\))?\.json$",System.Text.RegularExpressions.RegexOptions.IgnoreCase))found.Add(f);
   }
   found.Sort((a,b)=>System.IO.File.GetLastWriteTimeUtc(b).CompareTo(System.IO.File.GetLastWriteTimeUtc(a)));
  }catch{}
  return found;
 }
 // A copy of the file with only these objects, under their present names.
 public string Filtered(IList<Item> keep,ICollection<int> drop){
  var d=(Dictionary<string,object>)Json.Read(System.IO.File.ReadAllText(File,Encoding.UTF8));
  var left=new List<object>();
  foreach(Dictionary<string,object> j in (object[])d["objects"]){
   int id=(int)Json.Number(j["id"]);
   var item=keep.FirstOrDefault(i=>i.Id==id);
   if(drop==null?item==null:drop.Contains(id))continue;
   if(item!=null)j["name"]=item.Name;
   left.Add(j);
  }
  d["objects"]=left.ToArray();
  return Json.Write(d);
 }
}

// The wireframe over the object. Only the front is drawn. Yellow shows the spin, and only a measured one.
static class Mesh {
 static readonly Pen Line=Pen(Theme.Accent,1.1),Edge=Pen(Theme.Accent,1.8),Mark=Pen(Theme.Yellow,2.4);
 static Pen Pen(Brush b,double w){var p=new Pen(b,w){StartLineCap=PenLineCap.Round,EndLineCap=PenLineCap.Round};p.Freeze();return p;}
 struct V {
  public double X,Y,Z;
  public V(double x,double y,double z){X=x;Y=y;Z=z;}
  public static V operator+(V a,V b){return new V(a.X+b.X,a.Y+b.Y,a.Z+b.Z);}
  public static V operator-(V a,V b){return new V(a.X-b.X,a.Y-b.Y,a.Z-b.Z);}
  public static V operator*(double k,V a){return new V(k*a.X,k*a.Y,k*a.Z);}
  public double Dot(V b){return X*b.X+Y*b.Y+Z*b.Z;}
  public double Length{get{return Math.Sqrt(Dot(this));}}
 }
 class Pencil {
  public DrawingContext G;public Rect Area;public ObjectFile File;public double[] R,T;public V Eye;
  Point? To(V p){
   double x=R[0]*p.X+R[1]*p.Y+R[2]*p.Z+T[0],y=R[3]*p.X+R[4]*p.Y+R[5]*p.Z+T[1],z=R[6]*p.X+R[7]*p.Y+R[8]*p.Z+T[2];
   if(!(z>1e-6))return null;
   return new Point(Area.X+(File.F*x/z+File.Width/2.0)/File.Width*Area.Width,Area.Y+(File.F*y/z+File.Height/2.0)/File.Height*Area.Height);
  }
  public void Segment(Pen pen,V a,V b){var p=To(a);var q=To(b);if(p!=null&&q!=null)G.DrawLine(pen,p.Value,q.Value);}
  public bool Sees(V point,V normal){return normal.Dot(Eye-point)>0;}
 }
 static V Around(double angle,double radius,double y){return new V(radius*Math.Cos(angle),y,radius*Math.Sin(angle));}

 public static void Draw(DrawingContext g,Rect area,ObjectFile file,Tracked o,int frame){
  var f=o.Frames[frame];
  if(f==null)return;
  // A predicted position is drawn faded.
  if(f.Guess)g.PushOpacity(.4);
  Solid(g,area,file,o,f);
  if(f.Guess)g.Pop();
 }
 static void Solid(DrawingContext g,Rect area,ObjectFile file,Tracked o,ObjFrame f){
  // Without a pose the solid did not fit this frame: the outline of the cut is all that was measured.
  if(o.Shape=="other"||f.R==null){Outline(g,area,f.Outline,Edge);return;}
  bool turned=o.Rotation!="none",spin=turned&&o.Rotation=="full"&&f.Spin;
  var r=turned?f.R:new double[]{1,0,0,0,1,0,0,0,1};
  var t=f.T;
  var p=new Pencil{G=g,Area=area,File=file,R=r,T=t,Eye=new V(-(r[0]*t[0]+r[3]*t[1]+r[6]*t[2]),-(r[1]*t[0]+r[4]*t[1]+r[7]*t[2]),-(r[2]*t[0]+r[5]*t[1]+r[8]*t[2]))};
  // Without a measured spin the lines stay put as seen from the camera, so no turning is made up.
  double phase=spin?0:Math.Atan2(p.Eye.Z,p.Eye.X)+Math.PI/12;
  if(o.Profile!=null&&o.Profile.Length>1)Lathe(p,o.Profile,o.Size[1],phase);
  else if(o.Shape=="cylinder")Cylinder(p,o.Size[0]/2,o.Size[1]/2,phase,spin);
  else if(o.Shape=="ball")Ball(p,o.Size[0]/2,phase,spin);
  else Box(p,o.Size[0]/2,o.Size[1]/2,o.Size[2]/2,spin);
 }
 public static void Outline(DrawingContext g,Rect area,double[][] points,Pen pen){
  if(points==null||points.Length<2)return;
  var shape=new StreamGeometry();
  using(var c=shape.Open()){
   c.BeginFigure(At(area,points[0]),false,true);
   for(int i=1;i<points.Length;i++)c.LineTo(At(area,points[i]),true,false);
  }
  g.DrawGeometry(null,pen,shape);
 }
 static Point At(Rect a,double[] p){return new Point(a.X+p[0]*a.Width,a.Y+p[1]*a.Height);}

 // A straight cylinder. With the proportions of a can it gets a narrower rim at both ends and the lid ring.
 static void Cylinder(Pencil p,double radius,double half,double phase,bool spin){
  double wide=radius/half;// diameter over height
  bool can=wide>=.45&&wide<=.75;
  double neck=can?Math.Min(.2*half,radius*.4):0,rim=can?radius*.82:radius;
  double[][] side={new[]{rim,-half},new[]{radius,-half+neck},new[]{radius,half-neck},new[]{rim,half}};
  Action<Pen,double> meridian=(pen,a)=>{
   for(int s=0;s<3;s++){
    double r0=side[s][0],y0=side[s][1],r1=side[s+1][0],y1=side[s+1][1],dr=r1-r0,dy=y1-y0;
    var normal=new V(dy*Math.Cos(a),-dr,dy*Math.Sin(a));
    for(int k=0;k<6;k++){
     V u=Around(a,r0+dr*k/6,y0+dy*k/6),v=Around(a,r0+dr*(k+1)/6,y0+dy*(k+1)/6);
     if(p.Sees(.5*(u+v),normal))p.Segment(pen,u,v);
    }
   }
  };
  for(int k=spin?1:0;k<12;k++)meridian(Line,phase+k*Math.PI/6);
  // The two outlines of the body.
  double far=Math.Sqrt(p.Eye.X*p.Eye.X+p.Eye.Z*p.Eye.Z);
  if(far>radius)foreach(int s in new[]{-1,1}){
   double a=Math.Atan2(p.Eye.Z,p.Eye.X)+s*Math.Acos(radius/far);
   for(int k=0;k<3;k++)p.Segment(Edge,Around(a,side[k][0],side[k][1]),Around(a,side[k+1][0],side[k+1][1]));
  }
  double[] rings=can?new[]{-half,-half+neck,-half/3,half/3,half-neck,half}:new[]{-half,-half/3,half/3,half};
  for(int j=0;j<rings.Length;j++){
   double y=rings[j],r=Math.Abs(y)==half?rim:radius;
   for(int k=0;k<60;k++){
    double a=k*Math.PI/30,b=(k+1)*Math.PI/30,m=(a+b)/2;
    V u=Around(a,r,y),v=Around(b,r,y),mid=.5*(u+v);
    bool lid=Math.Abs(y)==half&&p.Sees(mid,new V(0,y,0));
    if(lid||p.Sees(mid,new V(Math.Cos(m),0,Math.Sin(m))))p.Segment(Math.Abs(y)==half?Edge:Line,u,v);
   }
  }
  foreach(double y in new[]{-half,half}){
   if(!p.Sees(new V(0,y,0),new V(0,y,0)))continue;
   if(can)for(int k=0;k<48;k++)p.Segment(Line,Around(k*Math.PI/24,radius*.6,y),Around((k+1)*Math.PI/24,radius*.6,y));
   if(spin)p.Segment(Mark,new V(0,y,0),Around(0,rim,y));
  }
  if(spin)meridian(Mark,0);
 }
 // A solid of revolution: lines that follow the profile from neck to bottom, rings, ends and the two sides.
 static void Lathe(Pencil p,double[][] profile,double height,double phase){
  int n=profile.Length;
  double[] y=profile.Select(v=>v[0]*height).ToArray(),r=profile.Select(v=>v[1]*height).ToArray();
  for(int k=0;k<8;k++){
   double a=phase+k*Math.PI/4;
   for(int s=0;s<n-1;s++){
    var normal=new V((y[s+1]-y[s])*Math.Cos(a),r[s]-r[s+1],(y[s+1]-y[s])*Math.Sin(a));
    for(int i=0;i<4;i++){
     V u=Around(a,r[s]+(r[s+1]-r[s])*i/4,y[s]+(y[s+1]-y[s])*i/4),v=Around(a,r[s]+(r[s+1]-r[s])*(i+1)/4,y[s]+(y[s+1]-y[s])*(i+1)/4);
     if(p.Sees(.5*(u+v),normal))p.Segment(Line,u,v);
    }
   }
  }
  // Rings at the corners of the profile, not closer than a twelfth of the height; the ends always.
  double drawn=y[0];
  for(int j=0;j<n;j++){
   bool end=j==0||j==n-1;
   if(!end&&(y[j]-drawn<height/12||y[n-1]-y[j]<height/20))continue;
   drawn=y[j];
   int a0=Math.Max(0,j-1),a1=Math.Min(n-1,j+1);
   for(int k=0;k<48;k++){
    double a=k*Math.PI/24,b=(k+1)*Math.PI/24,m=(a+b)/2;
    V u=Around(a,r[j],y[j]),v=Around(b,r[j],y[j]),mid=.5*(u+v);
    bool lid=end&&p.Sees(mid,new V(0,j==0?-1:1,0));
    if(lid||p.Sees(mid,new V((y[a1]-y[a0])*Math.Cos(m),r[a0]-r[a1],(y[a1]-y[a0])*Math.Sin(m))))p.Segment(end?Edge:Line,u,v);
   }
  }
  // The sides: at each corner the points where the surface turns away from the camera.
  double far=Math.Sqrt(p.Eye.X*p.Eye.X+p.Eye.Z*p.Eye.Z),toward=Math.Atan2(p.Eye.Z,p.Eye.X);
  foreach(int side in new[]{-1,1}){
   V? last=null;
   for(int j=0;j<n;j++){
    int a0=Math.Max(0,j-1),a1=Math.Min(n-1,j+1);
    double dy=y[a1]-y[a0],dr=r[a1]-r[a0],c=(dy*r[j]+dr*(p.Eye.Y-y[j]))/(dy*far);
    var at=Around(toward+side*Math.Acos(Math.Max(-1,Math.Min(1,c))),r[j],y[j]);
    if(last!=null)p.Segment(Edge,last.Value,at);
    last=at;
   }
  }
 }
 static void Ball(Pencil p,double radius,double phase,bool spin){
  Func<double,double,V> at=(lat,lon)=>new V(radius*Math.Cos(lat)*Math.Cos(lon),radius*Math.Sin(lat),radius*Math.Cos(lat)*Math.Sin(lon));
  Action<Pen,V,V> arc=(pen,u,v)=>{var mid=.5*(u+v);if(p.Sees(mid,mid))p.Segment(pen,u,v);};
  const double step=Math.PI/36;
  for(int k=spin?1:0;k<12;k++)for(int j=-18;j<18;j++)arc(Line,at(j*step,phase+k*Math.PI/6),at((j+1)*step,phase+k*Math.PI/6));
  for(int k=-2;k<=2;k++)for(int j=0;j<72;j++)arc(Line,at(k*Math.PI/6,j*step),at(k*Math.PI/6,(j+1)*step));
  // The rim of the ball as the camera sees it.
  double far=p.Eye.Length;
  if(far>radius){
   V n=(1/far)*p.Eye,u=Math.Abs(n.Y)<.9?new V(n.Z,0,-n.X):new V(0,-n.Z,n.Y);
   u=(1/u.Length)*u;
   var v=new V(n.Y*u.Z-n.Z*u.Y,n.Z*u.X-n.X*u.Z,n.X*u.Y-n.Y*u.X);
   double c=radius/far,s=Math.Sqrt(1-c*c);
   for(int k=0;k<72;k++){
    double a=k*step,b=(k+1)*step;
    p.Segment(Edge,radius*(c*n+(s*Math.Cos(a))*u+(s*Math.Sin(a))*v),radius*(c*n+(s*Math.Cos(b))*u+(s*Math.Sin(b))*v));
   }
  }
  if(spin)for(int j=-18;j<18;j++)arc(Mark,at(j*step,0),at((j+1)*step,0));
 }
 static void Box(Pencil p,double x,double y,double z,bool spin){
  double[] half={x,y,z};
  Func<double[],V> v=a=>new V(a[0],a[1],a[2]);
  for(int axis=0;axis<3;axis++)foreach(int sign in new[]{-1,1}){
   var normal=new double[3];normal[axis]=sign;
   var center=new double[3];center[axis]=sign*half[axis];
   if(!p.Sees(v(center),v(normal)))continue;
   for(int w=1;w<3;w++){
    int i=(axis+w)%3,j=(axis+3-w)%3;
    for(int k=0;k<=3;k++){
     var a=new double[3];var b=new double[3];
     a[axis]=b[axis]=sign*half[axis];a[i]=b[i]=half[i]*(2*k/3.0-1);a[j]=-half[j];b[j]=half[j];
     p.Segment(k==0||k==3?Edge:Line,v(a),v(b));
    }
   }
  }
  if(!spin)return;
  // A loop off the middle, so any turn moves it.
  double at=x/2;
  double[][] c={new[]{-y,-z},new[]{y,-z},new[]{y,z},new[]{-y,z}};
  V[] faces={new V(0,0,-1),new V(0,1,0),new V(0,0,1),new V(0,-1,0)};
  for(int k=0;k<4;k++){
   V a=new V(at,c[k][0],c[k][1]),b=new V(at,c[(k+1)%4][0],c[(k+1)%4][1]);
   if(p.Sees(.5*(a+b),faces[k]))p.Segment(Mark,a,b);
  }
 }
}

public partial class Studio {
 readonly List<Item> items=new List<Item>();
 readonly HashSet<int> removed=new HashSet<int>();
 readonly CheckBox mesh=Theme.Check(T.Mesh);
 ObjectFile objects;
 List<Found> found;
 Child detector,tracker;
 int foundFrame,nextId=1,trackObject,trackOf,trackFrame,trackTotal;
 bool trackSlow;
 bool picking;
 string objectNote,objectWarning,trackStep,trackPartial;
 readonly HashSet<int> trackSeen=new HashSet<int>();
 static readonly string[] Shapes={"cylinder","ball","box","other"};
 static string ShapeName(string shape){return shape=="cylinder"?T.Cylinder:shape=="ball"?T.Ball:shape=="box"?T.BoxShape:T.Other;}
 static Brush ColorOf(Item item){return Theme.Objects[(item.Id-1)%Theme.Objects.Length];}
 // Objects show over a tracked camera, or with a camera that stands still.
 bool ObjectsOn{get{return video!=null&&(state==State.Result||state==State.Ready);}}
 List<Item> Followed{get{return items.Where(i=>i.Result!=null&&i.Result.Count>0).ToList();}}

 void ClearObjects(){
  SaveNames();
  if(detector!=null){detector.Kill();detector=null;}
  items.Clear();removed.Clear();objects=null;found=null;picking=false;objectNote=objectWarning=null;nextId=1;screen.Cursor=null;
 }

 // ---- saved results ----
 // Reads the newest file that fits the camera. Older or damaged ones only give a warning.
 void LoadObjects(){
  objects=null;objectWarning=null;removed.Clear();
  var files=ObjectFile.Saved(videoPath);
  var recent=Recents.Find(videoPath);
  if(recent!=null&&recent.objects!=null&&File.Exists(recent.objects)&&!files.Contains(recent.objects,StringComparer.OrdinalIgnoreCase))files.Insert(0,recent.objects);
  ObjectFile fit=null,old=null;bool damaged=false;
  foreach(var file in files)try{
   var o=ObjectFile.Load(file,video);
   if(o.Fits(track)){fit=o;break;}
   if(old==null)old=o;
  }catch{damaged=true;}
  if(damaged)objectWarning=T.BadObjects;
  var use=fit??(items.Count==0&&track!=null?old:null);
  if(use==null){foreach(var i in items)i.Forget(frame);return;}
  items.Clear();
  foreach(var t in use.Objects){
   var item=new Item{Id=t.Id,Name=t.Name,Fallback=t.Name,Shape=t.Shape,Result=t};
   if(fit==null)item.Forget(0);
   if(item.Box!=null||item.Result!=null)items.Add(item);
  }
  nextId=items.Count==0?1:items.Max(i=>i.Id)+1;
  if(fit!=null)objects=fit;else objectWarning=T.OldObjects;
 }
 void Rewrite(){
  if(objects==null)return;
  try{
   var tmp=objects.File+"."+Guid.NewGuid().ToString("N")+".part";
   File.WriteAllText(tmp,objects.Filtered(items,removed),new UTF8Encoding(false));
   File.Replace(tmp,objects.File,null);
  }catch{objectWarning=T.NamesNotSaved;}
 }
 void SaveNames(){
  if(!items.Any(i=>i.Renamed))return;
  Rewrite();
  foreach(var i in items)i.Renamed=false;
 }

 // ---- choosing ----
 void Detect(Point? at){
  if(Busy||video==null||detector!=null)return;
  Play(false);
  int where=frame;
  var args="detect.cjs "+Child.Quote(videoPath)+" "+where;
  if(at!=null)args+=string.Format(CultureInfo.InvariantCulture," {0:0.#####} {1:0.#####}",at.Value.X,at.Value.Y);
  Child child;
  try{child=detector=Child.Start("node.exe",args);}
  catch(Exception e){objectNote=e.Message;DrawPanel();return;}
  int ticket=generation;
  objectNote=null;if(at==null){found=null;}
  DrawPanel();Refresh(true);
  Task.Run(()=>{
   string error="";List<Found> list=null;
   try{
    string line=null;
    if(child.Listen(l=>{if(l.StartsWith("{"))line=l;},out error)==0){
     list=new List<Found>();
     foreach(Dictionary<string,object> d in (object[])((Dictionary<string,object>)Json.Read(line))["objects"]){
      var outline=Json.Get(d,"outline") as object[];
      list.Add(new Found{Label=Json.Get(d,"label") as string,Name=Json.Get(d,"name") as string??T.ObjectName,Shape=Shapes.Contains(Json.Get(d,"shape") as string)?(string)d["shape"]:"other",
       Box=Json.Numbers(d["box"]),Outline=outline==null?null:Array.ConvertAll(outline,Json.Numbers)});
     }
    }
   }catch{list=null;}
   Ui(ticket,()=>{
    bool canceled=child.Killed;
    if(detector==child)detector=null;
    child.Dispose();
    if(canceled){}
    else if(list==null)objectNote=error.Length>0?error.Split('\n').Last().Trim():T.DetectFailed;
    else if(at!=null){
     if(list.Count==0)objectNote=T.NothingThere;else Add(list[0],where,at);
    }else{found=list;foundFrame=where;objectNote=list.Count==0?T.NothingFound:T.ClickFound;}
    if(state!=State.Tracking&&state!=State.Analyzing)DrawPanel();
    Refresh(true);
   });
  });
 }
 void Add(Found f,int where,Point? at){
  if(found!=null&&foundFrame!=where)found=null;
  var name=f.Name;
  for(int n=2;items.Any(i=>string.Equals(i.Name,name,StringComparison.CurrentCultureIgnoreCase));n++)name=f.Name+" "+n;
  while(items.Any(i=>i.Id==nextId)||removed.Contains(nextId))nextId++;
  items.Add(new Item{Id=nextId++,Name=name,Fallback=name,Shape=f.Shape,Frame=where,Box=f.Box,Outline=f.Outline,Point=at==null?null:new[]{at.Value.X,at.Value.Y}});
 }
 void Remove(Item item){
  items.Remove(item);
  if(item.Result!=null||objects!=null){removed.Add(item.Id);Rewrite();}
  DrawPanel();Refresh(true);
 }
 // The chosen object that covers the same place as a finding.
 Item Chosen(Found f){
  return items.FirstOrDefault(i=>{
   var b=i.BoxAt(foundFrame);
   if(b==null)return false;
   double w=Math.Max(0,Math.Min(b[2],f.Box[2])-Math.Max(b[0],f.Box[0])),h=Math.Max(0,Math.Min(b[3],f.Box[3])-Math.Max(b[1],f.Box[1])),both=w*h;
   return both>.7*((b[2]-b[0])*(b[3]-b[1])+(f.Box[2]-f.Box[0])*(f.Box[3]-f.Box[1])-both);
  });
 }
 static bool Inside(Found f,Point p){return p.X>=f.Box[0]&&p.Y>=f.Box[1]&&p.X<=f.Box[2]&&p.Y<=f.Box[3];}
 void ScreenClick(Point p){
  if(!ObjectsOn||shown!=frame||detector!=null||export!=null)return;
  if(picking){picking=false;screen.Cursor=null;Detect(p);return;}
  if(found==null||foundFrame!=frame)return;
  // Of the boxes under the pointer, the smallest one.
  var hit=found.Where(f=>Inside(f,p)).OrderBy(f=>(f.Box[2]-f.Box[0])*(f.Box[3]-f.Box[1])).FirstOrDefault();
  if(hit==null)return;
  var chosen=Chosen(hit);
  if(chosen!=null)Remove(chosen);else{Add(hit,foundFrame,null);DrawPanel();Refresh(true);}
 }
 void Pick(bool on){
  picking=on;screen.Cursor=on?Cursors.Cross:null;
  if(on)Play(false);
  objectNote=on?T.ClickObject:null;
  DrawPanel();
 }

 // ---- drawing on the preview ----
 void DrawObjects(DrawingContext g,Rect area){
  if(!ObjectsOn||shown!=frame)return;
  if(found!=null&&foundFrame==frame)foreach(var f in found)if(Chosen(f)==null)Select(g,area,f.Box,f.Outline,f.Name,Theme.Muted);
  foreach(var i in items){
   if(i.Result==null){if(i.Frame==frame&&i.Box!=null)Select(g,area,i.Box,i.Outline,i.Name,ColorOf(i));continue;}
   var at=i.Result.Frames[frame];
   if(at==null||mesh.IsChecked!=true||objects==null)continue;
   g.PushClip(new RectangleGeometry(area));
   Mesh.Draw(g,area,objects,i.Result,frame);
   g.Pop();
   NameTag(g,area,at.Box,at.Guess?i.Name+" ("+T.Guessed+")":i.Name,ColorOf(i));
  }
 }
 void Select(DrawingContext g,Rect area,double[] box,double[][] outline,string name,Brush color){
  var pen=new Pen(color,1.6);
  Mesh.Outline(g,area,outline,pen);
  double x0=area.X+box[0]*area.Width,y0=area.Y+box[1]*area.Height,x1=area.X+box[2]*area.Width,y1=area.Y+box[3]*area.Height,n=Math.Min(16,Math.Min(x1-x0,y1-y0)/3);
  foreach(var c in new[]{new[]{x0,y0,n,n},new[]{x1,y0,-n,n},new[]{x0,y1,n,-n},new[]{x1,y1,-n,-n}}){
   g.DrawLine(pen,new Point(c[0],c[1]),new Point(c[0]+c[2],c[1]));g.DrawLine(pen,new Point(c[0],c[1]),new Point(c[0],c[1]+c[3]));
  }
  NameTag(g,area,box,name,color);
 }
 void NameTag(DrawingContext g,Rect area,double[] box,string name,Brush color){
  var text=new FormattedText(name,T.Culture,FlowDirection.LeftToRight,new Typeface(Theme.Font,FontStyles.Normal,FontWeights.Bold,FontStretches.Normal),11,Theme.OnAccent,null,TextFormattingMode.Display,VisualTreeHelper.GetDpi(this).PixelsPerDip){MaxTextWidth=180,MaxLineCount=1,Trimming=TextTrimming.CharacterEllipsis};
  // Also an object partly outside the picture keeps its name inside it.
  double x=Math.Max(area.X,Math.Min(area.Right-text.Width-14,area.X+box[0]*area.Width)),y=Math.Max(area.Y,Math.Min(area.Bottom-text.Height-4,area.Y+box[1]*area.Height-text.Height-10));
  g.DrawRoundedRectangle(color,null,new Rect(x,y,text.Width+14,text.Height+4),3,3);
  g.DrawText(text,new Point(x+7,y+2));
 }
 List<Lane> Lanes(){
  if(state!=State.Result)return null;
  return items.Where(i=>i.Result!=null).Select(i=>new Lane{Name=i.Name,Color=ColorOf(i),Filled=Array.ConvertAll(i.Result.Frames,f=>f!=null),Guess=Array.ConvertAll(i.Result.Frames,f=>f!=null&&f.Guess)})
   .Concat(ChosenParts.Select(p=>new Lane{Name=p.Title,Color=BoneColor,Icon=Theme.Person,Filled=Array.ConvertAll(p.Frames,f=>f!=null)})).ToList();
 }

 // ---- panel ----
 void DrawObjectSection(){
  var section=Section(T.Objects);
  bool free=detector==null&&export==null;
  if(objectWarning!=null)section.Children.Add(Gap(Theme.Label(objectWarning,12,Theme.Amber),8));
  foreach(var item in items)section.Children.Add(Gap(Card(item,free),6));
  var find=Theme.Button(detector!=null?T.CancelSearch:T.FindObjects,null,null,36);
  find.IsEnabled=export==null;
  find.Click+=(s,e)=>{if(detector!=null){detector.Kill();objectNote=null;}else{picking=false;screen.Cursor=null;Detect(null);}};
  section.Children.Add(Gap(find,10));
  var pick=Theme.Button(picking?T.CancelPick:T.PickObject,null,null,36);pick.IsEnabled=free;
  pick.Click+=(s,e)=>Pick(!picking);
  section.Children.Add(Gap(pick,8));
  var note=detector!=null?T.Searching:objectNote;
  if(note!=null)section.Children.Add(Gap(Theme.Label(note,12,Theme.Muted),8));
 }
 // Chosen objects that still have to be tracked: then this is the main action of the window.
 bool Pending{get{return items.Any(i=>i.Result==null);}}
 Button TrackButton(){
  var go=Theme.Button(T.TrackObjects,null,null,48,true,false,15);
  ((TextBlock)((StackPanel)go.Content).Children[0]).TextWrapping=TextWrapping.Wrap;
  go.IsEnabled=detector==null&&export==null;go.Click+=(s,e)=>TrackObjects();
  return go;
 }
 // Two lines: name, shape and remove; then what was measured.
 Border Card(Item item,bool free){
  var content=new StackPanel();
  var top=new DockPanel{Height=26};
  var square=new Rectangle{Width=10,Height=10,RadiusX=2,RadiusY=2,Fill=ColorOf(item),Margin=new Thickness(0,0,6,0),VerticalAlignment=VerticalAlignment.Center};
  DockPanel.SetDock(square,Dock.Left);top.Children.Add(square);
  var drop=Theme.Button(null,T.RemoveObject+": "+item.Name,Theme.Cross,26);drop.Padding=new Thickness(4,0,4,0);drop.Margin=new Thickness(4,0,0,0);drop.IsEnabled=free;
  DockPanel.SetDock(drop,Dock.Right);top.Children.Add(drop);
  drop.Click+=(s,e)=>Remove(item);
  var shape=Theme.Button(ShapeName(item.Shape)+" ▾",T.ShapeField+": "+ShapeName(item.Shape),null,26,false,false,12);
  shape.Width=86;((TextBlock)((StackPanel)shape.Content).Children[0]).TextTrimming=TextTrimming.None;shape.Padding=new Thickness(4,0,4,0);shape.Margin=new Thickness(4,0,0,0);shape.IsEnabled=free;DockPanel.SetDock(shape,Dock.Right);top.Children.Add(shape);
  shape.Click+=(s,e)=>{
   var menu=new ContextMenu{PlacementTarget=shape,Placement=System.Windows.Controls.Primitives.PlacementMode.Bottom};
   foreach(var kind in Shapes){var k=kind;Item(menu,ShapeName(k),()=>{
    if(k==item.Shape)return;
    item.Forget(frame);item.Shape=k;Go(state);
   });}
   menu.IsOpen=true;
  };
  var name=new TextBox{Text=item.Name,MaxLength=60,Background=Theme.Back,Foreground=Theme.Text,CaretBrush=Theme.Text,BorderBrush=Theme.Line,Padding=new Thickness(3,0,3,0),VerticalContentAlignment=VerticalAlignment.Center};
  AutomationProperties.SetName(name,T.ObjectNameField+": "+item.Name);
  name.TextChanged+=(s,e)=>{
   var said=name.Text.Trim();
   item.Name=said.Length>0?said:item.Fallback;item.Renamed=true;
   if(item.Result!=null)item.Result.Name=item.Name;
   Refresh(true);
  };
  name.LostKeyboardFocus+=(s,e)=>SaveNames();
  name.KeyDown+=(s,e)=>{if(e.Key==Key.Enter){Keyboard.ClearFocus();SaveNames();e.Handled=true;}};
  top.Children.Add(name);content.Children.Add(top);
  var r=item.Result;
  string about=r==null?(item.Shape=="other"?T.PickShape:T.NotTracked):r.Count==0?T.NotFollowed:string.Format(T.ObjectSummary,r.Count,Length_(objects==null?null:objects.Range),
   r.Distance=="measured"?T.DistanceMeasured:T.DistanceEstimated,r.Rotation=="full"?(r.Shape=="ball"?T.RotationBall:T.RotationFull):r.Rotation=="axis"?T.RotationAxis:T.RotationNone);
  var line=Theme.Label(about,11,r!=null&&r.Count==0?Theme.Amber:Theme.Muted);
  line.TextWrapping=TextWrapping.NoWrap;line.TextTrimming=TextTrimming.CharacterEllipsis;line.ToolTip=about;line.Margin=new Thickness(0,3,0,0);
  content.Children.Add(line);
  if(Outside(item))content.Children.Add(Gap(Theme.Label(T.ObjectOutside,11,Theme.Amber),2));
  return new Border{Background=Theme.Fill,CornerRadius=new CornerRadius(6),Padding=new Thickness(8,5,8,5),Child=content};
 }

 // ---- tracking ----
 // Chosen out of the stretch: it stays in the list, and is not asked for.
 bool Outside(Item item){
  if(!Ranged)return false;
  if(item.Result==null)return !InStretch(item.Frame);
  return !item.Result.Frames.Skip(rangeA).Take(rangeB-rangeA+1).Any(f=>f!=null);
 }
 List<string> asked=new List<string>();
 void TrackObjects(){
  if(Busy||video==null||items.Count==0||detector!=null)return;
  // Objects that were tracked before are asked for again from their nearest measured frame.
  var wanted=items.Select(i=>{
   var copy=new Item{Id=i.Id,Name=i.Name,Shape=i.Shape,Result=i.Result,Frame=i.Frame,Box=i.Box,Point=i.Point};
   copy.Forget(Math.Max(rangeA,Math.Min(rangeB,frame)),rangeA,rangeB);
   return copy;
  }).Where(c=>c.Box!=null&&InStretch(c.Frame)).ToList();
  if(wanted.Count==0){objectNote=T.AllOutside;DrawPanel();return;}
  Play(false);picking=false;screen.Cursor=null;SaveNames();
  string target=Files.Free(videoPath+".mov3d.objetos.json"),part=target+"."+Guid.NewGuid().ToString("N")+".part";
  if(!Files.Writable(part)){
   MessageBox.Show(this,T.SaveObjectsElsewhere,T.App);
   var dialog=new SaveFileDialog{Filter=T.JsonFilter,FileName=Path.GetFileName(videoPath)+".mov3d.objetos.json",OverwritePrompt=false};
   if(dialog.ShowDialog(this)==true){target=Files.Free(dialog.FileName);part=target+"."+Guid.NewGuid().ToString("N")+".part";}
   if(!Files.Writable(part)){objectNote=T.SaveCanceled;DrawPanel();return;}
  }
  var request=Path.Combine(FrameCache.Folder,"pedido-"+Guid.NewGuid().ToString("N")+".json");
  var camera=track==null?null:track.File;
  Child child;
  try{
   Directory.CreateDirectory(FrameCache.Folder);
   var list=wanted.Select(c=>new Dictionary<string,object>{{"id",c.Id},{"name",c.Name},{"shape",c.Shape},{"frame",c.Frame},{"box",c.Box},{"point",c.Point}}).ToArray();
   File.WriteAllText(request,Json.Write(new Dictionary<string,object>{{"objects",list}}),new UTF8Encoding(false));
   child=Child.Start("node.exe","follow.cjs "+Child.Quote(videoPath)+" "+(camera==null?"-":Child.Quote(camera))+" "+Child.Quote(request)+" "+Child.Quote(part),RangeEnv());
  }catch(Exception e){Delete(request);objectNote=e.Message;DrawPanel();return;}
  tracker=child;trackPartial=part;
  int ticket=generation;
  asked=wanted.Select(c=>c.Name).ToList();relative=true;
  trackObject=0;trackSlow=false;trackOf=asked.Count;trackStep="follow";trackFrame=-1;trackTotal=rangeB-rangeA+1;trackSeen.Clear();objectNote=null;saved=exportError=null;
  Go(State.Tracking);
  Task.Run(()=>{
   int code=-1;string error="";
   try{
    code=child.Listen(line=>{
     if(!line.StartsWith("{"))return;
     Dictionary<string,object> d;
     try{d=(Dictionary<string,object>)Json.Read(line);}catch{return;}
     Ui(ticket,()=>{if(tracker==child&&!child.Killed)OnFollow(d);});
    },out error);
   }catch{}
   Delete(request);
   Ui(ticket,()=>OnTracked(child,code,error,part,target,camera));
  });
 }
 void OnFollow(Dictionary<string,object> d){
  try{
   int o=(int)Json.Number(d["object"]),of=(int)Json.Number(d["of"]),at=(int)Json.Number(d["frame"]),total=(int)Json.Number(d["total"]);
   var step=(string)d["step"];
   if(o!=trackObject||step!=trackStep)trackSeen.Clear();
   trackSlow=Equals(Json.Get(d,"slow"),true);
   trackObject=o;trackOf=of;trackStep=step;trackFrame=at;trackTotal=total;trackSeen.Add(at);
  }catch{return;}
  ShowTracking();
  SetFrame(Math.Max(0,Math.Min(video.Count-1,At(trackFrame))));
 }
 void DrawTracking(){
  var top=Section(T.TrackingTitle);
  var numbers=new DockPanel{Margin=new Thickness(0,10,0,10),Height=44};
  of=Theme.Label("",13,Theme.Muted);of.VerticalAlignment=VerticalAlignment.Bottom;of.Margin=new Thickness(0,0,0,6);DockPanel.SetDock(of,Dock.Right);numbers.Children.Add(of);
  big=Theme.Label("",32,null,true);big.VerticalAlignment=VerticalAlignment.Bottom;numbers.Children.Add(big);
  top.Children.Add(numbers);
  bar=Theme.Bar();top.Children.Add(bar);
  followNote=Theme.Label("",13,Theme.Muted);top.Children.Add(Gap(followNote,10));
  var cancel=Theme.Button(T.CancelObjects,null,null,44,false,false,14);
  cancel.Click+=(s,e)=>{if(tracker!=null){cancel.IsEnabled=false;((TextBlock)((StackPanel)cancel.Content).Children[0]).Text=T.Canceling;tracker.Kill();}};
  footer.Children.Add(cancel);
  ShowTracking();
 }
 // The share of the frames of each step of each object that were really reported.
 void ShowTracking(){
  if(bar==null||trackOf<1)return;
  bool counted=trackFrame>=0&&trackTotal>0;
  bar.IsIndeterminate=!counted;
  int index=Math.Max(0,Math.Min(asked.Count-1,trackObject-1));
  // Object 0: all of them are followed together, before each one gets its shape.
  bool shaping=trackStep=="shape",all=trackObject<1&&asked.Count>1;
  followNote.Text=(all?string.Format(T.TrackingAll,trackOf):string.Format(T.TrackingNow,asked.Count>0?asked[index]:"",index+1,trackOf))+"\n"+(shaping?T.StepShape:T.StepMove)+(trackSlow?"\n"+T.SlowTracking:"");
  if(!counted){big.FontSize=22;big.Text=T.Preparing;of.Text="";return;}
  double done=Math.Min(1.0,(double)trackSeen.Count/trackTotal),part=shaping?.6+.4*(trackObject-1+done)/trackOf:.6*done;
  bar.Value=Math.Max(bar.Value,Math.Min(100,part*100));big.FontSize=32;big.Text=(int)bar.Value+"%";
  of.Text=string.Format(T.FrameOf,Math.Max(1,Math.Min(trackTotal,(Ranged?At(trackFrame)-rangeA:trackFrame)+1)),trackTotal);
 }
 void OnTracked(Child child,int code,string error,string part,string target,string camera){
  bool canceled=child.Killed;
  tracker=null;trackPartial=null;child.Dispose();
  string message=null;ObjectFile loaded=null;
  if(!canceled){
   if(code!=0||!File.Exists(part))message=code==7?T.ExitNoObject:error.Length>0?error:T.FollowFailed;
   else try{
    var d=(Dictionary<string,object>)Json.Read(File.ReadAllText(part,Encoding.UTF8));
    if(camera!=null)d["track"]=Path.GetFileName(camera);
    File.WriteAllText(part,Json.Write(d),new UTF8Encoding(false));
    ObjectFile.Load(part,video);
    // Never overwrite: another file may have taken the name meanwhile.
    for(int i=0;;i++){target=Files.Free(target);try{File.Move(part,target);break;}catch(IOException){if(i>5)throw;}}
    loaded=ObjectFile.Load(target,video);
   }catch(Exception e){message=e.Message;}
  }
  Delete(part);
  if(loaded!=null){
   objects=loaded;removed.Clear();objectWarning=null;found=null;
   foreach(var i in items){
    var r=loaded.Objects.FirstOrDefault(o=>o.Id==i.Id);
    if(r!=null){i.Forget(0);i.Result=r;i.Name=r.Name;i.Shape=r.Shape;}else i.Forget(0);
   }
   bool still=camera==null;
   if(still)problem=null;
   Remember(still?"objetos":Status(track),still?null:track.File);
   // Show the first measured frame.
   var first=Followed.FirstOrDefault();
   Go(State.Result);
   SetFrame(first==null?rangeA:Array.FindIndex(first.Result.Frames,f=>f!=null));
   return;
  }
  objectNote=message;
  Go(Measured?State.Result:State.Ready);
  SetFrame(rangeA);
 }
}
