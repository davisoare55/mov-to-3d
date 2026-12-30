using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
// Preview frames come from the app's FFmpeg, not from the codecs of Windows. They are kept as JPEG
// in one temporary file, so any frame can be reached exactly and little memory is used.
class FrameCache:IDisposable {
 public static readonly string Folder=Path.Combine(Recents.Folder,"cache");
 public const int Longest=960;
 public volatile bool Done,Failed,Full;
 readonly List<long> ends=new List<long>();
 readonly object gate=new object();
 readonly string file;
 Stream store;
 Child ffmpeg;
 bool closed;
 public int Count{get{lock(gate)return ends.Count;}}
 // Removes what earlier runs left behind. A file still in use by another window stays.
 public static void Sweep(){
  try{foreach(var f in Directory.GetFiles(Folder,"preview-*.mjpg"))try{File.Delete(f);}catch{}}catch{}
 }
 public FrameCache(string video,int width,int height){
  double k=Math.Min(1.0,(double)Longest/Math.Max(width,height));
  int w=Math.Max(2,(int)Math.Round(width*k)),h=Math.Max(2,(int)Math.Round(height*k));
  Directory.CreateDirectory(Folder);
  file=Path.Combine(Folder,"preview-"+Guid.NewGuid().ToString("N")+".mjpg");
  // No write buffer: a full disk fails on the write itself, never later while reading.
  store=new FileStream(file,FileMode.CreateNew,FileAccess.ReadWrite,FileShare.Read,1);
  var thread=new Thread(()=>Fill(video,w,h)){IsBackground=true,Priority=ThreadPriority.BelowNormal};
  thread.SetApartmentState(ApartmentState.STA);
  thread.Start();
 }
 void Fill(string video,int w,int h){
  try{
   var child=Child.Start("ffmpeg.exe","-v error -nostdin -protocol_whitelist file -i "+Child.Quote(video)+" -vf scale="+w+":"+h+" -fps_mode passthrough -pix_fmt rgb24 -f rawvideo pipe:1");
   lock(gate){if(closed){child.Kill();child.Dispose();return;}ffmpeg=child;}
   child.Process.ErrorDataReceived+=(s,e)=>{};child.Process.BeginErrorReadLine();
   var input=child.Process.StandardOutput.BaseStream;
   var pixels=new byte[w*h*3];
   for(;;){
    int used=0,n;
    while(used<pixels.Length&&(n=input.Read(pixels,used,pixels.Length-used))>0)used+=n;
    if(used<pixels.Length)break;
    var encoder=new JpegBitmapEncoder{QualityLevel=85};
    encoder.Frames.Add(BitmapFrame.Create(BitmapSource.Create(w,h,96,96,PixelFormats.Rgb24,null,pixels,w*3)));
    var jpeg=new MemoryStream();encoder.Save(jpeg);
    lock(gate){
     if(closed)return;
     store.Seek(0,SeekOrigin.End);jpeg.WriteTo(store);ends.Add(store.Length);
    }
   }
   Failed=Count==0;
  }catch(Exception e){
   // ERROR_HANDLE_DISK_FULL and ERROR_DISK_FULL: what was cached so far stays usable.
   int code=Marshal.GetHRForException(e)&0xFFFF;
   if(e is IOException&&(code==39||code==112))Full=true;else Failed=true;
   if(ffmpeg!=null)ffmpeg.Kill();
  }
  Done=true;
 }
 public BitmapSource Get(int i){
  byte[] data;
  lock(gate){
   if(closed||i<0||i>=ends.Count)return null;
   long start=i==0?0:ends[i-1];
   data=new byte[ends[i]-start];
   store.Seek(start,SeekOrigin.Begin);
   for(int used=0;used<data.Length;)used+=store.Read(data,used,data.Length-used);
  }
  var image=new BitmapImage();
  image.BeginInit();image.CacheOption=BitmapCacheOption.OnLoad;image.StreamSource=new MemoryStream(data);image.EndInit();image.Freeze();
  return image;
 }
 public void Dispose(){
  Child child;
  lock(gate){
   if(closed)return;
   closed=true;child=ffmpeg;ffmpeg=null;
   store.Dispose();
  }
  if(child!=null){child.Kill();try{child.Process.WaitForExit(2000);}catch{}child.Dispose();}
  try{File.Delete(file);}catch{}
 }
}

// The picture and, over it, crosses of a fixed size on screen.
class Screen:Drawn {
 BitmapSource picture;
 IList<double> points;
 double gridWidth,gridHeight,ratio=16.0/9;
 string note;
 static readonly Pen Cross=new Pen(Theme.Accent,1.3);
 public Action<DrawingContext,Rect> Overlay;
 public Action<Point> Click;// in fractions of the picture
 Rect shownArea;
 public void Format(int width,int height){ratio=(double)width/height;InvalidateVisual();}
 public void Show(BitmapSource image,IList<double> crosses,double width,double height,string message){
  picture=image;points=crosses;gridWidth=width;gridHeight=height;note=message;InvalidateVisual();
 }
 protected override void OnMouseLeftButtonDown(MouseButtonEventArgs e){
  var p=e.GetPosition(this);
  if(Click!=null&&!shownArea.IsEmpty&&shownArea.Contains(p)){e.Handled=true;Click(new Point((p.X-shownArea.X)/shownArea.Width,(p.Y-shownArea.Y)/shownArea.Height));}
 }
 protected override void OnRender(DrawingContext g){
  g.DrawRectangle(Theme.Back,null,new Rect(RenderSize));
  shownArea=Rect.Empty;
  double w=Math.Max(0,ActualWidth-60),h=Math.Max(0,ActualHeight-28);
  if(w<1||h<1)return;
  double width=Math.Min(w,h*ratio),height=width/ratio;
  var area=new Rect((ActualWidth-width)/2,(ActualHeight-height)/2,width,height);
  if(picture!=null){
   g.DrawImage(picture,area);
   if(points!=null&&gridWidth>0)for(int i=0;i+1<points.Count;i+=2){
    double x=area.X+points[i]/gridWidth*area.Width,y=area.Y+points[i+1]/gridHeight*area.Height;
    g.DrawLine(Cross,new Point(x-3.5,y),new Point(x+3.5,y));g.DrawLine(Cross,new Point(x,y-3.5),new Point(x,y+3.5));
   }
   shownArea=area;
   if(Overlay!=null)Overlay(g,area);
  }
  if(note!=null){
   // Over a picture the message goes to its lower edge, on a plate of its own.
   var text=new FormattedText(note,T.Culture,FlowDirection.LeftToRight,new Typeface(Theme.Font,FontStyles.Normal,FontWeights.Normal,FontStretches.Normal),13,Theme.Muted,null,TextFormattingMode.Display,VisualTreeHelper.GetDpi(this).PixelsPerDip){MaxTextWidth=Math.Max(100,width),TextAlignment=TextAlignment.Center};
   double top=picture==null?ActualHeight/2-text.Height/2:area.Bottom-text.Height-18;
   if(picture!=null)g.DrawRoundedRectangle(Theme.Panel,null,new Rect(ActualWidth/2-text.Width/2-12,top-7,text.Width+24,text.Height+14),6,6);
   g.DrawText(text,new Point(ActualWidth/2-text.MaxTextWidth/2,top));
  }
 }
}

// An object in the timeline.
class Lane {public string Name,Icon=Theme.Cube;public Brush Color;public bool[] Filled,Guess;}
// Ruler, the camera and object tracks with their measured stretches, the needle and the handles of the chosen stretch.
class Timeline:Drawn {
 const double Left=176,Right=16,Top=10;
 Video video;
 bool[] filled;
 IList<Lane> lanes;
 int frame,first,last,dragged;// dragged: 1 the start handle, 2 the end handle
 public Action<int> Seek;
 public Action<int,int,bool> Stretch;
 public Timeline(){Height=68;Focusable=true;Cursor=Cursors.Hand;}
 public void Show(Video source,bool[] measured,int current,IList<Lane> objects,int from,int to){
  video=source;filled=measured;frame=current;lanes=objects;first=from;last=to;Height=68+28*(objects==null?0:objects.Count);InvalidateVisual();
 }
 double Span{get{return Math.Max(1,ActualWidth-Left-Right);}}
 FormattedText Text(string s,double size,Brush color){
  return new FormattedText(s,T.Culture,FlowDirection.LeftToRight,new Typeface(Theme.Font,FontStyles.Normal,FontWeights.Normal,FontStretches.Normal),size,color,null,TextFormattingMode.Display,VisualTreeHelper.GetDpi(this).PixelsPerDip);
 }
 protected override void OnRender(DrawingContext g){
  g.DrawRectangle(Theme.Header,null,new Rect(RenderSize));
  double track=Top+16+8;
  var icon=new Pen(Theme.Accent,1.8){StartLineCap=PenLineCap.Round,EndLineCap=PenLineCap.Round,LineJoin=PenLineJoin.Round};
  g.PushTransform(new TranslateTransform(16,track+2));g.PushTransform(new ScaleTransform(16/24.0,16/24.0));
  g.DrawGeometry(null,icon,Geometry.Parse(Theme.CameraIcon));
  g.Pop();g.Pop();
  var label=Text(T.Camera,13,Theme.Text);g.DrawText(label,new Point(40,track+10-label.Height/2));
  g.DrawRoundedRectangle(Theme.Fill,null,new Rect(Left,track,Span,20),3,3);
  for(int i=0;lanes!=null&&i<lanes.Count;i++){
   double top=track+28*(i+1);
   var cube=new Pen(lanes[i].Color,1.8){LineJoin=PenLineJoin.Round};
   g.PushTransform(new TranslateTransform(16,top+2));g.PushTransform(new ScaleTransform(16/24.0,16/24.0));
   g.DrawGeometry(null,cube,Geometry.Parse(lanes[i].Icon));
   g.Pop();g.Pop();
   var called=Text(lanes[i].Name,13,Theme.Text);called.MaxTextWidth=Left-52;called.MaxLineCount=1;called.Trimming=TextTrimming.CharacterEllipsis;
   g.DrawText(called,new Point(40,top+10-called.Height/2));
   g.DrawRoundedRectangle(Theme.Fill,null,new Rect(Left,top,Span,20),3,3);
  }
  if(video==null||video.Count==0)return;
  double length=video.Length;
  // Ruler: the smallest round step that leaves room between the labels.
  double[] steps={.1,.2,.5,1,2,5,10,15,30,60,120,300,600,900,1800,3600};
  double step=steps[steps.Length-1];
  foreach(var s in steps)if(s/length*Span>=Math.Max(80,Span/6)){step=s;break;}
  double needle=Left+video.Times[Math.Min(frame,video.Count-1)]/length*Span;
  g.DrawRectangle(Theme.Text,null,new Rect(needle-1,8,2,ActualHeight-18));
  for(int i=0;i*step<=length+1e-6;i++){
   var t=Text(string.Format(T.Culture,T.Seconds,Math.Round(i*step,1)),11,Theme.Muted);
   double x=Left+i*step/length*Span;
   x=Math.Max(Left,Math.Min(Left+Span-t.Width,i==0?x:x-t.Width/2));
   g.DrawRectangle(Theme.Header,null,new Rect(x-2,1,t.Width+4,Top-1+t.Height));
   g.DrawText(t,new Point(x,Top));
  }
  Stretches(g,filled,null,track,Theme.Accent);
  for(int i=0;lanes!=null&&i<lanes.Count;i++)Stretches(g,lanes[i].Filled,lanes[i].Guess,track+28*(i+1),lanes[i].Color);
  // Outside the chosen stretch everything is darker; the two handles sit on the ruler.
  double a=StartX,b=EndX,bottom=ActualHeight;
  if(a>Left+.5)g.DrawRectangle(Dim,null,new Rect(Left,track-3,a-Left,bottom-track+3));
  if(b<Left+Span-.5)g.DrawRectangle(Dim,null,new Rect(b,track-3,Left+Span-b,bottom-track+3));
  // With the whole video chosen they are only there to be taken.
  bool whole=first==0&&last>=video.Count-1;
  if(whole)g.PushOpacity(.55);
  foreach(var h in new[]{new[]{a,-7.0},new[]{b,7.0}}){
   g.DrawRoundedRectangle(Theme.Yellow,null,new Rect(Math.Min(h[0],h[0]+h[1]),2,7,track-6),2,2);
   if(!whole)g.DrawRectangle(Theme.Yellow,null,new Rect(h[0]-(h[1]<0?1:0),2,1,bottom-4));
  }
  if(whole)g.Pop();
 }
 static readonly Brush Dim=Theme.Color("#b0111416");
 double X(double time){return Left+time/video.Length*Span;}
 double StartX{get{return X(video.Times[Math.Min(first,video.Count-1)]);}}
 double EndX{get{return X(video.End(Math.Min(last,video.Count-1)));}}
 // guess: frames whose position was predicted; their stretches are paler.
 void Stretches(DrawingContext g,bool[] measured,bool[] guess,double top,Brush color){
  if(measured!=null)for(int i=0;i<measured.Length&&i<video.Count;){
   if(!measured[i]){i++;continue;}
   bool pale=guess!=null&&guess[i];
   int j=i;while(j+1<measured.Length&&j+1<video.Count&&measured[j+1]&&(guess!=null&&guess[j+1])==pale)j++;
   double a=X(video.Times[i]),b=X(video.End(j));
   if(pale)g.PushOpacity(.4);
   g.DrawRoundedRectangle(color,null,new Rect(a,top+3,Math.Max(1,b-a),14),2,2);
   if(pale)g.Pop();
   i=j+1;
  }
 }
 int FrameAt(double x){return video.At(Math.Max(0,Math.Min(1,(x-Left)/Span))*video.Length);}
 // The handle under the pointer, if any.
 int Handle(Point p){
  if(video==null||video.Count<2||Stretch==null||p.Y>Top+22)return 0;
  double a=Math.Abs(p.X-(StartX-3)),b=Math.Abs(p.X-(EndX+3));
  return Math.Min(a,b)>8?0:a<=b?1:2;
 }
 // The end handle stands after its frame, so the pointer picks the frame before it.
 void Drag(double x,bool done){
  int i=FrameAt(dragged==1?x+3:x-3-Span*.5/video.Count);
  if(dragged==1)Stretch(Math.Min(i,last-1),last,done);else Stretch(first,Math.Max(i,first+1),done);
  if(Seek!=null)Seek(dragged==1?first:last);
 }
 void Go(double x){
  if(video!=null&&video.Count>0&&Seek!=null)Seek(FrameAt(x));
 }
 protected override void OnMouseLeftButtonDown(MouseButtonEventArgs e){
  var p=e.GetPosition(this);
  if(!IsEnabled||p.X<Left-12)return;
  e.Handled=true;
  // Twice on the ruler: the whole video again.
  if(e.ClickCount==2&&p.Y<=Top+22&&video!=null&&Stretch!=null){dragged=0;ReleaseMouseCapture();Stretch(0,video.Count-1,true);return;}
  dragged=Handle(p);
  if(dragged==0&&p.X<Left-8)return;
  CaptureMouse();
  if(dragged==0)Go(p.X);
 }
 protected override void OnMouseMove(MouseEventArgs e){
  var p=e.GetPosition(this);
  if(IsMouseCaptured){if(dragged==0)Go(p.X);else Drag(p.X,false);return;}
  int handle=Handle(p),lane=(int)Math.Floor((p.Y-Top-24)/28)-1;
  Cursor=handle!=0?Cursors.SizeWE:Cursors.Hand;
  var tip=handle==1?T.HandleStart:handle==2?T.HandleEnd:video!=null&&p.X>=Left&&lanes!=null&&lane>=0&&lane<lanes.Count&&lanes[lane].Guess!=null&&lanes[lane].Guess[FrameAt(p.X)]?T.Guessed:null;
  if(!Equals(ToolTip,tip))ToolTip=tip;
 }
 protected override void OnMouseLeftButtonUp(MouseButtonEventArgs e){
  if(IsMouseCaptured&&dragged!=0)Drag(e.GetPosition(this).X,true);
  dragged=0;ReleaseMouseCapture();
 }
}
