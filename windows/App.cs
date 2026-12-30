using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Shapes;
using System.Windows.Shell;
using System.Windows.Threading;
using Microsoft.Win32;
[assembly: AssemblyVersion("0.5.0.6")]
// Without this WPF would behave as in .NET 4.0.
[assembly: TargetFramework(".NETFramework,Version=v4.8")]
public partial class Studio:Window {
 enum State{Start,Ready,Analyzing,Tracking,Job,Result}
 State state;
 Video video;
 Track track;
 FrameCache cache;
 Child probe,analysis,export;
 bool constant,warned;
 string previewProblem,videoPath,problem,problemTitle,existing,startWarning,saved,exportError,partial;
 int generation,frame,shown=-2,nulls,sentObjects,step,liveFrame=-1,liveCount;
 bool closing,keyboard,playing;
 double playFrom;
 readonly Stopwatch clock=new Stopwatch();
 readonly DispatcherTimer loading=new DispatcherTimer{Interval=TimeSpan.FromMilliseconds(100)};
 double[] livePoints;
 int liveWidth,liveHeight;

 readonly Grid root=new Grid();
 readonly TextBlock info=Theme.Label(T.NoVideo,13,Theme.Muted),time=Theme.Label(""),following=Theme.Label(T.Following,13,Theme.Muted);
 readonly ScrollViewer start=new ScrollViewer{VerticalScrollBarVisibility=ScrollBarVisibility.Auto,Focusable=false};
 readonly Grid work=new Grid(),pages=new Grid();
 readonly Screen screen=new Screen();
 readonly Timeline timeline=new Timeline();
 readonly StackPanel body=new StackPanel(),footer=new StackPanel{Margin=new Thickness(16)};
 readonly Button previous,play,next,maximize,help;
 readonly CheckBox dots=Theme.Check(T.Points),wireframe=Theme.Check(T.Wireframe);
 ProgressBar bar;
 TextBlock big,of,followNote;

 public Studio(){
  Title=T.App;Width=1280;Height=800;MinWidth=960;MinHeight=640;WindowStartupLocation=WindowStartupLocation.CenterScreen;
  Background=Theme.Back;Foreground=Theme.Text;FontFamily=Theme.Font;FontSize=13;UseLayoutRounding=true;AllowDrop=true;
  TextOptions.SetTextFormattingMode(this,TextFormattingMode.Display);
  Resources.MergedDictionaries.Add(Theme.Resources());
  WindowChrome.SetWindowChrome(this,new WindowChrome{CaptionHeight=48,ResizeBorderThickness=new Thickness(6),GlassFrameThickness=new Thickness(0,0,0,1),CornerRadius=new CornerRadius(0),UseAeroCaptionButtons=false});

  previous=Theme.Button(null,T.Previous,Theme.Previous);play=Theme.Button(null,T.Play,Theme.Play);next=Theme.Button(null,T.Next,Theme.Next);
  maximize=Theme.WindowButton(T.Maximize,Theme.Maximize);help=Theme.Button(null,T.Help,Theme.Question);
  previous.Click+=(s,e)=>Step(-1);next.Click+=(s,e)=>Step(1);play.Click+=(s,e)=>Play(!playing);
  wireframe.IsChecked=Prefs.Wireframe;wireframe.Click+=(s,e)=>{Prefs.Wireframe=wireframe.IsChecked==true;saved=exportError=null;DrawPanel();};
  dots.Click+=(s,e)=>Refresh(true);mesh.Click+=(s,e)=>Refresh(true);skeletons.Click+=(s,e)=>Refresh(true);depthView.Click+=(s,e)=>Refresh(true);
  screen.Overlay=(g,area)=>{DrawPeople(g,area);DrawObjects(g,area);};screen.Click=ScreenClick;
  timeline.Seek=i=>{if(!Working){Play(false);SetFrame(i);}};
  timeline.Stretch=SetRange;
  AutomationProperties.SetName(screen,T.Preview);AutomationProperties.SetName(timeline,T.Timeline);AutomationProperties.SetHelpText(timeline,T.TimelineHelp);

  root.RowDefinitions.Add(new RowDefinition{Height=new GridLength(49)});root.RowDefinitions.Add(new RowDefinition());
  root.Children.Add(Header());
  Place(pages,start,0,0);Place(pages,Work(),0,0);Place(root,pages,1,0);
  Content=root;

  PreviewKeyDown+=Keys;
  PreviewMouseDown+=(s,e)=>keyboard=false;
  PreviewDragOver+=(s,e)=>{e.Effects=!Busy&&e.Data.GetDataPresent(DataFormats.FileDrop)?DragDropEffects.Copy:DragDropEffects.None;e.Handled=true;};
  PreviewDrop+=(s,e)=>{e.Handled=true;var files=e.Data.GetData(DataFormats.FileDrop) as string[];if(!Busy&&files!=null&&files.Length>0)Open(files[0],false);};
  StateChanged+=(s,e)=>Maximized();
  SourceInitialized+=(s,e)=>HwndSource.FromHwnd(new WindowInteropHelper(this).Handle).AddHook(Hook);
  Closing+=OnClosing;
  Closed+=(s,e)=>{loading.Stop();if(probe!=null)probe.Kill();if(detector!=null)detector.Kill();if(export!=null)export.Kill();if(jobStop!=null)jobStop();if(cache!=null)cache.Dispose();};
  loading.Tick+=(s,e)=>{if(cache!=null)Refresh(false);};
  loading.Start();
  FrameCache.Sweep();
  Go(State.Start);
 }
 bool Busy{get{return analysis!=null||tracker!=null||export!=null||jobStop!=null;}}
 bool Working{get{return state==State.Analyzing||state==State.Tracking||state==State.Job;}}
 static void Place(Grid grid,UIElement child,int row,int column){Grid.SetRow(child,row);Grid.SetColumn(child,column);grid.Children.Add(child);}

 UIElement Header(){
  var bar=new DockPanel{Height=48};
  var buttons=new StackPanel{Orientation=Orientation.Horizontal};
  var open=Theme.Button(T.OpenVideo,null,Theme.Folder);
  open.Click+=(s,e)=>Choose();
  help.Click+=(s,e)=>{var menu=Menu();menu.PlacementTarget=help;menu.Placement=PlacementMode.Bottom;menu.IsOpen=true;};
  foreach(var b in new[]{open,help}){b.Margin=new Thickness(0,0,14,0);b.VerticalAlignment=VerticalAlignment.Center;b.Height=36;buttons.Children.Add(b);}
  var minimize=Theme.WindowButton(T.Minimize,Theme.Minimize);var close=Theme.WindowButton(T.Close,Theme.Cross);
  minimize.Click+=(s,e)=>WindowState=WindowState.Minimized;
  maximize.Click+=(s,e)=>ToggleMaximize();
  close.Click+=(s,e)=>Close();
  buttons.Children.Add(minimize);buttons.Children.Add(maximize);buttons.Children.Add(close);
  foreach(UIElement b in buttons.Children)WindowChrome.SetIsHitTestVisibleInChrome((IInputElement)b,true);
  DockPanel.SetDock(buttons,Dock.Right);bar.Children.Add(buttons);
  var brand=new StackPanel{Orientation=Orientation.Horizontal,Margin=new Thickness(16,0,14,0)};
  brand.Children.Add(Theme.Icon(Theme.Logo,20,Theme.Accent));
  var name=Theme.Label(T.App,14,null,true);name.Margin=new Thickness(9,0,0,0);brand.Children.Add(name);
  DockPanel.SetDock(brand,Dock.Left);bar.Children.Add(brand);
  info.TextWrapping=TextWrapping.NoWrap;info.TextTrimming=TextTrimming.CharacterEllipsis;info.Margin=new Thickness(0,0,14,0);
  bar.Children.Add(info);
  return new Border{Background=Theme.Header,BorderBrush=Theme.Line,BorderThickness=new Thickness(0,0,0,1),Child=bar};
 }
 ContextMenu Menu(){
  var menu=new ContextMenu();
  Item(menu,T.HowTo,()=>ShowManual(true));
  menu.Items.Add(new Separator{Background=Theme.Line,Margin=new Thickness(6,4,6,4)});
  menu.Items.Add(new MenuItem{Header=T.Language,IsEnabled=false});
  foreach(var l in new[]{new[]{"pt",T.Portuguese},new[]{"en",T.English}}){
   var to=l[0];bool on=to==(T.En?"en":"pt");
   var item=Item(menu,on?l[1]+"  ✓":l[1],()=>ChangeLanguage(to));item.Padding=new Thickness(24,4,10,4);item.IsEnabled=on||CanRestart;
  }
  menu.Items.Add(new Separator{Background=Theme.Line,Margin=new Thickness(6,4,6,4)});
  menu.Items.Add(new MenuItem{Header=T.Licenses,IsEnabled=false});
  var files=new[]{new[]{T.LicenseApp,"LICENSE"},new[]{T.LicenseFfmpeg,"FFmpeg-LGPL.txt"},new[]{T.LicenseNode,"Node-LICENSE"},new[]{T.LicenseOpenCv,"OpenCV-JS-LICENSE"},new[]{T.LicenseLlvm,"LLVM-MinGW.txt"}};
  foreach(var f in files){var file=f[1];Item(menu,f[0],()=>Notepad(file)).Padding=new Thickness(24,4,10,4);}
  menu.Items.Add(new Separator{Background=Theme.Line,Margin=new Thickness(6,4,6,4)});
  Item(menu,T.Support,()=>Web("https://github.com/davisoare55/mov-to-3d#support"));
  Item(menu,T.Letr,()=>Web("https://apps.apple.com/app/id6771157732"));
  return menu;
 }
 // ---- language ----
 // Not while something is being made: the restart would throw it away.
 bool CanRestart{get{return !Busy&&detector==null;}}
 // The app starts again in the other language, with the present video opened as from the recent list.
 void ChangeLanguage(string to){
  if(to==(T.En?"en":"pt")||!CanRestart)return;
  SaveNames();
  if(Pending&&MessageBox.Show(this,T.RestartAsk,T.App,MessageBoxButton.YesNo,MessageBoxImage.Question,MessageBoxResult.No)!=MessageBoxResult.Yes)return;
  Prefs.Language=to;
  var args=state!=State.Start&&videoPath!=null?Child.Quote(videoPath)+" /recent":"";
  try{Process.Start(new ProcessStartInfo(Assembly.GetExecutingAssembly().Location,args){UseShellExecute=false,WorkingDirectory=Child.Root});}
  catch{MessageBox.Show(this,T.RestartFailed,T.App);return;}
  Close();
 }
 static MenuItem Item(ContextMenu menu,string title,Action act){
  var item=new MenuItem{Header=title};item.Click+=(s,e)=>act();menu.Items.Add(item);return item;
 }
 static void Notepad(string file){try{Process.Start("notepad.exe",Child.Quote(System.IO.Path.Combine(Child.Root,file)));}catch(Exception e){MessageBox.Show(e.Message,T.App);}}
 static void Web(string url){try{Process.Start(new ProcessStartInfo(url){UseShellExecute=true});}catch{MessageBox.Show(T.OpenInBrowser+url,T.App);}}

 UIElement Work(){
  work.ColumnDefinitions.Add(new ColumnDefinition());work.ColumnDefinitions.Add(new ColumnDefinition{Width=new GridLength(320)});
  var left=new Grid();
  left.RowDefinitions.Add(new RowDefinition());left.RowDefinitions.Add(new RowDefinition{Height=GridLength.Auto});left.RowDefinitions.Add(new RowDefinition{Height=GridLength.Auto});left.RowDefinitions.Add(new RowDefinition{Height=GridLength.Auto});
  Place(left,screen,0,0);
  var controls=new DockPanel{Margin=new Thickness(16,8,16,8),MinHeight=36};
  var transport=new StackPanel{Orientation=Orientation.Horizontal,VerticalAlignment=VerticalAlignment.Center};
  foreach(var b in new[]{previous,play,next}){b.Margin=new Thickness(0,0,8,0);transport.Children.Add(b);}
  time.Margin=new Thickness(6,0,0,0);time.TextWrapping=TextWrapping.NoWrap;transport.Children.Add(time);
  DockPanel.SetDock(transport,Dock.Left);controls.Children.Add(transport);
  // Wraps to a second line when the window is narrow.
  var options=new WrapPanel{HorizontalAlignment=HorizontalAlignment.Right};
  following.TextWrapping=TextWrapping.NoWrap;options.Children.Add(following);
  foreach(var c in new[]{dots,mesh,skeletons,depthView}){c.Margin=new Thickness(14,0,0,0);options.Children.Add(c);}
  controls.Children.Add(options);
  Place(left,new Border{Background=Theme.Header,BorderBrush=Theme.Line,BorderThickness=new Thickness(0,1,0,0),Child=controls},1,0);
  // With many parts the timeline scrolls, so the picture keeps its room.
  var lanes=new ScrollViewer{VerticalScrollBarVisibility=ScrollBarVisibility.Auto,Focusable=false,Content=timeline};
  left.SizeChanged+=(s,e)=>lanes.MaxHeight=Math.Max(152,left.ActualHeight*.32);
  Place(left,RangeRow(),2,0);
  Place(left,new Border{BorderBrush=Theme.Line,BorderThickness=new Thickness(0,1,0,0),Background=Theme.Back,Child=lanes},3,0);
  Place(work,left,0,0);
  var side=new DockPanel();
  DockPanel.SetDock(footer,Dock.Bottom);side.Children.Add(footer);
  side.Children.Add(new ScrollViewer{VerticalScrollBarVisibility=ScrollBarVisibility.Auto,Content=body,Focusable=false});
  Place(work,new Border{Background=Theme.Panel,BorderBrush=Theme.Line,BorderThickness=new Thickness(1,0,0,0),Child=side},0,1);
  return work;
 }

 // ---- states ----
 void Go(State to){
  state=to;
  start.Visibility=to==State.Start?Visibility.Visible:Visibility.Collapsed;
  work.Visibility=to==State.Start?Visibility.Collapsed:Visibility.Visible;
  following.Visibility=Working?Visibility.Visible:Visibility.Collapsed;
  following.Text=to==State.Tracking?T.FollowingObjects:to==State.Job?jobFollowing:T.Following;
  if(to==State.Job&&jobFollowing==null)following.Visibility=Visibility.Collapsed;
  dots.Visibility=to==State.Result&&track!=null?Visibility.Visible:Visibility.Collapsed;
  mesh.Visibility=to==State.Result&&items.Any(i=>i.Result!=null)?Visibility.Visible:Visibility.Collapsed;
  skeletons.Visibility=to==State.Result&&people!=null?Visibility.Visible:Visibility.Collapsed;
  depthView.Visibility=(to==State.Result||to==State.Ready)&&depth!=null?Visibility.Visible:Visibility.Collapsed;
  bool ready=video!=null&&!Working;
  previous.IsEnabled=play.IsEnabled=next.IsEnabled=timeline.IsEnabled=ready;
  if(video!=null)ShowRange();else rangeRow.Visibility=Visibility.Collapsed;
  Header(videoPath);
  if(to==State.Start)DrawStart();else DrawPanel();
  Refresh(true);
 }
 void Header(string path){
  if(state==State.Start||path==null){info.Text=T.NoVideo;Title=T.App;return;}
  string name=System.IO.Path.GetFileName(path);
  info.Text=video==null?name:string.Join("  ·  ",name,video.Width+" × "+video.Height,Rate(video.Fps)+" fps",video.Count+" "+T.FrameCount.ToLower());
  info.ToolTip=path;Title=name+" - "+T.App;
 }
 static string Rate(double fps){return fps.ToString("0.###",T.Culture);}
 static string Length(double s){
  return s>=60?string.Format(T.Culture,T.Minutes,(int)s/60,(int)s%60):string.Format(T.Culture,T.Seconds,Math.Round(s,s<10?1:0));
 }

 void DrawStart(){
  var page=new StackPanel{MaxWidth=812,Margin=new Thickness(24,48,24,24)};
  if(startWarning!=null)page.Children.Add(new Border{BorderBrush=Theme.Amber,BorderThickness=new Thickness(1),CornerRadius=new CornerRadius(6),Padding=new Thickness(14,10,14,10),Margin=new Thickness(0,0,0,16),Child=Theme.Label(startWarning,13,Theme.Amber)});
  var drop=new Grid();
  drop.Children.Add(new Rectangle{Stroke=Theme.Dash,StrokeThickness=2,StrokeDashArray=new DoubleCollection{4,3},RadiusX=10,RadiusY=10,Fill=Theme.Panel});
  var inside=new StackPanel{Margin=new Thickness(24,58,24,58)};
  var film=Theme.Icon(Theme.Film,44,Theme.Accent);film.HorizontalAlignment=HorizontalAlignment.Center;inside.Children.Add(film);
  var title=Theme.Label(T.DropTitle,26,null,true);title.TextAlignment=TextAlignment.Center;title.Margin=new Thickness(0,14,0,0);inside.Children.Add(title);
  var hint=Theme.Label(T.DropHint,14,Theme.Muted);hint.TextAlignment=TextAlignment.Center;hint.Margin=new Thickness(0,14,0,14);inside.Children.Add(hint);
  var choose=Theme.Button(T.ChooseVideo,null,null,44,true,false,14);choose.Padding=new Thickness(24,0,24,0);choose.HorizontalAlignment=HorizontalAlignment.Center;choose.Click+=(s,e)=>Choose();
  inside.Children.Add(choose);drop.Children.Add(inside);page.Children.Add(drop);
  var recents=Recents.Load();
  if(recents.Count>0){
   var head=new DockPanel{Margin=new Thickness(0,28,0,0)};
   var clear=Theme.Button(T.ClearRecent,null,null,30,false,false,12);DockPanel.SetDock(clear,Dock.Right);head.Children.Add(clear);
   clear.Click+=(s,e)=>{if(MessageBox.Show(this,T.ClearRecentAsk,T.App,MessageBoxButton.YesNo,MessageBoxImage.Question,MessageBoxResult.No)==MessageBoxResult.Yes){Recents.Clear();startWarning=null;DrawStart();}};
   head.Children.Add(Theme.Label(T.Recent,14,null,true));page.Children.Add(head);
   foreach(var item in recents)page.Children.Add(Row(item));
  }
  var local=Theme.Label(T.Local,13,Theme.Muted);local.TextAlignment=TextAlignment.Center;local.Margin=new Thickness(0,32,0,0);page.Children.Add(local);
  var other=Theme.Button(T.En?T.Portuguese:T.English,null,null,28,false,false,12);other.Background=other.BorderBrush=Brushes.Transparent;other.Foreground=Theme.Muted;
  other.HorizontalAlignment=HorizontalAlignment.Center;other.Margin=new Thickness(0,8,0,0);other.IsEnabled=CanRestart;
  other.Click+=(s,e)=>ChangeLanguage(T.En?"pt":"en");page.Children.Add(other);
  start.Content=page;
 }
 UIElement Row(Recent item){
  bool there=File.Exists(item.path);
  string name=System.IO.Path.GetFileName(item.path),detail=item.width+" × "+item.height+", "+Length(item.duration);
  string status=!there?T.Missing:item.state=="pessoas"?T.PeopleTracked:item.state=="objetos"?T.ObjectsTracked:item.state=="completo"?T.Complete:item.state=="trecho"?T.CompleteRange:item.state=="parte"?T.Partial:T.NotAnalyzed;
  var row=new DockPanel();
  var icon=Theme.Icon(Theme.Film,20,Theme.Muted);icon.Margin=new Thickness(0,0,14,0);DockPanel.SetDock(icon,Dock.Left);row.Children.Add(icon);
  var state=Theme.Label(status,12,!there||item.state=="parte"?Theme.Amber:item.state=="completo"||item.state=="trecho"||item.state=="objetos"||item.state=="pessoas"?Theme.Accent:Theme.Muted);
  state.Margin=new Thickness(14,0,0,0);DockPanel.SetDock(state,Dock.Right);row.Children.Add(state);
  var text=new StackPanel();
  var first=Theme.Label(name,14);first.TextWrapping=TextWrapping.NoWrap;first.TextTrimming=TextTrimming.CharacterEllipsis;
  text.Children.Add(first);text.Children.Add(Theme.Label(detail,12,Theme.Muted));row.Children.Add(text);
  var card=Theme.Card(row,name+", "+detail+", "+status);card.ToolTip=item.path;
  card.Click+=(s,e)=>{
   if(File.Exists(item.path))Open(item.path,true);
   else{startWarning=string.Format(T.MissingWarning,name,System.IO.Path.GetDirectoryName(item.path));DrawStart();}
  };
  var line=new DockPanel{Margin=new Thickness(0,8,0,0)};
  // Only the list forgets the video: the file and its tracks stay where they are.
  var forget=Theme.Button(null,T.Forget+": "+name,Theme.Cross,56);forget.Margin=new Thickness(8,0,0,0);forget.Padding=new Thickness(14,0,14,0);forget.ToolTip=T.ForgetHint;
  forget.Click+=(s,e)=>{Recents.Remove(item.path);startWarning=null;DrawStart();};
  DockPanel.SetDock(forget,Dock.Right);line.Children.Add(forget);
  line.Children.Add(card);return line;
 }

 // ---- right panel ----
 StackPanel Section(string title,Brush color=null,UIElement aside=null){
  var content=new StackPanel();
  if(title!=null){
   var head=new DockPanel();
   if(aside!=null){DockPanel.SetDock(aside,Dock.Right);head.Children.Add(aside);}
   head.Children.Add(Theme.Label(title,13,color,true));content.Children.Add(head);
  }
  body.Children.Add(new Border{BorderBrush=Theme.Line,BorderThickness=new Thickness(0,0,0,1),Padding=new Thickness(16),Child=content});
  return content;
 }
 static T1 Gap<T1>(T1 element,double top) where T1:FrameworkElement{element.Margin=new Thickness(0,top,0,0);return element;}
 static void Line(StackPanel to,string label,string value,Brush color=null){
  var row=new DockPanel{MinHeight=20,Margin=new Thickness(0,10,0,0)};
  var name=Theme.Label(label,13,Theme.Muted);name.VerticalAlignment=VerticalAlignment.Top;name.Margin=new Thickness(0,0,12,0);
  DockPanel.SetDock(name,Dock.Left);row.Children.Add(name);
  var text=Theme.Label(value,13,color);text.TextAlignment=TextAlignment.Right;text.VerticalAlignment=VerticalAlignment.Top;row.Children.Add(text);
  AutomationProperties.SetName(text,label+": "+value);
  to.Children.Add(row);
 }
 void Note(string text,Brush color=null,double top=8,bool center=true){
  var label=Gap(Theme.Label(text,12,color??Theme.Muted),top);if(center)label.TextAlignment=TextAlignment.Center;footer.Children.Add(label);
 }
 void DrawPanel(){
  body.Children.Clear();footer.Children.Clear();bar=null;big=of=followNote=null;
  if(state==State.Analyzing)DrawAnalysis();
  else if(state==State.Tracking)DrawTracking();
  else if(state==State.Job)DrawJob();
  else if(state==State.Result)DrawResult();
  else DrawReady();
 }
 void DrawReady(){
  var section=Section(T.Video);
  if(video!=null){
   Line(section,T.Resolution,video.Width+" × "+video.Height);Line(section,T.Rate,Rate(video.Fps));
   Line(section,T.Duration,Length(video.Length));Line(section,T.FrameCount,video.Count.ToString());
  }else if(problem==null)section.Children.Add(Gap(Theme.Label(T.Reading,13,Theme.Muted),10));
  if(problem!=null)Section(problemTitle,Theme.Amber).Children.Add(Gap(Theme.Label(problem),10));
  if(video==null)return;
  // Each tool works on its own: without a tracked camera, things are measured against the picture.
  if(problem==null)section.Children.Add(Gap(Theme.Label(T.EachAlone,12,Theme.Muted),12));
  DrawObjectSection();DrawPeopleSection();DrawDepthSection();
  var still=items.Count>0?null:ObjectFile.Saved(videoPath).FirstOrDefault(StillFile);
  var alone=items.Count>0?null:PeopleFile.Saved(videoPath).FirstOrDefault(StillPeople);
  if(still!=null||alone!=null){var reopen=Theme.Button(still!=null?T.OpenObjects:T.OpenPeople,null,null,40);reopen.Margin=new Thickness(0,0,0,8);reopen.Click+=(s,e)=>OpenStill();footer.Children.Add(reopen);}
  if(existing!=null){
   var open=Theme.Button(T.OpenExisting,null,null,40);open.Click+=(s,e)=>LoadTrack(existing);footer.Children.Add(open);
   Note(string.Format(T.Existing,System.IO.Path.GetFileName(existing)));
  }
  bool objectsFirst=Pending;
  var go=Theme.Button(T.Track,null,null,objectsFirst?40:48,!objectsFirst,false,objectsFirst?13:15);go.Margin=new Thickness(0,8,0,0);go.Click+=(s,e)=>Analyze();go.IsEnabled=export==null;footer.Children.Add(go);
  if(objectsFirst)footer.Children.Add(Gap(TrackButton(),8));
  if(depth!=null){
   var send=Theme.Button(export!=null?T.Exporting:T.ExportDepth,null,Theme.Arrow,40,false,true);send.IsEnabled=export==null&&detector==null;
   send.Click+=(s,e)=>ChooseScript();footer.Children.Add(Gap(send,8));DrawSaved();
  }
 }
 void DrawCamera(){
  // Counted against the stretch the camera was tracked with, not the one now on screen.
  var covered=Covered(track.Range);int measured=track.Count,total=Length_(track.Range);bool all=measured==total;
  var color=all?Theme.Accent:Theme.Amber;
  var status=new StackPanel{Orientation=Orientation.Horizontal};
  if(all){var check=Theme.Icon(Theme.Mark,16,color);check.Margin=new Thickness(0,0,6,0);status.Children.Add(check);}
  status.Children.Add(Theme.Label(all?(track.Range==null?T.Complete:T.CompleteRange):T.Partial,13,color,true));
  var section=Section(T.Camera,null,status);
  bool brief=items.Count>0||detector!=null||found!=null;
  string error=double.IsNaN(track.Error)?null:string.Format(T.Culture,T.Pixels,(track.Error*video.Width/track.Width).ToString("0.0",T.Culture));
  string lens=string.Format(T.LensValue,(track.F/Math.Max(track.Width,track.Height)*36).ToString("0",T.Culture),track.Measured?T.LensMeasured:T.LensAssumed);
  if(brief){
   var summary=Theme.Label(string.Format(T.CameraBrief,measured,total,error==null?"":" · "+error,lens),12,Theme.Muted);
   section.Children.Add(Gap(summary,6));
  }else{
  Line(section,T.Measured,string.Format(T.MeasuredValue,measured,total));
  if(error!=null)Line(section,T.PointError,error);
  Line(section,T.Lens,lens);
  }
  var gaps=new List<string>();
  for(int i=covered[0];i<=covered[1];i++){
   if(track.Frames[i]!=null)continue;
   int j=i;while(j+1<=covered[1]&&track.Frames[j+1]==null)j++;
   gaps.Add(string.Format(T.GapValue,video.Times[i].ToString("0.0",T.Culture),video.End(j).ToString("0.0",T.Culture)));i=j;
  }
  if(gaps.Count>0)Line(section,gaps.Count>1?T.Gaps:T.Gap,string.Join("\n",gaps.Take(3))+(gaps.Count>3?"\n"+string.Format(T.MoreGaps,gaps.Count-3):""),Theme.Amber);
  if(track.Rotation)Line(section,T.Motion,T.RotationOnly);
  if(track.Crowded)section.Children.Add(Gap(Theme.Label(T.CrowdedWarning,12,Theme.Amber),8));

 }
 void DrawResult(){
  if(track!=null)DrawCamera();else Section(T.Camera,null,Theme.Label(T.CameraUntracked,13,Theme.Muted));
  if(track==null&&problem!=null)Section(problemTitle,Theme.Amber).Children.Add(Gap(Theme.Label(problem),10));
  DrawObjectSection();
  DrawPeopleSection();
  DrawDepthSection();

  var again=Theme.Button(track==null?T.Track:T.TrackAgain,null,null,40);again.Click+=(s,e)=>Analyze();footer.Children.Add(again);
  if(Pending)footer.Children.Add(Gap(TrackButton(),8));
  var send=Theme.Button(export!=null?T.Exporting:T.Export,null,Theme.Arrow,Pending?40:48,!Pending,true,Pending?13:15);send.Margin=new Thickness(0,8,0,0);int count=Followed.Count;
  int parts=ChosenParts.Count;
  again.IsEnabled=export==null&&detector==null;send.IsEnabled=export==null&&(track!=null||count>0||parts>0||depth!=null);
  send.Click+=(s,e)=>ChooseScript();
  if(HasMesh)footer.Children.Add(AlsoExport());
  footer.Children.Add(send);
  footer.Children.Add(Gap(OtherExports(send.IsEnabled&&(track!=null||count>0||parts>0)),6));
  var caption=Caption(saved!=null?sentObjects:count,parts);
  if(parts>0)caption+=T.WithPeople;
  if(depth!=null)caption+=T.WithDepth;
  Note(caption);
  if(items.Any(i=>i.Result==null))Note(T.PendingNotExported,Theme.Amber,4);
  DrawSaved();
 }
 void DrawSaved(){
  if(exportError!=null)Note(exportError,Theme.Amber);
  if(saved!=null){
   var row=new DockPanel{Margin=new Thickness(0,8,0,0)};
   var folder=Theme.Button(T.OpenFolder,null,Theme.Folder,30);var file=saved;
   folder.Click+=(s,e)=>Process.Start("explorer.exe","/select,"+Child.Quote(file));
   DockPanel.SetDock(folder,Dock.Right);row.Children.Add(folder);
   var script=Theme.Label(System.IO.Path.GetFileName(saved),12,Theme.Accent);script.TextWrapping=TextWrapping.NoWrap;script.TextTrimming=TextTrimming.CharacterEllipsis;
   script.ToolTip=saved;script.Margin=new Thickness(0,0,8,0);row.Children.Add(script);footer.Children.Add(row);
   var kind=System.IO.Path.GetExtension(saved).ToLowerInvariant();
   Note(kind==".py"?T.RunInBlender:kind==".setting"?T.RunInFusion:T.RunInAfter,null,6);
  }
 }
 string Caption(int count,int parts){
  var added=count==0?"":string.Format(count==1?T.OneObject:T.ManyObjects,count);
  if(track==null)return count==0&&parts==0?(depth!=null?T.OnlyVideo:T.NothingToExport):T.StillCaption+added;
  if(count==0)return saved!=null?string.Format(T.ExportedCaption,nulls):T.ExportCaption;
  return (saved!=null?string.Format(T.ExportedNulls,nulls):T.ExportNulls)+added;
 }
 void DrawAnalysis(){
  var top=Section(T.Analyzing);
  var numbers=new DockPanel{Margin=new Thickness(0,10,0,10),Height=44};
  of=Theme.Label("",13,Theme.Muted);of.VerticalAlignment=VerticalAlignment.Bottom;of.Margin=new Thickness(0,0,0,6);DockPanel.SetDock(of,Dock.Right);numbers.Children.Add(of);
  big=Theme.Label("",32,null,true);big.VerticalAlignment=VerticalAlignment.Bottom;numbers.Children.Add(big);
  top.Children.Add(numbers);
  bar=Theme.Bar();top.Children.Add(bar);
  DrawSteps();
  var cancel=Theme.Button(T.Cancel,null,null,44,false,false,14);
  cancel.Click+=(s,e)=>{if(analysis!=null){cancel.IsEnabled=false;((TextBlock)((StackPanel)cancel.Content).Children[0]).Text=T.Canceling;analysis.Kill();}};
  footer.Children.Add(cancel);
  ShowProgress();
 }
 StackPanel steps;
 void DrawSteps(){
  if(steps==null||steps.Parent==null||!body.Children.Cast<Border>().Any(b=>b.Child==steps))steps=Section(null);
  steps.Children.Clear();
  string[] names={T.StepRead,T.StepFollow,T.StepLens,T.StepBuild};
  for(int i=0;i<names.Length;i++){
   bool done=i<step,now=i==step;
   var mark=new Border{Width=22,Height=22,CornerRadius=new CornerRadius(11),BorderThickness=new Thickness(2),BorderBrush=done||now?Theme.Accent:Theme.Line,Background=done?Theme.Accent:Brushes.Transparent,VerticalAlignment=VerticalAlignment.Top};
   if(done)mark.Child=Theme.Icon(Theme.Mark,14,Theme.OnAccent);
   else if(now)mark.Child=new Ellipse{Width=8,Height=8,Fill=Theme.Accent};
   var text=new StackPanel{Margin=new Thickness(12,1,0,0)};
   text.Children.Add(Theme.Label(names[i],13,done||now?Theme.Text:Theme.Muted,now));
   if(i==0&&done)text.Children.Add(Theme.Label(T.StepReadDone,12,Theme.Muted));
   if(i==1&&now){followNote=Theme.Label(string.Format(T.StepFollowNow,liveCount),12,Theme.Muted);text.Children.Add(followNote);}
   var row=new DockPanel{Margin=new Thickness(0,i==0?0:14,0,0)};
   DockPanel.SetDock(mark,Dock.Left);row.Children.Add(mark);row.Children.Add(text);
   steps.Children.Add(row);
  }
 }
 // A percentage only where each frame is counted. The other steps have no measure, so none is made up.
 void ShowProgress(){
  if(bar==null||video==null)return;
  bool counted=step==1&&liveFrame>=0;
  bar.IsIndeterminate=!counted;
  if(counted){
   int done=Math.Max(1,liveFrame-rangeA+1),all=rangeB-rangeA+1,percent=Math.Min(100,done*100/all);
   bar.Value=percent;big.FontSize=32;big.Text=percent+"%";of.Text=string.Format(T.FrameOf,Math.Min(done,all),all);
   if(followNote!=null)followNote.Text=string.Format(T.StepFollowNow,liveCount);
  }else{big.FontSize=22;big.Text=string.Format(T.StepOf,step+1,4);of.Text="";}
 }

 // ---- video ----
 void Choose(){
  if(Busy)return;
  var dialog=new OpenFileDialog{Filter=T.VideoFilter};
  if(dialog.ShowDialog(this)==true)Open(dialog.FileName,false);
 }
 public void Open(string path,bool fromRecent){
  if(Busy)return;
  try{path=System.IO.Path.GetFullPath(path);}catch{return;}
  if(!File.Exists(path)){startWarning=string.Format(T.MissingWarning,System.IO.Path.GetFileName(path),System.IO.Path.GetDirectoryName(path));Go(State.Start);return;}
  Unload();
  int ticket=generation;
  videoPath=path;startWarning=null;
  Go(State.Ready);
  Child child;
  try{child=probe=Child.Start("node.exe","probe.cjs "+Child.Quote(path));}
  catch(Exception e){problemTitle=T.ErrorTitle;problem=e.Message;DrawPanel();return;}
  Task.Run(()=>{
   string error="",line;
   var found=new Video{Path=path};
   try{
    child.Process.ErrorDataReceived+=(s,e)=>{if(e.Data!=null&&e.Data.Length>0)error=e.Data;};child.Process.BeginErrorReadLine();
    line=child.Process.StandardOutput.ReadLine();
    var size=(Dictionary<string,object>)Json.Read(line);
    found.Width=(int)Json.Number(size["w"]);found.Height=(int)Json.Number(size["h"]);
    Ui(ticket,()=>{
     // Without a preview the video can still be tracked.
     screen.Format(found.Width,found.Height);
     try{cache=new FrameCache(path,found.Width,found.Height);}
     catch(Exception e){int code=Marshal.GetHRForException(e)&0xFFFF;previewProblem=code==39||code==112?T.DiskFull:T.PreviewFailed;}
     Refresh(true);
    });
    line=child.Process.StandardOutput.ReadLine();
    var times=(Dictionary<string,object>)Json.Read(line);
    found.Fps=Json.Number(times["fps"]);found.Times=Json.Numbers(times["times"]);
    // Tracks already saved next to the video that fit it.
    string fit=null;Track loaded=null;
    foreach(var file in Files.Tracks(path))try{loaded=Track.Load(file,found);fit=file;break;}catch{}
    // A track saved elsewhere, when the folder took no files, is known from the recent list.
    var recent=Recents.Find(path);
    if((fromRecent||fit==null)&&recent!=null&&recent.json!=null&&File.Exists(recent.json))try{loaded=Track.Load(recent.json,found);fit=recent.json;}catch{}
    Ui(ticket,()=>{
     video=found;existing=fit;constant=found.Constant;
     LoadRange();
     LoadDepth();
     if(fromRecent&&recent!=null&&(recent.state=="objetos"&&recent.objects!=null&&StillFile(recent.objects)||recent.state=="pessoas"&&recent.people!=null&&StillPeople(recent.people))){OpenStill();return;}
     Remember(fit==null?"novo":Status(loaded),fit);
     if(fromRecent&&fit!=null&&recent!=null&&recent.state!="novo"&&recent.state!="objetos"&&recent.state!="pessoas"){track=loaded;LoadObjects();LoadPeople();Go(State.Result);}else Go(State.Ready);
    });
   }catch{
    try{child.Process.WaitForExit(3000);}catch{}
    Ui(ticket,()=>{problemTitle=T.ErrorTitle;problem=error.Length>0?error:T.ReadFailed;DrawPanel();Refresh(true);});
   }finally{Ui(ticket,()=>{if(probe==child)probe=null;});child.Dispose();}
  });
 }
 void Unload(){
  ClearObjects();generation++;Play(false);
  if(probe!=null){probe.Kill();probe=null;}
  if(cache!=null){cache.Dispose();cache=null;}
  ShowManual(false);rangeA=rangeB=0;rangeRow.Visibility=Visibility.Collapsed;
  video=null;track=null;depth=null;depthNote=depthWarning=null;depthShown=-1;depthView.IsChecked=false;people=null;peopleNote=peopleWarning=null;existing=problem=previewProblem=saved=exportError=null;warned=false;frame=0;shown=-2;liveFrame=-1;livePoints=null;
  screen.Show(null,null,0,0,null);time.Text="";
 }
 // Runs on the window thread, unless another video was opened meanwhile.
 void Ui(int ticket,Action act){Dispatcher.BeginInvoke(new Action(()=>{if(ticket==generation&&!closing)act();}));}
 void Remember(string status,string json){
  var before=Recents.Find(videoPath);
  Recents.Put(new Recent{path=videoPath,width=video.Width,height=video.Height,duration=video.Length,state=status,json=json,objects=objects!=null?objects.File:before!=null?before.objects:null,
   people=people!=null?people.File:before!=null?before.people:null,depth=depth!=null?depth.Folder:before!=null?before.depth:null});
 }
 bool StillFile(string file){
  try{return ObjectFile.Load(file,video).Still;}catch{return false;}
 }
 bool StillPeople(string file){
  try{return PeopleFile.Load(file,video).Still;}catch{return false;}
 }
 // Objects and people tracked with a camera that stands still: there is no camera file.
 void OpenStill(){
  track=null;saved=exportError=problem=null;items.Clear();removed.Clear();nextId=1;
  LoadObjects();LoadPeople();
  if(objects==null&&people==null){problemTitle=T.ErrorTitle;problem=T.BadObjects;Go(State.Ready);return;}
  Remember(objects==null?"pessoas":"objetos",null);
  Go(State.Result);
 }
 // "completo" and "trecho" mean that everything asked for was measured.
 string Status(Track t){return t.Count<Length_(t.Range)?"parte":t.Range==null?"completo":"trecho";}
 void LoadTrack(string file){
  try{
   track=Track.Load(file,video);existing=file;saved=exportError=problem=null;found=null;objectNote=null;
   LoadObjects();LoadPeople();
   Remember(Status(track),file);
   Go(State.Result);
  }catch(Exception){problemTitle=T.ErrorTitle;problem=T.BadTrack;Go(State.Ready);}
 }

 // ---- analysis ----
 void Analyze(){
  if(Busy||video==null)return;
  Play(false);SaveNames();if(detector!=null){detector.Kill();detector=null;}
  picking=false;screen.Cursor=null;found=null;objectNote=null;
  string target=Files.Free(videoPath+".mov3d.json"),part=target+"."+Guid.NewGuid().ToString("N")+".part";
  if(!Files.Writable(part)){
   MessageBox.Show(this,T.SaveElsewhere,T.App);
   var dialog=new SaveFileDialog{Filter=T.JsonFilter,FileName=System.IO.Path.GetFileName(videoPath)+".mov3d.json",OverwritePrompt=false};
   if(dialog.ShowDialog(this)==true){target=Files.Free(dialog.FileName);part=target+"."+Guid.NewGuid().ToString("N")+".part";}
   if(!Files.Writable(part)){problemTitle=T.FailedTitle;problem=T.SaveCanceled;Go(State.Ready);return;}
  }
  Child child;
  relative=false;
  try{child=Child.Start("node.exe","video.cjs "+Child.Quote(videoPath),new[]{"MOV3D_OUTPUT",part,"MOV3D_PROGRESS","1"}.Concat(RangeEnv()).ToArray());}
  catch(Exception e){problemTitle=T.ErrorTitle;problem=e.Message;Go(State.Ready);return;}
  analysis=child;partial=part;
  int ticket=generation;
  step=0;liveFrame=-1;liveCount=0;livePoints=null;problem=saved=exportError=null;
  Go(State.Analyzing);SetFrame(0);
  Task.Run(()=>{
   int code=-1;
   try{
    string error;
    code=child.Listen(line=>{
     if(!line.StartsWith("PROGRESS "))return;
     var d=(Dictionary<string,object>)Json.Read(line.Substring(9));
     Ui(ticket,()=>{if(analysis==child&&!child.Killed)Progress(d);});
    },out error);
   }catch{}
   Ui(ticket,()=>Finish(child,code,part,target));
  });
 }
 void Progress(Dictionary<string,object> d){
  var stage=(string)d["stage"];
  int to=stage=="follow"?1:stage=="lens"?2:stage=="build"?3:0;
  if(Json.Get(d,"width")!=null){liveWidth=(int)Json.Number(d["width"]);liveHeight=(int)Json.Number(d["height"]);}
  if(to==1){liveFrame=At((int)Json.Number(d["frame"]));liveCount=(int)Json.Number(d["n"]);livePoints=Json.Numbers(d["points"]);}
  if(to!=step){step=to;DrawSteps();}
  ShowProgress();
  if(to==1)SetFrame(Math.Min(liveFrame,video.Count-1));
  else Refresh(true);
 }
 void Finish(Child child,int code,string part,string target){
  bool canceled=child.Killed;
  analysis=null;partial=null;child.Dispose();
  string message=null;
  if(!canceled){
   if(code!=0||!File.Exists(part))message=code==4?T.ExitTexture:code==5?T.ExitStill:code==6?T.ExitLost:code==124?T.ExitTimeout:T.ExitOther;
   else try{
    // Never overwrite: another file may have taken the name meanwhile.
    for(int i=0;;i++){target=Files.Free(target);try{File.Move(part,target);break;}catch(IOException){if(i>5)throw;}}
   }catch(Exception e){message=e.Message;}
  }
  Delete(part);
  SetFrame(rangeA);
  if(canceled||message!=null){
   // Back to ready. An earlier track of this video is still offered there.
   problemTitle=T.FailedTitle;problem=message;
   // What was measured with that camera goes with it; what was measured without one stays.
   if(track!=null){existing=track.File;track=null;foreach(var i in items)i.Forget(0);objects=null;people=null;}
   // A camera that stands still or gets lost gives no depth, but objects can still be followed against the frame.
   if(!canceled&&(code==4||code==5||code==6))problem+=" "+T.ObjectsAnyway;
   Go(Measured?State.Result:State.Ready);
  }else{LoadTrack(target);SetFrame(rangeA);}
 }
 static void Delete(string file){try{if(File.Exists(file))File.Delete(file);}catch{}}

 // ---- export ----
 // The same export for the other programs, set apart from the After button.
 FrameworkElement OtherExports(bool enabled){
  var row=new DockPanel();
  var label=Theme.Label(T.OtherExports,12,Theme.Muted);label.Margin=new Thickness(0,0,10,0);DockPanel.SetDock(label,Dock.Left);row.Children.Add(label);
  var grid=new System.Windows.Controls.Primitives.UniformGrid{Rows=1};
  string[][] to={new[]{T.Blender,T.ExportBlender,".py"},new[]{T.Fusion,T.ExportFusion,".setting"}};
  foreach(var t in to){
   var kind=t[2];var b=Theme.Button(t[0],t[1],null,30,false,false,12);b.IsEnabled=enabled;b.ToolTip=t[1];
   if(grid.Children.Count>0)b.Margin=new Thickness(6,0,0,0);
   b.Click+=(s,e)=>ChooseScript(kind);grid.Children.Add(b);
  }
  row.Children.Add(grid);return row;
 }
 void ChooseScript(string kind=".jsx"){
  if(Busy||(!Measured&&depth==null))return;
  var source=track!=null?track.File:objects!=null?objects.File:people!=null?people.File:videoPath;
  // Next to the video, unless its folder takes no files: then next to the track.
  var folder=System.IO.Path.GetDirectoryName(videoPath);
  if(!Files.Writable(System.IO.Path.Combine(folder,Guid.NewGuid().ToString("N")+".tmp")))folder=System.IO.Path.GetDirectoryName(source);
  var suggested=Files.Free(System.IO.Path.Combine(folder,System.IO.Path.GetFileNameWithoutExtension(source)+kind));
  var dialog=new SaveFileDialog{Filter=kind==".py"?T.BlenderFilter:kind==".setting"?T.FusionFilter:T.ScriptFilter,InitialDirectory=System.IO.Path.GetDirectoryName(suggested),FileName=System.IO.Path.GetFileName(suggested),OverwritePrompt=false,DefaultExt=kind};
  if(dialog.ShowDialog(this)==true)Export(dialog.FileName);
 }
 public void Export(string file){
  var parts=ChosenParts;
  if(Busy||(track==null&&(objects==null||Followed.Count==0)&&parts.Count==0&&depth==null))return;
  SaveNames();if(detector!=null){detector.Kill();detector=null;}
  saved=null;exportError=null;
  if(File.Exists(file)){exportError=T.ScriptExists;DrawPanel();return;}
  Child child;string only=null;
  var sent=Followed;sentObjects=sent.Count;
  try{
   var ext=System.IO.Path.GetExtension(file).ToLowerInvariant();
   var args=(ext==".py"?"blender.cjs ":ext==".setting"?"fusion.cjs ":"after.cjs ")+(track!=null?Child.Quote(track.File):"-")+" "+Child.Quote(videoPath)+" "+Child.Quote(file);
   // The script gets a copy with only the objects still in the list, under their present names,
   // and the points of the switched on parts of people, which the exporters take as more objects.
   var list=sent.Count>0&&objects!=null?objects.Filtered(sent,null):null;
   if(list==null)sentObjects=0;
   if(parts.Count>0){
    var d=list!=null?(Dictionary<string,object>)Json.Read(list):new Dictionary<string,object>{{"version",1},{"width",people.Width},{"height",people.Height},{"f",people.F},{"camera",people.Camera},{"objects",new object[0]}};
    d["objects"]=((object[])d["objects"]).Concat(people.Anchors()).ToArray();
    list=Json.Write(d);
   }
   if(list!=null){
    Directory.CreateDirectory(FrameCache.Folder);
    only=System.IO.Path.Combine(FrameCache.Folder,"objetos-"+Guid.NewGuid().ToString("N")+".json");
    File.WriteAllText(only,list,new System.Text.UTF8Encoding(false));
    args+=" "+Child.Quote(only);
   }
   // Only After takes the depth map.
   if(ext==".jsx"&&depth!=null)args+=(list==null?" -":"")+" "+Child.Quote(depth.Folder);
   child=export=Child.Start("node.exe",args,ext==".jsx"&&HasMesh&&wireframe.IsChecked==true?new[]{"MOV3D_WIREFRAME","1"}:new string[0]);
  }catch(Exception e){if(only!=null)Delete(only);exportError=e.Message;DrawPanel();return;}
  int ticket=generation;
  DrawPanel();
  Task.Run(()=>{
   string output="",error="";int code=-1;
   try{
    var errors=child.Process.StandardError.ReadToEndAsync();
    output=child.Process.StandardOutput.ReadToEnd();error=errors.Result.Trim();child.Process.WaitForExit();code=child.Process.ExitCode;
   }catch{}
   if(only!=null)Delete(only);
   Ui(ticket,()=>{
    export=null;child.Dispose();
    var said=output.Trim().Split(' ');
    if(code==0&&said.Length>=3&&int.TryParse(said[2].Trim(),out nulls)){saved=System.IO.Path.GetFullPath(file);if(error.Length>0)exportError=error;}
    else exportError=error.Length>0?error:T.ExportFailed;
    if(state==State.Result||state==State.Ready)DrawPanel();
   });
  });
 }

 // Something to show and export besides the depth map.
 bool Measured{get{return track!=null||objects!=null||people!=null;}}

 // ---- also export ----
 bool HasMesh{get{return objects!=null&&Followed.Any(i=>i.Result.Shape!="other"&&i.Result.Frames.Any(f=>f!=null&&f.R!=null));}}
 FrameworkElement AlsoExport(){
  var old=wireframe.Parent as Panel;if(old!=null)old.Children.Remove(wireframe);
  var box=new StackPanel{Margin=new Thickness(0,6,0,0)};
  var row=new StackPanel{Orientation=Orientation.Horizontal};
  var label=Theme.Label(T.AlsoExport,12,Theme.Muted);label.Margin=new Thickness(0,0,10,0);row.Children.Add(label);
  wireframe.MinHeight=28;wireframe.ToolTip=T.WireframeHint;wireframe.IsEnabled=export==null;row.Children.Add(wireframe);box.Children.Add(row);
  if(wireframe.IsChecked==true)box.Children.Add(Theme.Label(T.WireframeWhere,11,Theme.Muted));
  return box;
 }

 // ---- preview ----
 void Step(int by){if(video!=null&&!Working){Play(false);SetFrame(frame+by);}}
 void SetFrame(int i){
  frame=video==null?0:Math.Max(0,Math.Min(video.Count-1,i));
  Refresh(true);
 }
 // force: the frame, the points or the state changed. Otherwise only new cached frames matter.
 void Refresh(bool force){
  timeline.Show(video,Filled(),frame,Lanes(),rangeA,rangeB);
  if(video!=null){
   time.Inlines.Clear();
   time.Inlines.Add(new System.Windows.Documents.Run(video.Stamp(frame,constant)));
   time.Inlines.Add(new System.Windows.Documents.Run(" / "+video.Stamp(video.Count,constant)){Foreground=Theme.Muted});
  }
  if(cache==null){screen.Show(null,null,0,0,previewProblem??(videoPath!=null&&problem==null?T.LoadingPreview:null));return;}
  int available=Math.Min(frame,cache.Count-1);
  bool full=cache.Full;
  if(!force&&available==shown&&full==warned&&!(available<0&&cache.Failed))return;
  shown=available;warned=full;
  IList<double> points=null;double w=0,h=0;
  if(state==State.Result&&dots.IsChecked==true&&shown==frame&&track!=null){points=track.Project(frame);w=track.Width;h=track.Height;}
  if(state==State.Analyzing&&shown==liveFrame&&step==1){points=livePoints;w=liveWidth;h=liveHeight;}
  var picture=depthView.IsChecked==true&&depthView.Visibility==Visibility.Visible&&shown==frame?DepthFrame(frame):null;
  screen.Show(picture??cache.Get(shown),points,w,h,full?T.DiskFull:shown<0?(cache.Failed?T.PreviewFailed:T.LoadingPreview):null);
 }
 bool[] Filled(){
  if(video==null)return null;
  // Without a tracked camera its lane stays empty.
  if(state==State.Result||state==State.Tracking||state==State.Job)return track==null?null:Array.ConvertAll(track.Frames,p=>p!=null);
  if(state==State.Analyzing){var r=new bool[video.Count];for(int i=rangeA;i<=rangeB&&i<r.Length;i++)r[i]=step>1||i<=liveFrame;return r;}
  return null;
 }
 void Play(bool on){
  if(on&&(video==null||cache==null||Working))return;
  if(on==playing)return;
  playing=on;
  if(on){
   if(frame>=video.Count-1)SetFrame(0);
   playFrom=video.Times[frame];clock.Restart();CompositionTarget.Rendering+=Tick;
  }else CompositionTarget.Rendering-=Tick;
  play.Content=Theme.Icon(on?Theme.Pause:Theme.Play,18,Theme.Text,!on);
  AutomationProperties.SetName(play,on?T.Pause:T.Play);play.ToolTip=on?T.Pause:T.Play;
 }
 // Follows the real frame times and skips frames when drawing falls behind.
 void Tick(object sender,EventArgs e){
  double t=playFrom+clock.Elapsed.TotalSeconds;
  if(t>=video.Length){SetFrame(video.Count-1);Play(false);return;}
  int i=video.At(t);
  if(i>=cache.Count&&cache.Full){Play(false);SetFrame(cache.Count-1);return;}
  if(i>=cache.Count&&!cache.Done){playFrom=video.Times[frame];clock.Restart();return;}
  if(i!=frame)SetFrame(i);
 }
 void Keys(object sender,KeyEventArgs e){
  if(e.Key==Key.Tab)keyboard=true;
  if(e.Key==Key.F1){if(!e.IsRepeat)ShowManual(!ManualOpen);e.Handled=true;return;}
  // The manual keeps the keys to itself.
  if(ManualOpen){if(e.Key==Key.Escape){ShowManual(false);e.Handled=true;}return;}
  if(e.Key==Key.Escape&&picking){Pick(false);e.Handled=true;return;}
  if(Keyboard.FocusedElement is TextBox)return;
  if(video==null||Working||state==State.Start||(Keyboard.Modifiers&(ModifierKeys.Control|ModifierKeys.Alt))!=0)return;
  int big=(Keyboard.Modifiers&ModifierKeys.Shift)!=0?10:1;
  if(e.Key==Key.Space){
   // A control reached with Tab keeps the space bar.
   if(keyboard&&Keyboard.FocusedElement is ButtonBase)return;
   // A key held down repeats: that would pause and play again.
   if(!e.IsRepeat)Play(!playing);
  }else if(e.Key==Key.I)Mark(true);
  else if(e.Key==Key.O)Mark(false);
  else if(e.Key==Key.Left)Step(-big);
  else if(e.Key==Key.Right)Step(big);
  else if(e.Key==Key.Home)Step(-video.Count);
  else if(e.Key==Key.End)Step(video.Count);
  else return;
  e.Handled=true;
 }

 // ---- window ----
 [DllImport("user32.dll")] static extern int GetSystemMetricsForDpi(int index,uint dpi);
 // Moved to a monitor with another scale.
 protected override void OnDpiChanged(DpiScale before,DpiScale now){
  base.OnDpiChanged(before,now);
  Maximized();timeline.InvalidateVisual();screen.InvalidateVisual();
 }
 void ToggleMaximize(){WindowState=WindowState==WindowState.Maximized?WindowState.Normal:WindowState.Maximized;}
 void Maximized(){
  bool full=WindowState==WindowState.Maximized;
  // A maximized window reaches past the screen by the width of its frame: keep the content inside.
  var scale=VisualTreeHelper.GetDpi(this);
  uint dpi=(uint)Math.Round(scale.PixelsPerInchX);
  double k=scale.DpiScaleX,x=(GetSystemMetricsForDpi(32,dpi)+GetSystemMetricsForDpi(92,dpi))/k,y=(GetSystemMetricsForDpi(33,dpi)+GetSystemMetricsForDpi(92,dpi))/k;
  root.Margin=full?new Thickness(x,y,x,y):new Thickness(0);
  maximize.Content=Theme.Icon(full?Theme.Restore:Theme.Maximize,16,Theme.Muted);
  maximize.ToolTip=full?T.Restore:T.Maximize;AutomationProperties.SetName(maximize,full?T.Restore:T.Maximize);
 }
 // Windows 11 shows its snap layouts over the maximize button only when it is reported as such.
 IntPtr Hook(IntPtr window,int message,IntPtr w,IntPtr l,ref bool handled){
  const int HitTest=0x84,Down=0xA1,Up=0xA2,Leave=0x2A2,MaxButton=9;
  if(message==HitTest&&maximize.IsVisible){
   long v=l.ToInt64();
   var p=maximize.PointFromScreen(new Point((short)v,(short)(v>>16)));
   if(p.X>=0&&p.Y>=0&&p.X<maximize.ActualWidth&&p.Y<maximize.ActualHeight){handled=true;maximize.Background=Theme.Line;return (IntPtr)MaxButton;}
   maximize.Background=Brushes.Transparent;
  }else if(message==Down&&w.ToInt64()==MaxButton)handled=true;
  else if(message==Up&&w.ToInt64()==MaxButton){handled=true;ToggleMaximize();}
  else if(message==Leave)maximize.Background=Brushes.Transparent;
  return IntPtr.Zero;
 }
 void OnClosing(object sender,System.ComponentModel.CancelEventArgs e){
  if(jobStop!=null){
   if(MessageBox.Show(this,jobQuestion,T.App,MessageBoxButton.YesNo,MessageBoxImage.Question)!=MessageBoxResult.Yes){e.Cancel=true;return;}
   // The work may have ended while the question was open.
   if(jobStop!=null){jobStop();jobClean();}
  }
  if(analysis!=null||tracker!=null){
   if(MessageBox.Show(this,analysis!=null?T.ConfirmClose:T.ConfirmCloseObjects,T.App,MessageBoxButton.YesNo,MessageBoxImage.Question)!=MessageBoxResult.Yes){e.Cancel=true;return;}
   // The work may have ended while the question was open.
   var running=analysis??tracker;
   if(running!=null){
    var file=analysis!=null?partial:trackPartial;
    running.Kill();
    try{running.Process.WaitForExit(5000);}catch{}
    Delete(file);
   }
  }
  SaveNames();
  closing=true;
 }

 [STAThread] public static void Main(string[] args){
  // Together with app.manifest: WPF redraws sharp on each monitor. There is no app.config to say so.
  AppContext.SetSwitch("Switch.System.Windows.DoNotScaleForDpiChanges",false);
  var app=new Application();
  app.DispatcherUnhandledException+=(s,e)=>{MessageBox.Show(e.Exception.Message,T.App);e.Handled=true;};
  var window=new Studio();
  if(args.Length>0)window.Loaded+=(s,e)=>window.Open(args[0],args.Length>1&&args[1]=="/recent");
  app.Run(window);
 }
}
