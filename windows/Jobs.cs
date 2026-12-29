using System;
using System.Windows;
using System.Windows.Controls;
// A long job other than the camera and the objects (people, depth map, download): one screen with progress and cancel.
public partial class Studio {
 // jobStop ends the work, jobClean waits for it and removes what it left behind. Null while nothing runs.
 Action jobStop,jobClean;
 State jobFrom;
 string jobTitle,jobNote,jobWarning,jobOf,jobFollowing,jobCancel,jobQuestion;
 // Share of the current step, or negative where nothing is counted.
 double jobPercent;
 void StartJob(string title,string note,string following_,string cancel,string question,Action stop,Action clean){
  jobFrom=state;jobTitle=title;jobNote=note;jobFollowing=following_;jobCancel=cancel;jobQuestion=question;jobStop=stop;jobClean=clean;
  jobWarning=jobOf=null;jobPercent=-1;
  Go(State.Job);
 }
 // The panel goes back to where it was; the caller may then go elsewhere.
 void EndJob(){jobStop=jobClean=null;}
 void DrawJob(){
  var top=Section(jobTitle);
  var numbers=new DockPanel{Margin=new Thickness(0,10,0,10),Height=44};
  of=Theme.Label("",13,Theme.Muted);of.VerticalAlignment=VerticalAlignment.Bottom;of.Margin=new Thickness(0,0,0,6);DockPanel.SetDock(of,Dock.Right);numbers.Children.Add(of);
  big=Theme.Label("",32,null,true);big.VerticalAlignment=VerticalAlignment.Bottom;numbers.Children.Add(big);
  top.Children.Add(numbers);
  bar=Theme.Bar();top.Children.Add(bar);
  followNote=Theme.Label("",13,Theme.Muted);top.Children.Add(Gap(followNote,10));
  var cancel=Theme.Button(jobCancel,null,null,44,false,false,14);
  cancel.Click+=(s,e)=>{if(jobStop!=null){cancel.IsEnabled=false;((TextBlock)((StackPanel)cancel.Content).Children[0]).Text=T.Canceling;jobStop();}};
  footer.Children.Add(cancel);
  ShowJob();
 }
 void ShowJob(){
  if(bar==null||state!=State.Job)return;
  bool counted=jobPercent>=0;
  bar.IsIndeterminate=!counted;
  if(counted){bar.Value=Math.Min(100,jobPercent);big.FontSize=32;big.Text=(int)bar.Value+"%";}
  else{big.FontSize=22;big.Text=T.Preparing;}
  of.Text=counted?jobOf??"":"";
  followNote.Text=jobNote+(jobWarning==null?"":"\n\n"+jobWarning);
  followNote.Foreground=jobWarning==null?Theme.Muted:Theme.Amber;
 }
}
