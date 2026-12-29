using System;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Automation.Peers;
using System.Windows.Controls;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Shapes;
// Colors, icons and the few restyled controls.
static class Theme {
 public static readonly FontFamily Font=new FontFamily("Segoe UI Variable Text, Segoe UI");
 public static readonly Brush Back=Color("#111416"),Header=Color("#181c1f"),Panel=Color("#1b2023"),Line=Color("#30383d"),Fill=Color("#242a2e"),
  Text=Color("#eaeff1"),Muted=Color("#a7b3b9"),Accent=Color("#4ae8c9"),OnAccent=Color("#06231d"),Amber=Color("#f2b24c"),Dash=Color("#56636a"),Yellow=Color("#ffe14a");
 public static readonly Brush[] Objects={Color("#f2b24c"),Color("#80b0ff"),Color("#f08ac0"),Color("#a6e06a"),Color("#c79bff"),Color("#ff8f70")};
 public static Brush Color(string hex){var b=new SolidColorBrush((System.Windows.Media.Color)ColorConverter.ConvertFromString(hex));b.Freeze();return b;}

 // Line icons on a 24 x 24 grid.
 public const string Logo="M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4M9 12a3 3 0 1 0 6 0a3 3 0 1 0 -6 0",Folder="M3 7h6l2 2h10v10H3z",
  Question="M3 12a9 9 0 1 0 18 0a9 9 0 1 0 -18 0M9.5 9.5a2.5 2.5 0 1 1 3.4 2.3c-.6.3-.9.8-.9 1.7M12 17h.01",
  Minimize="M7 12h10",Maximize="M7 7h10v10H7z",Restore="M7 9h8v8H7zM9 9V7h8v8h-2",Cross="M7 7l10 10M17 7L7 17",Film="M4 5h16v14H4zM8 5v14M16 5v14M4 12h4M16 12h4",
  Previous="M15 6l-6 6 6 6",Next="M9 6l6 6-6 6",Play="M8 5l11 7-11 7z",Pause="M9 6v12M15 6v12",CameraIcon="M3 7h12v10H3zM15 11l6-3v8l-6-3",Mark="M5 12.5l4.5 4.5L19 7.5",Arrow="M5 12h14M13 6l6 6-6 6",Cube="M12 3l8 4.5v9L12 21l-8-4.5v-9zM4 7.5l8 4.5 8-4.5M12 12v9",
  Person="M9 6a3 3 0 1 0 6 0a3 3 0 1 0 -6 0M5 21v-3a7 6 0 0 1 14 0v3";

 public static FrameworkElement Icon(string data,double size,Brush color,bool filled=false){
  var path=new Path{Data=Geometry.Parse(data),Stroke=color,StrokeThickness=1.8,StrokeStartLineCap=PenLineCap.Round,StrokeEndLineCap=PenLineCap.Round,StrokeLineJoin=PenLineJoin.Round};
  if(filled)path.Fill=color;
  var canvas=new Canvas{Width=24,Height=24};canvas.Children.Add(path);
  return new Viewbox{Width=size,Height=size,Child=canvas,VerticalAlignment=VerticalAlignment.Center};
 }

 const string Ns="xmlns='http://schemas.microsoft.com/winfx/2006/xaml/presentation' xmlns:x='http://schemas.microsoft.com/winfx/2006/xaml'";
 static object Xaml(string s){return XamlReader.Parse(s);}
 static string Focus(int radius){return "<Setter Property='FocusVisualStyle'><Setter.Value><Style><Setter Property='Control.Template'><Setter.Value><ControlTemplate><Rectangle Margin='-3' Stroke='#eaeff1' StrokeThickness='2' RadiusX='"+radius+"' RadiusY='"+radius+"' SnapsToDevicePixels='True'/></ControlTemplate></Setter.Value></Setter></Style></Setter.Value></Setter>";}
 static Style ButtonStyle(int radius,string focusMargin){
  return (Style)Xaml("<Style "+Ns+" TargetType='Button'>"+Focus(radius+2).Replace("Margin='-3'","Margin='"+focusMargin+"'")+"<Setter Property='Template'><Setter.Value><ControlTemplate TargetType='Button'><Grid>"
   +"<Border Background='{TemplateBinding Background}' BorderBrush='{TemplateBinding BorderBrush}' BorderThickness='{TemplateBinding BorderThickness}' CornerRadius='"+radius+"' Padding='{TemplateBinding Padding}'><ContentPresenter HorizontalAlignment='{TemplateBinding HorizontalContentAlignment}' VerticalAlignment='Center'/></Border>"
   +"<Border x:Name='o' Background='White' CornerRadius='"+radius+"' Opacity='0' IsHitTestVisible='False'/></Grid><ControlTemplate.Triggers>"
   +"<Trigger Property='IsMouseOver' Value='True'><Setter TargetName='o' Property='Opacity' Value='0.07'/></Trigger><Trigger Property='IsPressed' Value='True'><Setter TargetName='o' Property='Opacity' Value='0.14'/></Trigger>"
   +"<Trigger Property='IsEnabled' Value='False'><Setter Property='Opacity' Value='0.55'/></Trigger></ControlTemplate.Triggers></ControlTemplate></Setter.Value></Setter></Style>");
 }
 static readonly Style Rounded=ButtonStyle(6,"-3"),Square=ButtonStyle(0,"2");

 public static TextBlock Label(string text,double size=13,Brush color=null,bool bold=false){
  return new TextBlock{Text=text,FontSize=size,Foreground=color??Text,FontWeight=bold?FontWeights.Bold:FontWeights.Normal,TextWrapping=TextWrapping.Wrap,VerticalAlignment=VerticalAlignment.Center};
 }
 // A button with an optional icon before or after its text. Buttons with only an icon get a spoken name.
 public static Button Button(string text,string name=null,string icon=null,double height=36,bool primary=false,bool after=false,double size=13){
  var color=primary?OnAccent:Text;
  var row=new StackPanel{Orientation=Orientation.Horizontal,HorizontalAlignment=HorizontalAlignment.Center};
  var label=text==null?null:new TextBlock{Text=text,VerticalAlignment=VerticalAlignment.Center,TextTrimming=TextTrimming.CharacterEllipsis};
  if(icon!=null&&!after)row.Children.Add(Icon(icon,text==null?18:16,color,icon==Play));
  if(label!=null)row.Children.Add(label);
  if(icon!=null&&after)row.Children.Add(Icon(icon,18,color));
  if(icon!=null&&text!=null)((FrameworkElement)row.Children[1]).Margin=new Thickness(8,0,0,0);
  var b=new Button{Style=Rounded,Content=row,MinHeight=height,Padding=new Thickness(text==null?9:14,0,text==null?9:14,0),Background=primary?Accent:Fill,BorderBrush=primary?Accent:Line,BorderThickness=new Thickness(1),
   Foreground=color,FontSize=size,FontWeight=primary?FontWeights.Bold:FontWeights.Medium,HorizontalContentAlignment=HorizontalAlignment.Center,Cursor=System.Windows.Input.Cursors.Hand};
  AutomationProperties.SetName(b,name??text);
  if(text==null)b.ToolTip=name;
  return b;
 }
 public static Button WindowButton(string name,string icon){
  var b=new Button{Style=Square,Content=Icon(icon,16,Muted),Width=44,Background=Brushes.Transparent,BorderThickness=new Thickness(0),HorizontalContentAlignment=HorizontalAlignment.Center,ToolTip=name};
  AutomationProperties.SetName(b,name);return b;
 }
 public static Button Card(UIElement content,string name){
  var b=new Button{Style=Rounded,Content=content,MinHeight=56,Padding=new Thickness(14,8,14,8),Background=Panel,BorderBrush=Line,BorderThickness=new Thickness(1),Foreground=Text,HorizontalContentAlignment=HorizontalAlignment.Stretch,Cursor=System.Windows.Input.Cursors.Hand};
  AutomationProperties.SetName(b,name);return b;
 }
 public static CheckBox Check(string text){
  return (CheckBox)Xaml("<CheckBox "+Ns+" IsChecked='True' Foreground='#eaeff1' FontSize='13' MinHeight='36' Cursor='Hand' VerticalAlignment='Center' Content='"+System.Security.SecurityElement.Escape(text)+"'><CheckBox.Style><Style TargetType='CheckBox'>"+Focus(4)+"<Setter Property='Template'><Setter.Value><ControlTemplate TargetType='CheckBox'>"
   +"<StackPanel Orientation='Horizontal' Background='Transparent' VerticalAlignment='Center'><Border x:Name='box' Width='16' Height='16' CornerRadius='3' BorderThickness='1' BorderBrush='#a7b3b9' Background='Transparent'><Path x:Name='tick' Data='M3,7.5 L6,10.5 L11.5,4' Stroke='#06231d' StrokeThickness='2' Visibility='Collapsed'/></Border><ContentPresenter Margin='7,0,0,0' VerticalAlignment='Center'/></StackPanel>"
   +"<ControlTemplate.Triggers><Trigger Property='IsChecked' Value='True'><Setter TargetName='box' Property='Background' Value='#4ae8c9'/><Setter TargetName='box' Property='BorderBrush' Value='#4ae8c9'/><Setter TargetName='tick' Property='Visibility' Value='Visible'/></Trigger><Trigger Property='IsEnabled' Value='False'><Setter Property='Opacity' Value='0.55'/></Trigger></ControlTemplate.Triggers></ControlTemplate></Setter.Value></Setter></Style></CheckBox.Style></CheckBox>");
 }
 public static ProgressBar Bar(){
  var bar=(ProgressBar)Xaml("<ProgressBar "+Ns+" Height='8' Maximum='100'><ProgressBar.Template><ControlTemplate TargetType='ProgressBar'><Border CornerRadius='4' Background='#242a2e' BorderBrush='#56636a' BorderThickness='1' ClipToBounds='True'><Grid x:Name='PART_Track'>"
   +"<Border x:Name='PART_Indicator' HorizontalAlignment='Left' Background='#4ae8c9' CornerRadius='3'/><Border x:Name='run' Width='70' HorizontalAlignment='Left' Background='#4ae8c9' CornerRadius='3' Visibility='Collapsed'><Border.RenderTransform><TranslateTransform x:Name='move' X='-70'/></Border.RenderTransform></Border></Grid></Border>"
   +"<ControlTemplate.Triggers><Trigger Property='IsIndeterminate' Value='True'><Setter TargetName='PART_Indicator' Property='Visibility' Value='Hidden'/><Setter TargetName='run' Property='Visibility' Value='Visible'/>"
   +"<Trigger.EnterActions><BeginStoryboard x:Name='go'><Storyboard><DoubleAnimation Storyboard.TargetName='move' Storyboard.TargetProperty='X' From='-70' To='290' Duration='0:0:1.4' RepeatBehavior='Forever'/></Storyboard></BeginStoryboard></Trigger.EnterActions><Trigger.ExitActions><StopStoryboard BeginStoryboardName='go'/></Trigger.ExitActions></Trigger></ControlTemplate.Triggers></ControlTemplate></ProgressBar.Template></ProgressBar>");
  AutomationProperties.SetName(bar,T.Progress);return bar;
 }
 // Dark menu and a thin dark scroll bar.
 public static ResourceDictionary Resources(){
  return (ResourceDictionary)Xaml("<ResourceDictionary "+Ns+">"
   +"<Style x:Key='{x:Type ContextMenu}' TargetType='ContextMenu'><Setter Property='Template'><Setter.Value><ControlTemplate TargetType='ContextMenu'><Border Background='#242a2e' BorderBrush='#30383d' BorderThickness='1' CornerRadius='6' Padding='4' MinWidth='200'><StackPanel IsItemsHost='True' KeyboardNavigation.DirectionalNavigation='Cycle'/></Border></ControlTemplate></Setter.Value></Setter></Style>"
   +"<Style x:Key='{x:Type MenuItem}' TargetType='MenuItem'><Setter Property='Foreground' Value='#eaeff1'/><Setter Property='FontSize' Value='13'/><Setter Property='Template'><Setter.Value><ControlTemplate TargetType='MenuItem'><Border x:Name='b' Background='Transparent' CornerRadius='4' Padding='{TemplateBinding Padding}' MinHeight='32'><ContentPresenter ContentSource='Header' VerticalAlignment='Center'/></Border>"
   +"<ControlTemplate.Triggers><Trigger Property='IsHighlighted' Value='True'><Setter TargetName='b' Property='Background' Value='#30383d'/></Trigger><Trigger Property='IsEnabled' Value='False'><Setter Property='Foreground' Value='#a7b3b9'/></Trigger></ControlTemplate.Triggers></ControlTemplate></Setter.Value></Setter><Setter Property='Padding' Value='10,4,10,4'/></Style>"
   +"<Style TargetType='ScrollBar'><Setter Property='Width' Value='8'/><Setter Property='MinWidth' Value='8'/><Setter Property='Template'><Setter.Value><ControlTemplate TargetType='ScrollBar'><Track x:Name='PART_Track' IsDirectionReversed='True'><Track.Thumb><Thumb><Thumb.Template><ControlTemplate TargetType='Thumb'><Border Background='#56636a' CornerRadius='4'/></ControlTemplate></Thumb.Template></Thumb></Track.Thumb></Track></ControlTemplate></Setter.Value></Setter></Style>"
   +"</ResourceDictionary>");
 }
}
// A drawn element that screen readers can find by name.
class Drawn:FrameworkElement {
 protected override AutomationPeer OnCreateAutomationPeer(){return new FrameworkElementAutomationPeer(this);}
}
