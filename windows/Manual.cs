using System;
using System.Collections.Generic;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Shapes;
// The manual, inside the window: topics on the left, short numbered steps and a small drawing on the right.
// It lies over the work without touching it, so it can be read during an analysis.

class Topic {
 public string Name,Intro;
 public string[] Steps,Notes;
 public Func<UIElement> Figure;
}

static class ManualText {
 public const string Title="Como usar",Back="Voltar ao trabalho",Topics="Tópicos",Figure="Desenho da tela";
 public static readonly Topic[] All={
  new Topic{Name="Começar",Figure=Figures.Start,Intro="O MOV.3D descobre como a câmera se moveu num vídeo e leva isso para o After Effects.",
   Steps=new[]{"Arraste um vídeo para a janela ou clique em Abrir vídeo.","Escolha o que rastrear: câmera, objetos, pessoas ou profundidade. Um não depende do outro.","Confira na prévia.","Clique em Exportar para After."},
   Notes=new[]{"O rastreio é salvo ao lado do vídeo. Nada é sobrescrito.","Nos recentes, o X tira o vídeo da lista. O vídeo e o rastreio não são apagados.","Tudo é feito neste computador. Nenhum vídeo é enviado."}},
  new Topic{Name="Escolher o trecho",Figure=Figures.Stretch,Intro="Quando só uma parte do vídeo interessa, trabalhe só nela. Fica mais rápido.",
   Steps=new[]{"Pare no primeiro quadro que você quer e aperte I.","Pare no último e aperte O.","Ou arraste as duas alças amarelas na linha do tempo.","Para voltar, clique em Vídeo inteiro ou clique duas vezes na régua."},
   Notes=new[]{"O trecho vale para câmera, objetos, pessoas e profundidade.","Ele é lembrado para cada vídeo. Fora dele a linha do tempo fica escura.","Mudar o trecho não muda o que já foi rastreado: rastreie de novo."}},
  new Topic{Name="Rastrear a câmera",Figure=Figures.Camera,Intro="A câmera precisa se mover numa cena parada e com detalhes.",
   Steps=new[]{"Clique em Rastrear câmera.","Espere as etapas terminarem. Cancelar análise não grava nada.","Veja no painel quantos quadros foram medidos.","Reproduza e olhe se as cruzes acompanham o cenário."},
   Notes=new[]{"Quadro sem medida fica sem câmera. O app não inventa a posição.","Câmera no tripé que só gira: o resultado guarda só o giro.","Pessoas são ignoradas. Se ocupam muito a imagem, o app avisa: confira."}},
  new Topic{Name="Objetos",Figure=Figures.Objects,Intro="Latas, garrafas, bolas e caixas podem virar nulos 3D. Não precisa rastrear a câmera antes.",
   Steps=new[]{"Vá a um quadro em que o objeto aparece bem.","Clique em Encontrar objetos, ou em Escolher objeto no vídeo e clique nele.","Confira o nome e o formato de cada um.","Clique em Rastrear objetos.","A caixa Malha desenha o formato por cima, para conferir o encaixe."},
   Notes=new[]{"Nada é seguido sem você escolher.","A distância pode ser medida ou estimada. O cartão do objeto diz qual.","Em garrafas e copos, a inclinação pode errar uns 20 graus. Na bola o giro é aproximado.","Malha apagada e faixa clara na linha do tempo querem dizer posição estimada, não medida.","Sem a câmera rastreada, a câmera fica parada no After e só o objeto se move. Ele acompanha a imagem do mesmo jeito.","Vai usar câmera e objetos juntos? Rastreie a câmera primeiro. Se ela mudar, rastreie os objetos de novo."}},
  new Topic{Name="Pessoas",Figure=Figures.People,Intro="Pontos de rosto, mãos e corpo. Não precisa rastrear a câmera antes.",
   Steps=new[]{"Ligue Rosto, Mãos e Corpo como quiser.","Clique em Rastrear pessoas.","Cada parte encontrada tem uma chave: ligada, ela aparece na prévia e é exportada."},
   Notes=new[]{"A distância de cada ponto é estimada pelo tamanho na imagem.","Quadro em que a parte não foi vista fica vazio.","Pontos de pessoas não têm malha.","Vai usar câmera e pessoas juntas? Rastreie a câmera primeiro."}},
  new Topic{Name="Profundidade",Figure=Figures.Depth,Intro="Uma imagem em cinza por quadro: branco é perto, preto é longe. Não precisa rastrear a câmera antes.",
   Steps=new[]{"Na primeira vez, clique em Baixar a IA de profundidade (117 MB).","Escolha Rápida ou Alta.","Clique em Criar mapa de profundidade.","A pasta é criada ao lado do vídeo."},
   Notes=new[]{"Os valores são relativos. Não são metros.","No After, a camada entra desligada: ligue quando quiser usar.","Se o projeto usa gerenciamento de cor, marque Preservar RGB em Interpretar material, na aba Cor. O script não faz isso sozinho.","A profundidade não vai para o Blender nem para o Fusion."}},
  new Topic{Name="Exportar para o After",Figure=Figures.Export,Intro="O app cria um script que monta a composição no After Effects.",
   Steps=new[]{"Se quiser o arame dos objetos, ligue Wireframe em Exportar também.","Clique em Exportar para After e escolha onde salvar.","No After, abra Arquivo > Scripts > Executar arquivo de script.","Escolha o arquivo .jsx."},
   Notes=new[]{"Vêm o vídeo, a câmera animada e um nulo por ponto, objeto ou parte de pessoa.","Onde faltou medida há um marcador sem medida.","O wireframe são camadas de forma 3D presas ao nulo, bloqueadas e como guia: não saem no render. Mostra também o lado de trás.","O vídeo original precisa continuar no lugar, ou o script pergunta onde está."}},
  new Topic{Name="Blender e Fusion",Figure=Figures.Others,Intro="O mesmo rastreio também vai para o Blender e para o DaVinci Resolve.",
   Steps=new[]{"Clique em Blender ou em Fusion, abaixo de Exportar para After.","Blender 4.2 ou mais novo: aba Scripting, Abrir, Executar.","Fusion: arraste o arquivo .setting para a área de nós."},
   Notes=new[]{"No Blender a malha dos objetos já vai junto, em arame e fora do render.","No Fusion não há malha. Deixe a linha do tempo com o mesmo fps do vídeo."}},
  new Topic{Name="Atalhos",Figure=Figures.Keys,Intro="Com a janela do MOV.3D em uso:",
   Steps=new string[0],
   Notes=new[]{"Espaço: reproduz ou pausa.","Setas: um quadro. Shift com setas: dez quadros.","Home e End: começo e fim do vídeo.","I e O: começo e fim do trecho.","F1: abre e fecha este manual. Esc: fecha."}},
  new Topic{Name="Se algo der errado",Figure=Figures.Trouble,Intro="As causas mais comuns:",
   Steps=new string[0],
   Notes=new[]{"Pouca textura: paredes lisas e céu não dão pontos para seguir.","A câmera quase não se moveu: ainda dá para rastrear objetos com a câmera parada.","A câmera se perdeu: muita coisa em movimento, fumaça, desfoque ou cortes. Escolha um trecho mais curto.","Objeto que não segue: escolha-o num quadro em que aparece inteiro, ou troque o formato.","Disco cheio: libere espaço. A prévia e a profundidade usam disco.","Sem placa de vídeo compatível o app usa o processador, bem mais devagar.","A pasta do vídeo não aceita gravação: o app pede outro lugar."}},
 };
}

// Small drawings made of the controls and lines of the program. No pictures of people or videos.
static class Figures {
 static Border Frame(UIElement content){
  return new Border{Background=Theme.Back,BorderBrush=Theme.Line,BorderThickness=new Thickness(1),CornerRadius=new CornerRadius(8),Padding=new Thickness(16),HorizontalAlignment=HorizontalAlignment.Left,Child=content,IsHitTestVisible=false};
 }
 static StackPanel Row(params UIElement[] items){
  var row=new StackPanel{Orientation=Orientation.Horizontal};
  foreach(FrameworkElement i in items){if(row.Children.Count>0)i.Margin=new Thickness(10,0,0,0);i.VerticalAlignment=VerticalAlignment.Center;row.Children.Add(i);}
  return row;
 }
 static Button Fake(string text,bool primary=false){var b=Theme.Button(text,null,null,32,primary);b.Focusable=false;return b;}
 static CheckBox Box(string text,bool on){var c=Theme.Check(text);c.IsChecked=on;c.MinHeight=24;c.Focusable=false;return c;}
 static Path Draw(string data,Brush color,double width=1.6,Brush fill=null){
  return new Path{Data=Geometry.Parse(data),Stroke=color,StrokeThickness=width,Fill=fill,StrokeStartLineCap=PenLineCap.Round,StrokeEndLineCap=PenLineCap.Round};
 }
 static Canvas Picture(double w,double h,params UIElement[] items){
  var c=new Canvas{Width=w,Height=h};
  foreach(var i in items)c.Children.Add(i);
  return c;
 }
 static T At<T>(T element,double x,double y) where T:UIElement{Canvas.SetLeft(element,x);Canvas.SetTop(element,y);return element;}
 static Rectangle Rect_(double w,double h,Brush fill,double radius=3){return new Rectangle{Width=w,Height=h,Fill=fill,RadiusX=radius,RadiusY=radius};}

 public static UIElement Start(){
  var drop=new Grid{Width=260,Height=92};
  drop.Children.Add(new Rectangle{Stroke=Theme.Dash,StrokeThickness=2,StrokeDashArray=new DoubleCollection{4,3},RadiusX=8,RadiusY=8,Fill=Theme.Panel});
  var inside=new StackPanel{VerticalAlignment=VerticalAlignment.Center};
  var icon=Theme.Icon(Theme.Film,28,Theme.Accent);icon.HorizontalAlignment=HorizontalAlignment.Center;inside.Children.Add(icon);
  var text=Theme.Label(T.DropTitle,13,null,true);text.TextAlignment=TextAlignment.Center;inside.Children.Add(text);drop.Children.Add(inside);
  return Frame(Row(drop,Theme.Icon(Theme.Arrow,22,Theme.Muted),Fake(T.Track,true)));
 }
 public static UIElement Stretch(){
  return Frame(Picture(380,54,
   At(Rect_(380,20,Theme.Fill),0,22),At(Rect_(210,14,Theme.Accent,2),90,25),
   At(Rect_(7,22,Theme.Yellow,2),83,8),At(Rect_(1,38,Theme.Yellow,0),89,8),At(Rect_(7,22,Theme.Yellow,2),300,8),At(Rect_(1,38,Theme.Yellow,0),300,8),
   At(Theme.Label("I",12,Theme.Yellow,true),72,0),At(Theme.Label("O",12,Theme.Yellow,true),312,0)));
 }
 public static UIElement Camera(){
  var crosses=new System.Text.StringBuilder();
  foreach(var p in new[]{"24,22","58,70","96,34","131,88","170,27","205,66","232,40","47,96","150,56","218,98"}){
   var v=p.Split(',');int x=int.Parse(v[0]),y=int.Parse(v[1]);
   crosses.Append("M"+(x-4)+","+y+"h8M"+x+","+(y-4)+"v8");
  }
  return Frame(Picture(256,116,Rect_(256,116,Theme.Panel,4),Draw("M0,86 L256,70 M90,80 L60,116 M180,75 L230,116",Theme.Line),Draw(crosses.ToString(),Theme.Accent,1.3)));
 }
 public static UIElement Objects(){
  // A cylinder in wire and the corners that mark a chosen object.
  return Frame(Row(Picture(120,130,
    Draw("M30,30 a30,10 0 1 0 60,0 a30,10 0 1 0 -60,0 M30,100 a30,10 0 0 0 60,0 M30,65 a30,10 0 0 0 60,0 M30,30 v70 M90,30 v70 M45,39 v70 M60,40 v70 M75,39 v70",Theme.Accent,1.2),
    Draw("M16,26 v-12 h12 M104,26 v-12 h-12 M16,106 v12 h12 M104,106 v12 h-12",Theme.Objects[0])),
   new StackPanel{Children={Fake(T.FindObjects),Gap(Fake(T.PickObject)),Gap(Box(T.Mesh,true))}}));
 }
 static FrameworkElement Gap(FrameworkElement e){e.Margin=new Thickness(0,8,0,0);return e;}
 public static UIElement People(){
  var figure=Picture(90,120,
   Draw("M45,8 a11,11 0 1 0 0.1,0 M45,30 V74 M45,40 L20,52 L10,76 M45,40 L70,52 L80,30 M45,74 L28,112 M45,74 L62,112",Theme.Color("#cfc4ff"),1.6),
   Draw("M20,52h.1M10,76h.1M70,52h.1M80,30h.1M28,112h.1M62,112h.1M45,40h.1M45,74h.1",Theme.Color("#cfc4ff"),6));
  return Frame(Row(figure,new StackPanel{Children={Row(Box(T.Face,true),Box(T.Hands,true),Box(T.Body,false)),Gap(Fake(T.TrackPeople))}}));
 }
 public static UIElement Depth(){
  var floor=Rect_(200,110,new LinearGradientBrush(System.Windows.Media.Color.FromRgb(20,20,20),System.Windows.Media.Color.FromRgb(150,150,150),90),4);
  var near=Rect_(36,70,Theme.Color("#ececec"),8);var far=Rect_(22,40,Theme.Color("#6a6a6a"),6);
  return Frame(Row(Picture(200,110,floor,At(near,40,34),At(far,128,30)),new StackPanel{Children={Row(Fake(T.QualityFast),Fake(T.QualityHigh)),Gap(Fake(T.MakeDepth))}}));
 }
 public static UIElement Export(){
  return Frame(new StackPanel{Width=300,Children={Row(Theme.Label(T.AlsoExport,12,Theme.Muted),Box(T.Wireframe,true)),Gap(Fake(T.Export,true))}});
 }
 public static UIElement Others(){return Frame(Row(Theme.Label(T.OtherExports,12,Theme.Muted),Fake(T.Blender),Fake(T.Fusion)));}
 public static UIElement Keys(){
  var row=new WrapPanel{Width=380};
  foreach(var k in new[]{"Espaço","←","→","Home","End","I","O","F1","Esc"})
   row.Children.Add(new Border{Background=Theme.Fill,BorderBrush=Theme.Dash,BorderThickness=new Thickness(1,1,1,3),CornerRadius=new CornerRadius(5),MinWidth=34,Padding=new Thickness(9,6,9,6),Margin=new Thickness(0,0,8,8),
    Child=new TextBlock{Text=k,Foreground=Theme.Text,HorizontalAlignment=HorizontalAlignment.Center}});
  return Frame(row);
 }
 public static UIElement Trouble(){
  var warning=Theme.Label(T.FailedTitle,13,Theme.Amber,true);
  var text=Theme.Label(T.ExitTexture,13);text.Margin=new Thickness(0,6,0,0);
  return Frame(new StackPanel{Width=300,Children={warning,text}});
 }
}

class Manual:Grid {
 readonly StackPanel list=new StackPanel{Margin=new Thickness(12)},page=new StackPanel{Margin=new Thickness(32,24,32,32),MaxWidth=640,HorizontalAlignment=HorizontalAlignment.Left};
 readonly ScrollViewer scroll=new ScrollViewer{VerticalScrollBarVisibility=ScrollBarVisibility.Auto,Focusable=true};
 public int Current;
 public Manual(Action close){
  Background=Theme.Back;
  ColumnDefinitions.Add(new ColumnDefinition{Width=new GridLength(230)});ColumnDefinitions.Add(new ColumnDefinition());
  var back=Theme.Button(ManualText.Back,null,Theme.Previous,36);back.Margin=new Thickness(12);back.Click+=(s,e)=>close();
  var side=new DockPanel();
  DockPanel.SetDock(back,Dock.Bottom);side.Children.Add(back);
  side.Children.Add(new ScrollViewer{VerticalScrollBarVisibility=ScrollBarVisibility.Auto,Focusable=false,Content=list});
  Children.Add(new Border{Background=Theme.Panel,BorderBrush=Theme.Line,BorderThickness=new Thickness(0,0,1,0),Child=side});
  scroll.Content=page;SetColumn(scroll,1);Children.Add(scroll);
  Show(0);
 }
 public void Focus_(){scroll.Focus();}
 public void Show(int index){
  Current=index;
  list.Children.Clear();
  var head=Theme.Label(ManualText.Title,15,null,true);head.Margin=new Thickness(4,4,0,12);list.Children.Add(head);
  for(int i=0;i<ManualText.All.Length;i++){
   int k=i;var b=Theme.Button(ManualText.All[i].Name,null,null,34,i==index);
   b.HorizontalContentAlignment=HorizontalAlignment.Left;((StackPanel)b.Content).HorizontalAlignment=HorizontalAlignment.Left;
   if(i!=index){b.Background=Brushes.Transparent;b.BorderBrush=Brushes.Transparent;}
   b.Margin=new Thickness(0,0,0,2);b.Click+=(s,e)=>{Show(k);Focus_();};list.Children.Add(b);
  }
  var topic=ManualText.All[index];
  page.Children.Clear();
  page.Children.Add(Theme.Label(topic.Name,22,null,true));
  var intro=Theme.Label(topic.Intro,14,Theme.Muted);intro.Margin=new Thickness(0,8,0,0);page.Children.Add(intro);
  for(int i=0;i<topic.Steps.Length;i++){
   var row=new DockPanel{Margin=new Thickness(0,i==0?16:10,0,0)};
   var number=new Border{Width=22,Height=22,CornerRadius=new CornerRadius(11),Background=Theme.Accent,VerticalAlignment=VerticalAlignment.Top,
    Child=new TextBlock{Text=(i+1).ToString(),Foreground=Theme.OnAccent,FontWeight=FontWeights.Bold,FontSize=12,HorizontalAlignment=HorizontalAlignment.Center,VerticalAlignment=VerticalAlignment.Center}};
   DockPanel.SetDock(number,Dock.Left);row.Children.Add(number);
   var text=Theme.Label(topic.Steps[i],14);text.Margin=new Thickness(12,1,0,0);text.VerticalAlignment=VerticalAlignment.Top;row.Children.Add(text);
   page.Children.Add(row);
  }
  var figure=(FrameworkElement)topic.Figure();figure.Margin=new Thickness(0,20,0,4);AutomationProperties.SetName(figure,ManualText.Figure);page.Children.Add(figure);
  foreach(var n in topic.Notes){
   var row=new DockPanel{Margin=new Thickness(0,10,0,0)};
   var dot=new Ellipse{Width=5,Height=5,Fill=Theme.Muted,Margin=new Thickness(8,8,0,0),VerticalAlignment=VerticalAlignment.Top};
   DockPanel.SetDock(dot,Dock.Left);row.Children.Add(dot);
   var text=Theme.Label(n,13);text.Margin=new Thickness(12,0,0,0);row.Children.Add(text);
   page.Children.Add(row);
  }
  scroll.ScrollToTop();
 }
}

public partial class Studio {
 Manual manual;
 bool ManualOpen{get{return manual!=null&&manual.Visibility==Visibility.Visible;}}
 // The work is only hidden: nothing in it changes, and what is running goes on.
 void ShowManual(bool on){
  if(on==ManualOpen)return;
  if(on){
   Play(false);
   if(manual==null){manual=new Manual(()=>ShowManual(false)){Visibility=Visibility.Collapsed};Place(root,manual,1,0);}
  }
  manual.Visibility=on?Visibility.Visible:Visibility.Collapsed;
  pages.Visibility=on?Visibility.Hidden:Visibility.Visible;
  if(on)manual.Focus_();
 }
}
