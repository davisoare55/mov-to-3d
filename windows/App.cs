using System.Reflection;
using System;
using System.IO;
using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.Collections.Generic;
using System.Threading.Tasks;
using System.Windows.Forms;
[assembly: AssemblyVersion("0.5.0.6")]
public class Studio:Form {
 public TextBox input=new TextBox(),output=new TextBox(),roi=new TextBox();
 public TextBox focal=new TextBox(),radial=new TextBox(),dimensions=new TextBox();
 public ComboBox mode=new ComboBox();
 public Button go=new Button(),pick=new Button(),save=new Button(),show=new Button(),after=new Button();
 public Button selectTarget=new Button();
 public CheckBox recover=new CheckBox{Checked=true};
 public Label status=new Label();
 string root=AppDomain.CurrentDomain.BaseDirectory;
 string state=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"MOV3D","pending6-qa.txt");
 string last="";int shift=0;
 public int timeout=-1;
 public bool busy;
 static readonly string[] Modes={"auto","plate","planar","camera","red"};
 static bool LocalDrive(string name){return name.Length>=3&&Char.IsLetter(name[0])&&name[1]==':'&&name[2]=='\\';}
 static string Numeric(string text,int count,string field){
 if(string.IsNullOrWhiteSpace(text))return "";
 var values=text.Split((char[])null,StringSplitOptions.RemoveEmptyEntries);
 if(values.Length!=count)throw new Exception(field);
 for(int i=0;i<values.Length;i++){
 double number;
 if(!double.TryParse(values[i].Replace(',','.'),NumberStyles.AllowLeadingSign|NumberStyles.AllowDecimalPoint,CultureInfo.InvariantCulture,out number)||double.IsInfinity(number)||double.IsNaN(number))throw new Exception(field);
 values[i]=number.ToString("0.################",CultureInfo.InvariantCulture);
 }
 return string.Join(" ",values);
 }
 static string ReadFocal(string text){
 const string message="Digite uma focal equivalente de 4 a 1200 mm.";
 string mm=Numeric(text,1,message);
 if(mm!=""){
 double number=double.Parse(mm,CultureInfo.InvariantCulture);
 if(number<4||number>1200)throw new Exception(message);
 }
 return mm;
 }
 static string ReadRadial(string text,string mm){
 string coeff=Numeric(text,2,"Digite dois coeficientes calibrados, k1 e k2.");
 if(coeff=="")return coeff;
 var values=Array.ConvertAll(coeff.Split(' '),v=>double.Parse(v,CultureInfo.InvariantCulture));
 if(Array.Exists(values,v=>Math.Abs(v)>1))throw new Exception("Os coeficientes k1 e k2 devem ficar entre -1 e 1.");
 if(Array.Exists(values,v=>v!=0)&&mm=="")throw new Exception("Preencha a focal calibrada para usar distorção.");
 return coeff;
 }
 void put(Control c,string text,int x,int y,int w,int h){
 c.Text=text;c.SetBounds(x,y+shift,w,h);Controls.Add(c);
 if(c is Button){c.BackColor=Color.FromArgb(47,62,82);((Button)c).FlatStyle=FlatStyle.Flat;((Button)c).FlatAppearance.BorderSize=0;}
 }
 public Action<string> OpenSupport=url=>Process.Start(new ProcessStartInfo(url){UseShellExecute=true});
 public ContextMenuStrip support=new ContextMenuStrip();
 void AddSupport(string title,string url){
 support.Items.Add(title,null,(s,e)=>{try{OpenSupport(url);}catch{status.Text="Abra no navegador: "+url;}});
 }
 public Studio(){
 Text="MOV.3D   |   Modo leve";Font=new Font("Segoe UI",10);BackColor=Color.FromArgb(17,23,34);ForeColor=Color.White;
 AutoScaleMode=AutoScaleMode.Dpi;ClientSize=new Size(660,594);StartPosition=FormStartPosition.CenterScreen;FormBorderStyle=FormBorderStyle.FixedSingle;MaximizeBox=false;
 var title=new Label{Font=new Font("Segoe UI",19,FontStyle.Bold)};
 put(title,"MOV.3D   /   Rastreamento",24,17,610,44);
 var help=new Button();put(help,"Apoiar ▾",510,16,122,38);
 help.BringToFront();help.AccessibleName="Apoio opcional";
 AddSupport("Apoiar MOV.3D","https://github.com/davisoare55/mov-to-3d#support");
 AddSupport("LETR Pro","https://apps.apple.com/app/id6771157732");
 help.Click+=(s,e)=>support.Show(help,new Point(0,help.Height));
 put(new Label(),"Modo leve  ·  qualquer formato de vídeo  ·  funciona sem baixar nada",26,66,620,25);
 put(input,"",28,97,442,30);put(pick,"Escolher vídeo",483,94,150,34);
 put(output,"",28,135,442,30);put(save,"Salvar como…",483,132,150,34);
 put(mode,"",28,173,605,32);mode.DropDownStyle=ComboBoxStyle.DropDownList;
 mode.Items.AddRange(new object[]{"Automático · câmera 3D e alvo opcional","Placa 3D com quatro marcadores coloridos","Alvo plano · retângulo ou 4 cantos","Câmera 3D e nuvem de pontos","Cilindro vermelho e câmera 3D"});
 var hint=new Label();put(hint,"",28,208,607,38);
 var targetLabel=new Label();put(targetLabel,"Alvo inicial (caixa ou cantos)",28,250,247,26);
 put(roi,"",300,248,153,28);roi.AccessibleName="Alvo inicial: X Y largura altura ou quatro pares X Y";
 put(selectTarget,"Selecionar na imagem…",461,245,173,32);
 var dimensionLabel=new Label();put(dimensionLabel,"Alvo plano (largura altura em mm)",28,286,270,26);
 put(dimensions,"",300,284,334,28);dimensions.AccessibleName="Largura e altura reais do alvo em milímetros";
 put(new Label(),"Focal equivalente a 35 mm",28,322,260,26);
 put(focal,"",300,320,128,28);focal.AccessibleName="Focal 35 mm equivalente no lado maior";
 put(new Label(),"Vazio = estimativa",439,322,194,26);
 put(new Label(),"Distorção radial da lente (k1 k2)",28,358,270,26);
 put(radial,"",300,356,334,28);radial.AccessibleName="Coeficientes radiais k1 e k2 calibrados";
 put(recover,"Estimar lacunas curtas após confirmar o retorno do alvo",28,389,606,26);
 mode.SelectedIndexChanged+=(s,e)=>{
 bool target=mode.SelectedIndex==0||mode.SelectedIndex==2;
 targetLabel.Visible=roi.Visible=dimensionLabel.Visible=dimensions.Visible=selectTarget.Visible=recover.Visible=target;
 hint.Text=new[]{"Câmera com paralaxe. Para seguir um alvo, indique a área com textura na primeira imagem.","Marcadores amarelo, verde, magenta e ciano. Veja LEIA.txt.","Use a grade de análise 480 × 270. Área mínima de 48 × 48 dentro da imagem.","Use uma cena com textura estática e deslocamento da câmera.","Cilindro vermelho vertical, texturizado e apoiado em um plano."}[mode.SelectedIndex];
 };mode.SelectedIndex=0;
 put(go,"Analisar e salvar JSON",28,420,300,40);go.BackColor=Color.FromArgb(19,108,104);
 put(show,"Abrir pasta do resultado",340,420,292,40);show.Enabled=false;
 put(after,"Exportar câmera para o After…",28,466,604,34);after.Click+=async(s,e)=>{
 string json=output.Text;
 if(!File.Exists(input.Text)||!File.Exists(json)){status.Text="Escolha o vídeo e o JSON já analisado com câmera 3D.";return;}
 using(var f=new SaveFileDialog{Filter="Script do After Effects|*.jsx",InitialDirectory=Path.GetDirectoryName(Path.GetFullPath(json)),FileName=Path.GetFileNameWithoutExtension(json)+".after.jsx",OverwritePrompt=false})if(f.ShowDialog()==DialogResult.OK)await Export(f.FileName);
 };
 put(status,"Escolha um vídeo para iniciar.",28,507,606,54);
 put(new Label(),"Prévia experimental  ·  FFmpeg 8.1.4 LGPL 2.1+  ·  Fontes e licenças na pasta do app",28,564,625,24);
 input.TextChanged+=(s,e)=>{roi.Clear();dimensions.Clear();show.Enabled=false;};
 radial.TextChanged+=(s,e)=>roi.Clear();
 focal.TextChanged+=(s,e)=>{if(!string.IsNullOrWhiteSpace(radial.Text))roi.Clear();};
 pick.Click+=(s,e)=>{using(var f=new OpenFileDialog{Filter="Vídeo|*.mp4;*.mov;*.mkv;*.avi;*.webm;*.m4v;*.3gp"})if(f.ShowDialog()==DialogResult.OK){input.Text=f.FileName;output.Text=f.FileName+".mov3d.json";}};
 save.Click+=(s,e)=>{using(var f=new SaveFileDialog{Filter="JSON|*.json",FileName="mov3d.json",OverwritePrompt=false})if(f.ShowDialog()==DialogResult.OK)output.Text=f.FileName;};
 show.Click+=(s,e)=>Process.Start("explorer.exe","/select,\""+last+"\"");
 output.TextChanged+=(s,e)=>show.Enabled=false;
 go.Click+=async(s,e)=>await Run();
 selectTarget.Click+=async(s,e)=>await PickTarget();
 FormClosing+=(s,e)=>{if(busy){e.Cancel=true;status.Text="Aguarde o processamento concluir."; }};
 try{var a=File.ReadAllLines(state);if(a.Length==4||a.Length==7||a.Length==8){input.Text=a[0];output.Text=a[1];mode.SelectedIndex=int.Parse(a[2]);if(a.Length>=7){if(a.Length==8)recover.Checked=a[7]!="off";focal.Text=a[4];radial.Text=a[5];roi.Text=a[3];dimensions.Text=a[6];}else if(mode.SelectedIndex==2)roi.Text=a[3];status.Text="Última tentativa recuperada. Confira os caminhos e reinicie a análise.";}}catch{}
 }
 ProcessStartInfo Child(string command,string src,string dst,string mm,string coeff){
 var info=new ProcessStartInfo(Path.Combine(root,"node.exe"),command){UseShellExecute=false,CreateNoWindow=true,WorkingDirectory=root,RedirectStandardOutput=true,RedirectStandardError=true};
 info.EnvironmentVariables.Remove("NODE_OPTIONS");info.EnvironmentVariables.Remove("NODE_PATH");
 info.EnvironmentVariables["MOV3D_INPUT"]=src;info.EnvironmentVariables["MOV3D_OUTPUT"]=dst;
 info.EnvironmentVariables["MOV3D_FOCAL35"]=mm;info.EnvironmentVariables["MOV3D_RADIAL"]=coeff;
 return info;
 }
 async Task PickTarget(){
 busy=true;
 bool canShow=show.Enabled;
 foreach(Control c in Controls)c.Enabled=c==status;
 string preview=Path.Combine(Path.GetTempPath(),"MOV3D-"+Guid.NewGuid().ToString("N")+".bmp");
 try{
 string src=Path.GetFullPath(input.Text);
 if(!LocalDrive(src)||!File.Exists(src))throw new Exception("Escolha um vídeo local existente.");
 string mm=ReadFocal(focal.Text);
 string coeff=ReadRadial(radial.Text,mm);
 status.Text="Lendo o primeiro quadro…";
 var info=Child("video.cjs --preview",src,preview,mm,coeff);
 await Task.Run(()=>{
 using(var p=Process.Start(info)){
 var output=p.StandardOutput.ReadToEndAsync();var error=p.StandardError.ReadToEndAsync();
 p.WaitForExit();
 output.GetAwaiter().GetResult();error.GetAwaiter().GetResult();
 if(p.ExitCode!=0)throw new Exception("Não foi possível abrir o quadro. Confira o vídeo e os ajustes de lente.");
 }
 });
 using(var image=new Bitmap(preview)){
 var region=ChooseRegion(image);
 if(region!=null){
 roi.Text=region;
 status.Text="Alvo selecionado. Analise o vídeo para salvar o rastreamento.";
 }else status.Text="Seleção encerrada.";
 }
 }catch(Exception e){status.Text=e.Message;}
 finally{
 try{File.Delete(preview);}catch(IOException){}catch(UnauthorizedAccessException){}
 busy=false;foreach(Control c in Controls)c.Enabled=true;show.Enabled=canShow;
 }
 }
 static bool ValidCorners(int[] a){
 if(a.Length!=8||Array.Exists(a,n=>n<0))return false;
 for(int i=0;i<8;i+=2){
 int x=a[i],y=a[i+1],u=a[(i+2)%8],v=a[(i+3)%8],r=a[(i+4)%8],s=a[(i+5)%8];
 if(x>480||y>270||u>480||v>270||r>480||s>270)return false;
 if((u-x)*(u-x)+(v-y)*(v-y)<144||(u-x)*(s-v)-(v-y)*(r-u)<100)return false;
 }
 return true;
 }
 string ChooseRegion(Bitmap image){
 using(var dialog=new Form{Text="Selecionar alvo",ClientSize=new Size(504,366),StartPosition=FormStartPosition.CenterParent,FormBorderStyle=FormBorderStyle.FixedDialog,MaximizeBox=false,MinimizeBox=false}){
 var picture=new PictureBox{Image=image,Location=new Point(12,48),Size=new Size(480,270),Cursor=Cursors.Cross};
 var instructions=new Label{Text="Arraste sobre o alvo com textura. Use 4 cantos para uma tela inclinada.",Location=new Point(12,7),Size=new Size(478,38)};
 var accept=new Button{Text="Usar seleção",Location=new Point(242,328),Size=new Size(122,27),Enabled=false,DialogResult=DialogResult.OK};
 var cancel=new Button{Text="Cancelar",Location=new Point(370,328),Size=new Size(122,27),DialogResult=DialogResult.Cancel};
 var polygon=new CheckBox{Text="4 cantos",Location=new Point(12,328),Size=new Size(100,27)};
 var reset=new Button{Text="Recomeçar",Location=new Point(116,328),Size=new Size(115,27)};
 dialog.Controls.AddRange(new Control[]{picture,instructions,accept,cancel,polygon,reset});dialog.AcceptButton=accept;dialog.CancelButton=cancel;
 var start=Point.Empty;var selection=Rectangle.Empty;bool dragging=false;
 var points=new List<Point>();
 Func<int[]> coords=()=>points.Count==4?
 new[]{points[0].X,points[0].Y,points[1].X,points[1].Y,points[2].X,points[2].Y,points[3].X,points[3].Y}:new int[0];
 Action clear=()=>{
 dragging=false;picture.Capture=false;points.Clear();selection=Rectangle.Empty;accept.Enabled=false;
 instructions.Text=polygon.Checked?"Clique no canto superior esquerdo e siga em sentido horário. Botão direito desfaz o último canto.":"Arraste sobre o alvo com textura. Use 4 cantos para uma tela inclinada.";
 picture.Invalidate();
 };
 polygon.CheckedChanged+=(s,e)=>clear();reset.Click+=(s,e)=>clear();
 Action<Point> update=point=>{
 point.X=Math.Max(0,Math.Min(480,point.X));point.Y=Math.Max(0,Math.Min(270,point.Y));
 selection=Rectangle.FromLTRB(Math.Min(start.X,point.X),Math.Min(start.Y,point.Y),Math.Max(start.X,point.X),Math.Max(start.Y,point.Y));
 accept.Enabled=selection.Width>=48&&selection.Height>=48;picture.Invalidate();
 };
 picture.MouseDown+=(s,e)=>{
 if(polygon.Checked){
 if(e.Button==MouseButtons.Right&&points.Count>0)points.RemoveAt(points.Count-1);
 else if(e.Button==MouseButtons.Left&&points.Count<4)points.Add(e.Location);
 accept.Enabled=ValidCorners(coords());
 instructions.Text=points.Count==4&&!accept.Enabled?"Contorno inválido. Marque 4 cantos em sentido horário, com lados de 12 pixels ou mais.":points.Count+" de 4 cantos. Siga em sentido horário. Botão direito desfaz o último canto.";
 picture.Invalidate();
 }else if(e.Button==MouseButtons.Left){start=e.Location;dragging=true;picture.Capture=true;update(e.Location);}
 };
 picture.MouseMove+=(s,e)=>{if(dragging)update(e.Location);};
 picture.MouseUp+=(s,e)=>{if(dragging){dragging=false;picture.Capture=false;update(e.Location);}};
 picture.Paint+=(s,e)=>{
 using(var pen=new Pen(points.Count==4&&!accept.Enabled?Color.Orange:Color.Aqua,2)){
 if(!polygon.Checked&&selection.Width>0&&selection.Height>0)e.Graphics.DrawRectangle(pen,selection);
 if(points.Count>1)e.Graphics.DrawLines(pen,points.ToArray());
 if(points.Count==4)e.Graphics.DrawLine(pen,points[3],points[0]);
 foreach(var p in points)e.Graphics.DrawEllipse(pen,p.X-3,p.Y-3,6,6);
 }
 };
 if(dialog.ShowDialog(this)!=DialogResult.OK||!accept.Enabled)return null;
 return string.Join(" ",polygon.Checked?coords():new[]{selection.X,selection.Y,selection.Width,selection.Height});
 }
 }
 public async Task Run(){
 busy=true;foreach(Control c in Controls)c.Enabled=c==status;
 bool done=false;
 try{
 string src=Path.GetFullPath(input.Text),dst=Path.GetFullPath(output.Text);
 if(!LocalDrive(src)||!LocalDrive(dst))throw new Exception("Escolha arquivos em uma unidade local.");
 if(!File.Exists(src))throw new Exception("Escolha um vídeo existente.");
 if(!dst.EndsWith(".json",StringComparison.OrdinalIgnoreCase)||!Directory.Exists(Path.GetDirectoryName(dst)))throw new Exception("Escolha um destino JSON válido.");
 if(File.Exists(dst))throw new Exception("O arquivo já existe. Escolha outro nome.");
 bool target=mode.SelectedIndex==0||mode.SelectedIndex==2;
 bool quad=roi.Text.Split((char[])null,StringSplitOptions.RemoveEmptyEntries).Length==8;
 string rect=target?Numeric(roi.Text,quad?8:4,"Digite X Y largura altura ou quatro pares X Y."):"";
 if(mode.SelectedIndex==2&&rect=="")throw new Exception("Selecione um retângulo ou quatro cantos.");
 if(rect!=""){
 int[] a;
 try{a=Array.ConvertAll(rect.Split(' '),int.Parse);}catch{throw new Exception("Use números inteiros na seleção.");}
 if(quad){if(!ValidCorners(a))throw new Exception("Marque quatro cantos em sentido horário, com lados de 12 pixels ou mais.");}
 else if(a[0]<0||a[1]<0||a[2]<48||a[3]<48||a[0]>480-a[2]||a[1]>270-a[3])throw new Exception("Retângulo fora da grade ou menor que 48 × 48.");
 }
 string mm=ReadFocal(focal.Text);
 string coeff=ReadRadial(radial.Text,mm);
 string size=target?Numeric(dimensions.Text,2,"Digite largura e altura em mm, separadas por espaço."):"";
 if(size!=""){
 if(mm=="")throw new Exception("Preencha a focal calibrada para usar medidas reais.");
 if(rect=="")throw new Exception("Selecione o alvo para usar medidas reais.");
 var values=Array.ConvertAll(size.Split(' '),v=>double.Parse(v,CultureInfo.InvariantCulture));
 if(Array.Exists(values,v=>v<=0||v>100000))throw new Exception("Informe largura e altura maiores que zero e de até 100.000 mm.");
 }
 string tmp=dst+"."+Guid.NewGuid().ToString("N")+".part";
 Directory.CreateDirectory(Path.GetDirectoryName(state));File.WriteAllLines(state,new[]{src,dst,mode.SelectedIndex.ToString(),rect,mm,coeff,size,recover.Checked?"auto":"off"});
 var info=Child("video.cjs",src,tmp,mm,coeff);
 info.EnvironmentVariables["MOV3D_MODE"]=Modes[mode.SelectedIndex];
 info.EnvironmentVariables["MOV3D_RECOVERY"]=recover.Checked?"auto":"off";
 info.EnvironmentVariables["MOV3D_ROI"]=rect;info.EnvironmentVariables["MOV3D_DIMENSIONS"]=size;
 status.Text="Analisando… A duração depende do vídeo.";
 string exportNote="",measured="";
 bool partial=await Task.Run(()=>{
 try{
 string result;
 using(var p=Process.Start(info)){
 var read=p.StandardOutput.ReadToEndAsync();var error=p.StandardError.ReadToEndAsync();
 if(!p.WaitForExit(timeout)){p.Kill();p.WaitForExit();throw new Exception("Tempo esgotado. Tente um trecho mais curto.");}
 if(p.ExitCode==124)throw new Exception("Tempo esgotado no rastreamento.");
 if(p.ExitCode==4)throw new Exception("A imagem tem pouca textura para rastrear.");
 if(p.ExitCode==5)throw new Exception("A câmera quase não se moveu. É preciso deslocamento para medir a profundidade.");
 if(p.ExitCode==6)throw new Exception("A câmera se perdeu. Causas comuns: câmera que só gira, muita coisa em movimento, fumaça, desfoque ou cortes. Tente um trecho mais curto.");
 if(p.ExitCode!=0||!File.Exists(tmp)){
 string detail=error.GetAwaiter().GetResult();
 if(detail.Contains("active picture"))throw new Exception("A área do alvo precisa ficar dentro da imagem e ter textura visível desde o primeiro quadro.");
 if(detail.Contains("coefficients fold"))throw new Exception("Os coeficientes deformam a imagem de forma inválida. Confira também a focal.");
 throw new Exception("Não foi possível analisar. Confira o formato do vídeo, a textura e o modo escolhido.");
 }
 result=read.GetAwaiter().GetResult();
 }
 File.Move(tmp,dst);
 foreach(string row in result.Split('\n')){var n=row.Trim().Split(' ');if(n.Length==3&&n[0]=="Measured"&&n[1]!=n[2])measured="Câmera medida em "+n[1]+" de "+n[2]+" quadros. ";}
 if(result.Contains("AfterEffects")){
 try{File.Move(tmp+".jsx",dst+".jsx");exportNote=" | After Effects: "+dst+".jsx";}
 catch(IOException){exportNote=" | JSX disponível em "+tmp+".jsx";}
 }else if(result.Contains("Partial JSX"))exportNote=" | Falha no JSX.";
 if(result.Contains("BlenderCamera")){
 try{File.Move(tmp+".py",dst+".py");exportNote+=" | Blender: "+dst+".py";}
 catch(IOException){exportNote+=" | Blender disponível em "+tmp+".py";}
 }else if(result.Contains("Partial Blender"))exportNote+=" | Falha no Blender.";
 return result.Contains("Partial");
 }finally{if(File.Exists(tmp))File.Delete(tmp);}
 });
 done=true;last=dst;status.Text=measured+(partial?"Análise parcial. Confira os avisos no JSON salvo em ":"Concluído. JSON salvo em ")+dst+exportNote;
 try{File.Delete(state);}catch{}
 }catch(Exception e){status.Text=e.Message;}
 finally{busy=false;foreach(Control c in Controls)c.Enabled=true;show.Enabled=done;}
 }
 public async Task Export(string file){
 busy=true;foreach(Control c in Controls)c.Enabled=c==status;
 bool done=false;
 try{
 string src=Path.GetFullPath(input.Text),json=Path.GetFullPath(output.Text),dst=Path.GetFullPath(file);
 if(!LocalDrive(src)||!LocalDrive(json)||!LocalDrive(dst))throw new Exception("Escolha arquivos em uma unidade local.");
 if(!File.Exists(src)||!File.Exists(json))throw new Exception("Escolha o vídeo e o JSON já analisado com câmera 3D.");
 var info=new ProcessStartInfo(Path.Combine(root,"node.exe"),"after.cjs \""+json+"\" \""+src+"\" \""+dst+"\""){UseShellExecute=false,CreateNoWindow=true,WorkingDirectory=root,RedirectStandardError=true,StandardErrorEncoding=System.Text.Encoding.UTF8};
 info.EnvironmentVariables.Remove("NODE_OPTIONS");info.EnvironmentVariables.Remove("NODE_PATH");
 status.Text="Exportando para o After…";
 await Task.Run(()=>{
 using(var p=Process.Start(info)){
 string error=p.StandardError.ReadToEnd().Trim();p.WaitForExit();
 if(p.ExitCode!=0)throw new Exception(error.Length>0?error:"Não foi possível exportar.");}
 });
 done=true;last=dst;status.Text="Script salvo em "+dst+"\nNo After, use Arquivo > Scripts > Executar arquivo de script.";
 }catch(Exception e){status.Text=e.Message;}
 finally{busy=false;foreach(Control c in Controls)c.Enabled=true;show.Enabled=done;}
 }
}
