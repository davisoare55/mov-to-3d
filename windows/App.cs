using System.Reflection;
using System;
using System.IO;
using System.Diagnostics;
using System.Drawing;
using System.Threading.Tasks;
using System.Windows.Forms;
[assembly: AssemblyVersion("0.2.1.5")]
public class Studio:Form {
 public TextBox input=new TextBox(),output=new TextBox(),roi=new TextBox();
 public ComboBox mode=new ComboBox();
 public Button go=new Button(),pick=new Button(),save=new Button(),show=new Button();
 public Label status=new Label();
 string root=AppDomain.CurrentDomain.BaseDirectory;
 string state=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"MOV3D","pending5.txt");
 public int timeout=-1;
 public bool busy;
 void put(Control c,string text,int x,int y,int w,int h){
 c.Text=text;c.SetBounds(x,y,w,h);Controls.Add(c);
 if(c is Button){c.BackColor=Color.FromArgb(47,62,82);((Button)c).FlatStyle=FlatStyle.Flat;((Button)c).FlatAppearance.BorderSize=0;}
 }
 public Action<string> OpenSupport=url=>Process.Start(new ProcessStartInfo(url){UseShellExecute=true});
 public ContextMenuStrip support=new ContextMenuStrip();
 void AddSupport(string title,string url){
 support.Items.Add(title,null,(s,e)=>{try{OpenSupport(url);}catch{status.Text="Abra no navegador: "+url;}});
 }
 public Studio(){
 Text="MOV.3D   |   Prévia 0.2.1 · Build 5";Font=new Font("Segoe UI",10);BackColor=Color.FromArgb(17,23,34);ForeColor=Color.White;
 AutoScaleMode=AutoScaleMode.Dpi;ClientSize=new Size(660,485);StartPosition=FormStartPosition.CenterScreen;FormBorderStyle=FormBorderStyle.FixedSingle;MaximizeBox=false;
 var title=new Label{Font=new Font("Segoe UI",19,FontStyle.Bold)};
 put(title,"MOV.3D   /   Rastreamento",24,17,610,44);
 var help=new Button();put(help,"Apoiar ▾",510,16,122,38);
 help.BringToFront();help.AccessibleName="Apoio opcional";
 AddSupport("Apoiar MOV.3D","https://github.com/davisoare55/mov-to-3d#support");
 AddSupport("LETR Pro","https://apps.apple.com/app/id6771157732");
 help.Click+=(s,e)=>support.Show(help,new Point(0,help.Height));
 put(new Label(),"Vídeos 16:9  ·  Vídeo inteiro  ·  Escala relativa  ·  Processamento local",26,66,620,27);
 put(input,"",28,105,442,30);put(pick,"Escolher vídeo",483,101,150,34);
 put(output,"",28,153,442,30);put(save,"Salvar como…",483,149,150,34);
 put(mode,"",28,201,605,32);mode.DropDownStyle=ComboBoxStyle.DropDownList;
 mode.Items.AddRange(new object[]{"Câmera 3D e nuvem de pontos  ·  cilindro vermelho opcional","Placa 3D com quatro marcadores coloridos","Plano 2D por retângulo"});
 put(roi,"120 55 239 159",28,246,153,30);
 var hint=new Label();put(hint,"",193,245,442,50);
 mode.SelectedIndexChanged+=(s,e)=>{roi.Visible=mode.SelectedIndex==2;hint.Text=new[]{"Use uma cena com textura e deslocamento da câmera.","Marcadores amarelo, verde, magenta e ciano. Veja LEIA.txt.","X, Y, largura e altura na grade 480 × 270. Mínimo 48 × 48."}[mode.SelectedIndex];};mode.SelectedIndex=0;
 put(go,"Analisar e salvar JSON",28,303,300,44);go.BackColor=Color.FromArgb(19,108,104);
 put(show,"Abrir pasta do resultado",340,303,292,44);show.Enabled=false;
 put(status,"Escolha um vídeo para iniciar.",28,367,606,66);
 put(new Label(),"Prévia experimental  ·  FFmpeg 8.1.4 LGPL 2.1+  ·  Fontes e licenças na pasta do app",28,447,625,32);
 pick.Click+=(s,e)=>{using(var f=new OpenFileDialog{Filter="Vídeo|*.mp4;*.mov;*.mkv;*.avi"})if(f.ShowDialog()==DialogResult.OK){input.Text=f.FileName;output.Text=f.FileName+".mov3d.json";}};
 save.Click+=(s,e)=>{using(var f=new SaveFileDialog{Filter="JSON|*.json",FileName="mov3d.json",OverwritePrompt=false})if(f.ShowDialog()==DialogResult.OK)output.Text=f.FileName;};
 show.Click+=(s,e)=>Process.Start("explorer.exe","/select,\""+output.Text+"\"");
 output.TextChanged+=(s,e)=>show.Enabled=false;
 go.Click+=async(s,e)=>await Run();
 FormClosing+=(s,e)=>{if(busy){e.Cancel=true;status.Text="Aguarde o processamento concluir."; }};
 try{var a=File.ReadAllLines(state);if(a.Length==4){input.Text=a[0];output.Text=a[1];mode.SelectedIndex=int.Parse(a[2]);roi.Text=a[3];status.Text="Última tentativa recuperada. Confira os caminhos e reinicie a análise.";}}catch{}
 }
 public async Task Run(){
 busy=true;foreach(Control c in Controls)c.Enabled=c==status;
 bool done=false;
 try{
 string src=Path.GetFullPath(input.Text),dst=Path.GetFullPath(output.Text);
 if(!File.Exists(src))throw new Exception("Escolha um vídeo existente.");
 if(!dst.EndsWith(".json",StringComparison.OrdinalIgnoreCase)||!Directory.Exists(Path.GetDirectoryName(dst)))throw new Exception("Escolha um destino JSON válido.");
 if(File.Exists(dst))throw new Exception("O arquivo já existe. Escolha outro nome.");
 string args=(mode.SelectedIndex==2?"plane.cjs":"video.cjs")+" \""+src+"\"";
 if(mode.SelectedIndex==1)args+=" plate";
 if(mode.SelectedIndex==2){
 var a=Array.ConvertAll(roi.Text.Split(new[]{' '},StringSplitOptions.RemoveEmptyEntries),int.Parse);
 if(a.Length!=4||a[0]<0||a[1]<0||a[2]<48||a[3]<48||a[0]>480-a[2]||a[1]>270-a[3])throw new Exception("Retângulo inválido.");
 args+=" "+string.Join(" ",a);}
 string tmp=dst+"."+Guid.NewGuid().ToString("N")+".part";
 Directory.CreateDirectory(Path.GetDirectoryName(state));File.WriteAllLines(state,new[]{src,dst,mode.SelectedIndex.ToString(),roi.Text});
 var info=new ProcessStartInfo(Path.Combine(root,"node.exe"),args){UseShellExecute=false,CreateNoWindow=true,WorkingDirectory=root};
 info.EnvironmentVariables.Remove("NODE_OPTIONS");info.EnvironmentVariables.Remove("NODE_PATH");info.EnvironmentVariables["MOV3D_OUTPUT"]=tmp;
 status.Text="Analisando… A duração depende do vídeo.";
 await Task.Run(()=>{
 try{
 using(var p=Process.Start(info)){
 if(!p.WaitForExit(timeout)){p.Kill();p.WaitForExit();throw new Exception("Tempo esgotado. Tente um trecho mais curto.");}
 if(p.ExitCode==124)throw new Exception("Tempo esgotado no rastreamento.");
 if(p.ExitCode!=0||!File.Exists(tmp))throw new Exception("Não foi possível analisar. Confira o formato do vídeo, a textura e o modo escolhido.");}
 File.Move(tmp,dst);
 }finally{if(File.Exists(tmp))File.Delete(tmp);}
 });
 done=true;status.Text="Concluído. JSON salvo em "+dst;
 try{File.Delete(state);}catch{}
 }catch(Exception e){status.Text=e.Message;}
 finally{busy=false;foreach(Control c in Controls)c.Enabled=true;show.Enabled=done;}
 }
 [STAThread] public static void Main(){Application.EnableVisualStyles();Application.Run(new Studio());}
}
