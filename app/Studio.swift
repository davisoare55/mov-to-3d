import simd
import SwiftUI
import Combine
import AVFoundation
import UniformTypeIdentifiers
import CryptoKit

// Localize display strings only. JSON keys, IDs, model arguments and session values stay stable.
private func prefersPortuguese(_ languages: [String]) -> Bool {
    languages.first?.lowercased().split(whereSeparator: { $0 == "-" || $0 == "_" }).first == "pt"
}
private let portuguese = prefersPortuguese(Locale.preferredLanguages)
private func ui(_ pt: String, _ en: String) -> String { portuguese ? pt : en }


// Keep unknown diagnostics intact, including details provided by newer engines.
private func diagnostic(_ value: String) -> String {
    guard !portuguese else { return value }
    let messages = [
        "Rosto não localizado": "Face not found",
        "Mãos não localizadas": "Hands not found",
        "Corpo não localizado": "Body not found",
        "Câmera: cenário visível insuficiente": "Camera: insufficient visible background",
        "Distâncias extras não usadas: a lente muda de zoom": "Extra distances skipped because the lens zoom changes",
        "Câmera com pouco fundo depois de tirar os alvos": "Little background remains after excluding targets",
        "Numeração por duração. Vínculos candidatos apenas nos intervalos indicados": "Numbered by duration. Possible matches apply only to the indicated ranges",
        "Sem profundidade não há como medir o chão. Ligue a profundidade ou marque o plano": "Enable depth or mark a plane to measure the floor",
        "Nenhum plano horizontal amplo e claro nesta tomada. Marque o chão se ele aparecer": "No clear, wide horizontal plane in this shot. Mark the floor if visible",
        "Há um plano horizontal, mas ele pode ser mesa, cama ou bancada. Marque o chão para alinhar": "The horizontal plane may be a table, bed or counter. Mark the floor to align",
        "Horizonte nivelado pela mesa. O piso não aparece o bastante para medir a altura": "Horizon leveled using the table. Not enough floor is visible to measure height",
        "Grade estimada pelo plano dominante junto aos pés. Confirme a altura do piso.": "Grid estimated from the main plane near the feet. Confirm floor height.",
        "O piso não aparece. O horizonte está nivelado e a grade fica na superfície mais baixa que a cena mostra": "Floor not visible. Horizon leveled and grid placed on the lowest visible surface"
    ]
    if value.hasPrefix("Não apareceu no trecho: ") {
        return "Not found in range: " + value.dropFirst("Não apareceu no trecho: ".count)
    }
    return messages[value] ?? value
}

/// Results, models and generated scenes remain independent of the engine version.
private let previewBuild = Bundle.main.bundleIdentifier == "local.mov3d.bundle.qa"
private let buildNumber = Bundle.main.object(forInfoDictionaryKey:"CFBundleVersion") as? String ?? "dev"
let support = FileManager.default.urls(for:.applicationSupportDirectory,in:.userDomainMask)[0]
 .appendingPathComponent(previewBuild ? "MOVto3D-Build\(buildNumber)-QA" : "MOVto3D")
private let packagedEngine = Result { try PackagedEngine.load() }

/// Source discovery is only used by the development build.
let root:URL = {
 switch packagedEngine {
 case .success(let engine?):
  return engine.root(in:support)
 case .failure:
  return URL(fileURLWithPath:"/dev/null")
 case .success(nil):
  let engine="src/mov_to_3d_engine/areas.py"
  var options=[ProcessInfo.processInfo.environment["MOV_TO_3D_ROOT"],Bundle.main.object(forInfoDictionaryKey:"MOVto3DRoot") as? String].compactMap{$0}.map{URL(fileURLWithPath:$0)}
  var up=Bundle.main.bundleURL
  for _ in 0..<4{up.deleteLastPathComponent();options.append(up)}
  return options.first{FileManager.default.fileExists(atPath:$0.appendingPathComponent(engine).path)} ?? up
 }
}()

/// Packaged workers run against the prepared engine, even when launched from a development shell.
private func workerEnvironment() -> [String:String] {
 let inherited=ProcessInfo.processInfo.environment
 guard case .success(.some) = packagedEngine else {return inherited}
 let allowed=["HOME","TMPDIR","LANG","LC_ALL","USER","LOGNAME","BLENDER"]
 var environment=inherited.filter{allowed.contains($0.key)}
 environment["PATH"]="/usr/bin:/bin:/usr/sbin:/sbin"
 environment["PYTHONNOUSERSITE"]="1"
 environment["MOV_TO_3D_MODELS"]=support.appendingPathComponent("models",isDirectory:true).path
 return environment
}

private struct ModelConsent:View {
 @Binding var accepted:Bool

 var body:some View {
  if let resources=Bundle.main.resourceURL {
   Link(ui("Ler licenças","Read licenses"),destination:resources.appendingPathComponent("THIRD_PARTY.md"))
  }
  Toggle(ui("Aceito as licenças e quero baixar os modelos","I accept the licenses and want to download the models"),isOn:$accepted)
 }
}

private struct ModelDownloads:View {
 let engine:PackagedEngine
 @Environment(\.dismiss) private var dismiss
 @State private var accepted=false
 @State private var busy=false
 @State private var checking=true
 @State private var downloaded=false
 @State private var failure:String?

 var body:some View {
  VStack(spacing:16) {
   Text(ui("Modelos de rastreamento","Tracking models")).font(.headline)
   if checking {ProgressView(ui("Conferindo modelos…","Checking models…"))} else if busy {
    ProgressView(ui("Baixando modelos…","Downloading models…"))
   } else if downloaded {
    Text(ui("Os modelos estão prontos.","The models are ready."))
   } else {
    Text(ui("Baixe os modelos que faltam para usar identificação, profundidade e outros rastreios por IA.",
            "Download missing models for identification, depth and other AI tracking features."))
    if let failure {Text(failure).foregroundColor(.orange).textSelection(.enabled)}
    ModelConsent(accepted:$accepted)
   }
   HStack {
    Button(ui("Fechar","Close")){dismiss()}.disabled(busy)
    if !checking && !busy && !downloaded {
     Button(ui("Baixar modelos","Download models")) {
      busy=true;failure=nil
      Task {
       do {
        try await Task.detached { try engine.prepare(in:support,models:true) }.value
        downloaded=true
       } catch {failure=error.localizedDescription}
       busy=false
      }
     }.buttonStyle(.borderedProminent).disabled(!accepted)
    }
   }
  }.padding(24).frame(width:450).interactiveDismissDisabled(busy)
  .task {
   downloaded=await Task.detached {engine.modelsReady(in:support)}.value
   accepted=engine.hasConsent
   checking=false
  }
 }
}

private struct Welcome<Content: View>:View {
 let engine:PackagedEngine
 @ViewBuilder let content:()->Content
 @State private var ready:Bool?=nil
 @State private var busy=false
 @State private var models=false
 @State private var showModels=false
 @State private var failure:String?

 var body:some View {
  if ready==true {
   content()
    .toolbar {
     ToolbarItem {
      Button {showModels=true} label: {Label(ui("Modelos","Models"),systemImage:"arrow.down.circle")}
     }
    }
    .sheet(isPresented:$showModels){ModelDownloads(engine:engine)}
  } else {
   VStack(spacing:18) {
    Image(nsImage:NSApplication.shared.applicationIconImage).resizable().frame(width:96,height:96)
    Text("MOV.3D").font(.largeTitle.bold())
    if ready==nil || busy {
     ProgressView()
     Text(busy ? ui("Preparando o aplicativo…","Preparing the app…") : ui("Conferindo a instalação…","Checking the installation…"))
    } else {
     Text(ui("A configuração inicial precisa de internet e espaço livre.","First setup needs internet access and free space."))
     if let failure {Text(failure).foregroundColor(.orange).textSelection(.enabled)}
     ModelConsent(accepted:$models)
     Text(ui("Você também pode baixar os modelos depois, em Modelos.",
             "You can also download the models later from Models.")).foregroundStyle(.secondary)
     Button(failure==nil ? ui("Continuar","Continue") : ui("Tentar novamente","Try again")) {
      busy=true;failure=nil
      let downloadModels=models
      Task {
       do {
        try await Task.detached {try engine.prepare(in:support,models:downloadModels)}.value
        ready=true
       } catch {
        failure=error.localizedDescription
       }
       busy=false
      }
     }.buttonStyle(.borderedProminent)
    }
   }.padding(28).frame(maxWidth:.infinity,maxHeight:.infinity)
    .task {
     if ready==nil {
      models=engine.hasConsent
      do {ready=try await Task.detached {try engine.restore(in:support)}.value}
      catch {failure=error.localizedDescription;ready=false}
     }
    }
  }
 }
}
typealias V = SIMD3<Double>
typealias M = [[Double]]
func vec(_ a:[Double])->V { a.count==3 ? V(a[0],a[1],a[2]) : .zero }
func mul(_ a:M,_ p:V)->V { a.count==3 ? V(simd_dot(vec(a[0]),p),simd_dot(vec(a[1]),p),simd_dot(vec(a[2]),p)) : p }
struct Fixed:Decodable {let tomada:Int,estado:String,vertices:M?,forcado:Bool?,movel_desde:Int?}
struct ScaleFit:Decodable {let tomada:Int,fator:Double,aplicado:Bool}
struct Align:Decodable {let tomada:Int,estado:String,rotacao:M?,origem:[Double]?,plano:String?,aviso:String?
 // Leva um ponto do mundo para a cena com o chão em Y = 0. O arquivo não muda.
 func apply(_ p:V)->V {rotacao.map{mul($0,p-vec(origem ?? []))} ?? p}
}
struct Relative:Decodable {let relativa:[Double?]
 func text(_ i:Int)->String?{guard relativa.indices.contains(i),let v=relativa[i] else{return nil};return String(format:ui("%.2f× da distância inicial à câmera, estimada", "%.2f× the initial camera distance (estimated)"),v)}
}
struct Wish:Codable,Equatable {
 var id:String?,tipo:String?,quadro:Int?,clique:[Double]?,lado:String?,articulacao:String?,plano:String?,interage_com:Int?
 var name:String{[id.map(plainName) ?? tipo ?? ui("Clique", "Click"),articulacao.map{joints[$0] ?? $0},lado.map{portuguese ? $0 : (["esquerda":"left","direita":"right"][$0] ?? $0)}].compactMap{$0}.joined(separator:", ")}
}
let joints=portuguese ? ["ombro":"ombro","cotovelo":"cotovelo","punho":"punho","quadril":"quadril","joelho":"joelho","tornozelo":"tornozelo","nariz":"nariz","polegar":"polegar","indicador":"indicador","medio":"médio","anelar":"anelar","minimo":"mínimo"] : ["ombro":"shoulder","cotovelo":"elbow","punho":"wrist","quadril":"hip","joelho":"knee","tornozelo":"ankle","nariz":"nose","polegar":"thumb","indicador":"index finger","medio":"middle finger","anelar":"ring finger","minimo":"little finger"]
let bodyJoints=["nariz","ombro","cotovelo","punho","quadril","joelho","tornozelo"],handJoints=["punho","polegar","indicador","medio","anelar","minimo"]
struct Target:Decodable {
 let movimento_cena:[String]?
 let pedido:Wish?,candidatos:[String],estado:String,id:String?,estados:[String]?,pixels:[[Double]?]?,xyz:[[Double]?]?,distancia_px:[Double?]?,distancia_camera:Relative?
 enum Keys:String,CodingKey {case movimento_cena,pedido,candidatos,estado,id,estados,pixels,xyz,distancia_px,distancia_camera}
 init(from decoder:Decoder)throws {
  let c=try decoder.container(keyedBy:Keys.self)
  movimento_cena=try? c.decode([String].self,forKey:.movimento_cena)
  pedido=try? c.decode(Wish.self,forKey:.pedido);candidatos=try c.decode([String].self,forKey:.candidatos);estado=try c.decode(String.self,forKey:.estado)
  id=try? c.decode(String.self,forKey:.id);estados=try? c.decode([String].self,forKey:.estados)
  pixels=try? c.decode([[Double]?].self,forKey:.pixels);xyz=try? c.decode([[Double]?].self,forKey:.xyz)
  distancia_px=try? c.decode([Double?].self,forKey:.distancia_px);distancia_camera=try? c.decode(Relative.self,forKey:.distancia_camera)
 }
 func pixel(_ i:Int)->[Double]?{pixels?.indices.contains(i)==true ? pixels![i]:nil}
 func place(_ i:Int)->V?{xyz?.indices.contains(i)==true ? xyz![i].map(vec):nil}
 func gap(_ i:Int)->Double?{distancia_px?.indices.contains(i)==true ? distancia_px![i]:nil}
}
// Decode a separate guide. An incomplete mesh never replaces tracked samples.
struct RigidGuide:Decodable {
 struct Locked:Decodable {let tomada:Int,vertices:M,quadros_fora:Set<Int>?}
 struct Grip:Decodable {let quadro:Int,R:M,t:[Double]}
 let apoio_mao:[Grip]?,continuidade:[Grip]?
 let plano_estimado:Set<Int>?,frente_2d:[[M]]?,base_visivel:[[M]]?,inclinacao_estimada:Set<Int>?
 let sem_suporte:Set<Int>?
 let vertices:M,faces:[[Int]],R:[M]?,t:M?,fixos:[Locked]?,quadros_interpolados:[Int]?
 static func coordinates(_ v:M)->Bool{
  v.allSatisfy{$0.count==3 && $0.allSatisfy{$0.isFinite && abs($0)<1e12}}
 }
 var valid:Bool{
  guard (3...65536).contains(vertices.count),Self.coordinates(vertices),
        (1...131072).contains(faces.count),faces.allSatisfy({face in
         (3...4096).contains(face.count) && face.allSatisfy{vertices.indices.contains($0)}
        }), (R==nil) == (t==nil) else{return false}
  if let r=R,let u=t{
   guard r.count==u.count,!u.isEmpty,Self.coordinates(u),r.allSatisfy({$0.count==3 && Self.coordinates($0)}) else{return false}
  }
  if !((apoio_mao ?? []) + (continuidade ?? [])).allSatisfy({$0.quadro>=0 && $0.R.count==3 && Self.coordinates($0.R) && Self.coordinates([$0.t])}){return false}
  return fixos?.allSatisfy{$0.vertices.count==vertices.count && Self.coordinates($0.vertices) && ($0.quadros_fora?.allSatisfy{$0>=0} ?? true)} ?? true
 }
}
struct TrackingAudit:Decodable {
 struct ErrorSet:Decodable {let amostras:Int,mediana_px:Double?,p90_px:Double?}
 let medidos:Int,deteccoes:Int,retomados:Int,estimados:Int,ausentes:Int,incertos:Int,total:Int
 let fora_da_tela:Int,apoio_mao:Int,malha_interpolada:Int,oclusao:Int?
 let residuos:[String:ErrorSet],retornos:Set<Int>
 let reobservados:Int?,reaparecimentos:Set<Int>?,previsoes:Set<Int>?,observacoes_2d:[String:Int]?
}
// A partial surface is a fallback only for the matching limb of a visible body.
func coveredLimb(_ id:String,_ points:[[Double]],_ box:[Double])->Bool{
 guard box.count>=5 else{return false}
 func inside(_ p:[Double])->Bool{
  p.count==2 && p[0]>=box[1] && p[0]<=box[3] && p[1]>=box[2] && p[1]<=box[4]
 }
 if id.hasPrefix("Arm_"){
  for j in 11...14 where points.indices.contains(j+2) {
   let a=points[j],b=points[j+2]
   guard a.count==2,b.count==2 else{continue}
   for t in [0.0,0.25,0.5,0.75,1.0] {
    if inside([a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])]){return true}
   }
  }
  return false
 }
 let joints=id.hasPrefix("Hand_") ? [15,16,17,18,19,20,21,22] : (id.hasPrefix("Foot_") ? [27,28,29,30,31,32]:[])
 return joints.contains{points.indices.contains($0) && inside(points[$0])}
}
struct Area:Decodable {
 struct LocalAnchor:Decodable {
  let entrada_estimada:Bool?
  let vista_estimada:[String:M]?
  func points(_ i:Int,orbit:Bool)->[V]{
   if !orbit,let v=vista_estimada?[String(i)],v.count==vertices.count,RigidGuide.coordinates(v){return v.map(vec)}
   return vertices.map(vec)
  }
  let inicio:Int,fim:Int,vertices:M,faces:[[Int]]
  var valid:Bool {
   inicio>=0 && fim>inicio && (3...1024).contains(vertices.count) && RigidGuide.coordinates(vertices) &&
    (1...2048).contains(faces.count) && faces.allSatisfy{$0.count>=3 && $0.allSatisfy{vertices.indices.contains($0)}}
  }
 }
 let ancoras_locais:[LocalAnchor]?
 func anchor(_ i:Int)->LocalAnchor?{ancoras_locais?.first{$0.inicio<=i && i<$0.fim}}

 struct Partial:Decodable {let vertices:M, faces:[[Int]], vertices_previstos:[Int]?}
 let escala_previa:[Double]?
 func previewScale(_ i:Int)->Double{
  guard let a=escala_previa,a.indices.contains(i),a[i]>0.25,a[i]<4 else{return 1}
  return a[i]
 }
 let malha_parcial:[Partial?]?
 let validacao:TrackingAudit?
 let geometria:RigidGuide?
 let continuidade:[RigidGuide.Grip]?
 struct MeshRef:Decodable {let arquivo:String}
 let mhr:MeshRef?
 let distancia_camera:Relative?,caixas:M?
 let fixo:[Fixed]?,ajuste_cenario:[ScaleFit]?,fator_apoio:[Double]?
 let tomada_por_ponto:[Int]?
 let tipo:String
 let origem_rotacao:[String]?
 let R:[M]?, t:M?, vertices:M?, pontos3d:[M]?, inicio:Int?, estado:[String]?, erro_px:[Double?]?
 let pontos2d:[M]?
 let pontos:M?, centro:M?, pontos_vivos:[M]?, visivel:[[Int]]?
 enum Keys:String,CodingKey {case ancoras_locais,pontos2d,escala_previa,malha_parcial,validacao,geometria,continuidade,mhr,origem_rotacao,distancia_camera,caixas,fixo,ajuste_cenario,fator_apoio,tomada_por_ponto,tipo,R,t,vertices,pontos3d,inicio,estado,erro_px,pontos,centro,pontos_vivos,visivel}
 init(from decoder:Decoder)throws {
  let c=try decoder.container(keyedBy:Keys.self)
  ancoras_locais=(try? c.decode([LocalAnchor].self,forKey:.ancoras_locais))?.filter{$0.valid}
  pontos2d=try? c.decode([M].self,forKey:.pontos2d)
  escala_previa=try? c.decode([Double].self,forKey:.escala_previa)
  malha_parcial=try? c.decode([Partial?].self,forKey:.malha_parcial)
  validacao=try? c.decode(TrackingAudit.self,forKey:.validacao)
  mhr=try? c.decode(MeshRef.self,forKey:.mhr)
  let guide=try? c.decode(RigidGuide.self,forKey:.geometria)
  let bridges=try? c.decode([RigidGuide.Grip].self,forKey:.continuidade)
  continuidade=bridges?.filter{$0.quadro>=0 && $0.R.count==3 && RigidGuide.coordinates($0.R) && RigidGuide.coordinates([$0.t])}
  origem_rotacao=try? c.decode([String].self,forKey:.origem_rotacao)
  distancia_camera=try? c.decode(Relative.self,forKey:.distancia_camera);caixas=try? c.decode(M.self,forKey:.caixas)
  tomada_por_ponto=try? c.decode([Int].self,forKey:.tomada_por_ponto)
  tipo=try c.decode(String.self,forKey:.tipo)
  ajuste_cenario=try? c.decode([ScaleFit].self,forKey:.ajuste_cenario)
  fator_apoio=try? c.decode([Double].self,forKey:.fator_apoio)
  fixo=try? c.decode([Fixed].self,forKey:.fixo)
  R=try? c.decode([M].self,forKey:.R);t=try? c.decode(M.self,forKey:.t)
  vertices=try? c.decode(M.self,forKey:.vertices);inicio=try? c.decode(Int.self,forKey:.inicio)
  estado=try? c.decode([String].self,forKey:.estado);erro_px=try? c.decode([Double?].self,forKey:.erro_px)
  pontos=try? c.decode(M.self,forKey:.pontos);centro=try? c.decode(M.self,forKey:.centro)
  pontos_vivos=try? c.decode([M].self,forKey:.pontos_vivos);visivel=try? c.decode([[Int]].self,forKey:.visivel)
  if let g=guide,g.valid,tipo=="objeto",pontos_vivos==nil,
     (g.R ?? R)?.count==estado?.count,(g.t ?? t)?.count==estado?.count{geometria=g}else{geometria=nil}
  if tipo=="ponto",let values=try? c.decode([[Double?]?].self,forKey:.pontos3d){
   pontos3d=values.map{sample in
    guard let row=sample,row.count==3,row.allSatisfy({$0?.isFinite==true}) else{return []}
    return [row.compactMap{$0}]
   }
  }else if let single=try? c.decode(M.self,forKey:.pontos3d){pontos3d=single.map{[$0]}}else{pontos3d=try? c.decode([M].self,forKey:.pontos3d)}
 }
 func isForecast(_ i:Int)->Bool{
  let j=i-(inicio ?? 0)
  if validacao?.previsoes?.contains(i)==true || geometria?.quadros_interpolados?.contains(i)==true{return true}
  guard let states=estado,states.indices.contains(j) else{return false}
  if states[j]=="estimada"{return true}
  guard states[j]=="ausente" else{return false}
  return continuidade?.contains(where:{$0.quadro==i})==true
    || geometria?.continuidade?.contains(where:{$0.quadro==i})==true
    || geometria?.apoio_mao?.contains(where:{$0.quadro==i})==true
    || geometria?.fixos?.contains(where:{$0.quadros_fora?.contains(i)==true})==true
 }
 func unconfirmed(_ i:Int)->Bool{
  let j=i-(inicio ?? 0)
  return tipo=="ponto" && estado?.indices.contains(j)==true && estado?[j]=="estimada"
 }
 func local(_ i:Int)->[V]{
  if geometria?.sem_suporte?.contains(i)==true{return []}
  if unconfirmed(i){return []}
  let j=i-(inicio ?? 0)
  guard j>=0,let states=estado,states.indices.contains(j),
        !["ausente","incerta","incerto","perdida","perdido"].contains(states[j]) else{return []}
  if let guide=geometria,let r=guide.R ?? R,let u=guide.t ?? t,r.indices.contains(j),u.indices.contains(j){
   let offset=vec(u[j])
   return guide.vertices.map{mul(r[j],vec($0))+offset}
  }
  if let p=pontos3d,p.indices.contains(j){return p[j].map(vec)}
  if let p=pontos_vivos,p.indices.contains(j){return p[j].enumerated().compactMap{ k,v in
   if let mask=visivel,mask.indices.contains(j),mask[j].indices.contains(k),mask[j][k]==0{return nil}
   return vec(v)
  }}
  if tipo=="objeto",let r=R,let u=t,let model=pontos,!model.isEmpty,r.indices.contains(j),u.indices.contains(j){
   return model.map{mul(r[j],vec($0))+vec(u[j])}
  }
  if let p=centro,p.indices.contains(j){return [vec(p[j])]}
  if let r=R,let u=t,r.indices.contains(j),u.indices.contains(j){return (vertices ?? pontos ?? []).map{mul(r[j],vec($0))+vec(u[j])}}
  return []
 }
}
struct Plane:Decodable {let tomada:Int,area:String,vertices:M}
struct World:Decodable {let alinhamento:[Align]?;let planos_origem:[Plane]?;let origem_camera:M,rotacao_camera:[M],focal_px:[Double],tomada:[Int]}
// Dados de edição, sem caminhos executáveis nem listas de argumentos importadas.
struct TrackingOptions:Codable,Equatable {
 var profile="auto",recovery="auto",unit="auto",focal="",flexible=""
 var solids=true,deformable=true,share=true,maps=true
 var usesMap=false
 // Trim and validate values again when reopening a saved result. Never read
 // a path or a command line from a tracking JSON.
 static func labels(_ text:String)->[String]?{
  guard text.utf8.count<=4096 else{return nil}
  let rows=text.split(separator:",").map{$0.trimmingCharacters(in:.whitespaces)}.filter{!$0.isEmpty}
  guard rows.count<=20,rows.allSatisfy({$0.range(of:#"^[\p{L}\p{N}_][\p{L}\p{N}_ '\-]{0,59}$"#,options:.regularExpression) != nil && !$0.contains("\n")}) else{return nil}
  return rows
 }
 func arguments(_ text:String)->[String]?{
  guard ["auto","product","sports","organic","street","manual"].contains(profile),
        ["auto","dense","off"].contains(recovery),["auto","mm","px"].contains(unit),
        let names=Self.labels(text),let flexibleNames=Self.labels(deformable ? flexible:""),
        names.count+flexibleNames.count<=20 else{return nil}
  var args=[String]()
  if profile != "manual"{args+=["--automatico","--perfil",profile]}
  if !names.isEmpty{args+=["--nomes"]+names}
  for name in flexibleNames{args+=["--flexivel",name]}
  if unit != "auto"{
   guard let f=Double(focal.trimmingCharacters(in:.whitespaces).replacingOccurrences(of:",",with:".")),
         f.isFinite,(unit=="mm" ? 4...1200:1...1000000).contains(f) else{return nil}
   args+=[unit=="mm" ? "--focal-mm":"--focal", String(f)]
  }
  args+=["--recuperacao",recovery]
  if !solids{args.append("--sem-solidos")}
  if !deformable{args.append("--sem-deformaveis")}
  if !share{args.append("--sem-apoios")}
  if !maps{args.append("--sem-mapas")}
  return args
 }
}
struct TrackingControls:View {
 @ObservedObject var s:Studio
 var body:some View{
  VStack(alignment:.leading,spacing:9){
   Picker(ui("Busca","Detection"),selection:$s.tracking.profile){
    Text(ui("Automática","Automatic")).tag("auto")
    Text(ui("Produtos","Products")).tag("product")
    Text(ui("Esporte","Sports")).tag("sports")
    Text(ui("Tecidos e animais","Fabric and animals")).tag("organic")
    Text(ui("Rua e veículos","Street and vehicles")).tag("street")
    Text(ui("Só os selecionados","Selected only")).tag("manual")
   }
   Picker(ui("Após perda","Recovery"),selection:$s.tracking.recovery){
    Text(ui("Automático","Automatic")).tag("auto")
    Text(ui("Fluxo denso","Dense flow")).tag("dense")
    Text(ui("Só clássico","Classic only")).tag("off")
   }
   Picker(ui("Focal","Focal length"),selection:$s.tracking.unit){
    Text(ui("Automática","Automatic")).tag("auto")
    Text(ui("mm equivalentes","Equivalent mm")).tag("mm")
    Text(ui("Pixels","Pixels")).tag("px")
   }
   if s.tracking.unit != "auto"{
    TextField(s.tracking.unit=="mm" ? "4 – 1200 mm":"1 – 1 000 000 px",text:$s.tracking.focal).textFieldStyle(.roundedBorder)
    if s.tracking.unit=="mm"{Text(ui("Equivalente a 36 mm no lado maior do vídeo.","Equivalent on a 36 mm long image edge.")).font(.caption).foregroundColor(.secondary)}
   }
   Toggle(ui("Malhas rígidas estimadas","Estimated rigid meshes"),isOn:$s.tracking.solids)
   Toggle(ui("Rastrear deformações","Track deformations"),isOn:$s.tracking.deformable)
   if s.tracking.deformable{
    TextField(ui("Flexíveis extras, ex. tecido","Extra flexible targets, e.g. fabric"),text:$s.tracking.flexible).textFieldStyle(.roundedBorder)
   }
   Toggle(ui("Compartilhar apoios entre alvos","Share anchors across targets"),isOn:$s.tracking.share)
   Toggle(ui("Unir mapas compatíveis","Align compatible maps"),isOn:$s.tracking.maps)
   if s.tracking.maps{
    HStack{
     Button(ui("Outra câmera…","Other camera…")){
      let panel=NSOpenPanel();panel.allowedContentTypes=[.json];panel.allowsMultipleSelection=false;panel.canChooseDirectories=false
      if panel.runModal() == .OK,let url=panel.url{s.selectReference(url)}
     }
     if let source=s.mapReference{
      Text(source.lastPathComponent).lineLimit(1).truncationMode(.middle).font(.caption)
      Button{ s.selectReference(nil) }label:{Image(systemName:"xmark.circle")}.buttonStyle(.plain).help(ui("Retirar referência","Remove reference"))
     }
    }
    if s.tracking.usesMap && s.mapReference==nil{
     Text(ui("Para refazer o cálculo, selecione o mesmo mapa ou retire a referência.","To recompute, reselect the same map or remove the reference.")).font(.caption).foregroundColor(.orange)
     Button(ui("Retirar referência","Remove reference")){s.selectReference(nil)}
    }
    Text(ui("Só une cenários confirmados em outra vista. Se quiser, escolha um JSON de outra câmera.","Checks another view before merging. You can also select another camera’s tracking JSON.")).font(.caption).foregroundColor(.secondary).fixedSize(horizontal:false,vertical:true)
   }
  }
 }
}
struct SessionRecipe:Codable {
 let tracking:TrackingOptions?
 var mapDigest:String?
 var effective:TrackingOptions{
  let legacy=names.isEmpty && !face && !hands && !body && boxes.isEmpty && pins.isEmpty && deep
  return tracking ?? TrackingOptions(profile:legacy ? "auto":"manual")
 }
 func matches(_ old:SessionRecipe)->Bool{
  guard boxes==old.boxes,pins==old.pins,people==old.people,quality==old.quality,names==old.names,
        face==old.face,hands==old.hands,body==old.body,deep==old.deep,(!deep || fine==old.fine),
        cycle==old.cycle,effective.arguments(names)==old.effective.arguments(old.names),
        effective.usesMap==old.effective.usesMap else{return false}
  return !effective.usesMap || mapDigest==old.mapDigest
 }
 struct Box:Codable,Equatable {let frame:Int,rect:CGRect}
 struct Pin:Codable,Equatable {let frame:Int,position:CGPoint}
 let video:String,people:Int,quality:String,names:String
 let face:Bool,hands:Bool,body:Bool,deep:Bool,fine:Bool,cycle:Bool
 let boxes:[Box],pins:[Pin]
 var floor:String
 init(_ s:Studio,_ digest:String){
  var options=s.tracking
  options.usesMap=options.maps && (options.usesMap || s.mapReference != nil)
  mapDigest=options.usesMap ? s.referenceSignature:nil
  tracking=options
  video=digest;people=s.people;quality=s.quality;names=s.names
  face=s.face;hands=s.hands;body=s.body;deep=s.deep;fine=s.fineDepth;cycle=s.autoCycle
  boxes=s.rects.map{Box(frame:$0.0,rect:$0.1)};pins=s.dots.map{Pin(frame:$0.0,position:$0.1)}
  floor=s.floor
 }
 func apply(_ s:Studio){
  s.tracking=effective
  s.referenceSignature=mapDigest
  s.people=people;s.quality=quality;s.names=names;s.face=face;s.hands=hands;s.body=body
  s.deep=deep;s.fineDepth=fine;s.autoCycle=cycle
  s.clearMarks();s.boxes=boxes.map{($0.frame,$0.rect)};s.pins=pins.map{($0.frame,$0.position)}
 }
 func valid(_ d:SceneData)->Bool{
  let bounds=CGRect(x:0,y:0,width:d.tamanho[0],height:d.tamanho[1])
  return (1...6).contains(people) && ["leve","padrao","maxima"].contains(quality)
    && names.utf8.count<=4096 && boxes.count+pins.count<=1024
    && (tracking==nil || tracking?.arguments(names) != nil)
    && boxes.allSatisfy{(0..<d.quadros).contains($0.frame) && !$0.rect.isEmpty && bounds.insetBy(dx:-0.01,dy:-0.01).contains($0.rect)}
    && pins.allSatisfy{(0..<d.quadros).contains($0.frame) && bounds.insetBy(dx:-0.01,dy:-0.01).contains($0.position)}
 }
 // Assinatura curta para evitar abrir o resultado sobre outro vídeo de mesmo tamanho.
 static func digest(_ file:URL)throws->String{
  let f=try FileHandle(forReadingFrom:file);defer{try? f.close()}
  let n=try f.seekToEnd(),chunk=min(n,65536)
  var h=SHA256();h.update(data:Data(String(n).utf8))
  for pos in [0,(n-chunk)/2,n-chunk]{
   try f.seek(toOffset:pos)
   guard let bytes=try f.read(upToCount:Int(chunk)),bytes.count==Int(chunk) else{throw CocoaError(.fileReadCorruptFile)}
   h.update(data:bytes)
  }
  return Data(h.finalize()).base64EncodedString()
 }
 func write(_ file:URL)throws{
  // O motor acabou de criar este arquivo exclusivo. Preserve o texto dos números.
  let original=try Data(contentsOf:file)
  guard original.first==123,original.last(where:{![9,10,13,32].contains($0)})==125 else{throw CocoaError(.fileReadCorruptFile)}
  var data=Data("{\"studio\":".utf8)
  data.append(try JSONEncoder().encode(self));data.append(44);data.append(original.dropFirst())
  try data.write(to:file,options:.atomic)
 }
}
struct SceneData:Decodable {
 struct Timing:Decodable {let segundos:[Double]}
 let tempo:Timing?
 func time(_ i:Int)->Double {
  if let t=tempo?.segundos,t.count==quadros,t.indices.contains(i){return t[i]}
  return Double(primeiro_quadro+i)/fps
 }
 func index(at t:Double)->Int {
  guard let times=tempo?.segundos,times.count==quadros else{return Int((t*fps).rounded())-primeiro_quadro}
  var l=0,h=quadros-1
  while l<h{let m=(l+h)/2;if (times[m]+times[m+1])/2<t{l=m+1}else{h=m}}
  return l
 }
 let studio:SessionRecipe?
 let alvos:[Target]?;let areas:[String:Area],mundo:World,quadros:Int,fps:Double,tamanho:[Double],focal_px:Double,primeiro_quadro:Int,avisos:[String]
 static func read(_ url:URL)throws->Self{
  let d=try JSONDecoder().decode(Self.self,from:Data(contentsOf:url))
  let n=d.quadros
  if let t=d.tempo?.segundos{guard t.count==n,t.allSatisfy({$0.isFinite && $0>=0}),zip(t,t.dropFirst()).allSatisfy({$0.0<=$0.1}) else{throw CocoaError(.fileReadCorruptFile)}}
  guard n>0,d.primeiro_quadro>=0,d.primeiro_quadro<Int.max-n,d.fps>0,d.fps<=1000,d.tamanho.count==2,d.tamanho.allSatisfy({$0>0}),d.focal_px>0,d.mundo.origem_camera.count==n,d.mundo.rotacao_camera.count==n,d.mundo.focal_px.count==n,d.mundo.tomada.count==n else{throw CocoaError(.fileReadCorruptFile)}
  guard d.areas.values.allSatisfy({(0...n).contains($0.inicio ?? 0)}),
        d.mundo.focal_px.allSatisfy({$0>0}),d.mundo.origem_camera.allSatisfy({$0.count==3}),
        d.mundo.rotacao_camera.allSatisfy({$0.count==3 && $0.allSatisfy{$0.count==3}}) else{throw CocoaError(.fileReadCorruptFile)}
  return d
 }
 // A silhouette can match even with the lid and keyboard interchanged.
 func sceneAnchor(_ area:Area,_ frame:Int)->Area.LocalAnchor?{
  guard let a=area.anchor(frame) else{return nil}
  guard a.entrada_estimada != true,a.vertices.count==16 else{return a}
  let peers=(area.ancoras_locais ?? []).filter{b in
   b.entrada_estimada != true && b.vertices.count==16 && b.inicio<quadros && b.fim<=quadros && mundo.tomada[b.inicio]==mundo.tomada[frame]
  }
  guard peers.count>=2 else{return a}
  func direction(_ b:Area.LocalAnchor,_ k:Int)->V{
   let v=vec(b.vertices[k])-vec(b.vertices[3])
   return v/max(1e-9,sqrt(v.x*v.x+v.y*v.y+v.z*v.z))
  }
  func agrees(_ b:Area.LocalAnchor)->Bool{
   for k in [0,11]{
    let u=direction(a,k),v=direction(b,k)
    if u.x*v.x+u.y*v.y+u.z*v.z<0.65{return false}
   }
   return true
  }
  // Require independent support and keep the original per-frame fit on ties.
  let votes=peers.filter(agrees).count
  return votes>=2 && votes*2>=peers.count ? a:nil
 }
 func world(_ p:V,_ i:Int)->V{
  mul(mundo.rotacao_camera[i],V(p.x,p.y,p.z*mundo.focal_px[i]/focal_px))+vec(mundo.origem_camera[i])
 }
 func ground(_ i:Int)->Align?{mundo.alinhamento?.first{$0.tomada==mundo.tomada[i]}}
 func kind(_ a:Area,_ i:Int)->String?{
  guard let row=a.fixo?.first(where:{$0.tomada==mundo.tomada[i]}) else{return nil}
  return i >= (row.movel_desde ?? Int.max) ? "movel":row.estado
 }
 // Preso ao cenário: uma posição única no mundo durante toda a tomada.
 func placed(_ a:Area,_ i:Int,retainOffscreen:Bool=false)->[V]{
  if let lock=sceneAnchor(a,i){return lock.points(i,orbit:retainOffscreen)}
  let live=a.local(i)
  let index=i-(a.inicio ?? 0)
  if live.isEmpty,retainOffscreen,let state=a.estado,state.indices.contains(index),state[index]=="ausente",
     let row=a.continuidade?.first(where:{$0.quadro==i}),a.tipo=="ponto" || a.tipo=="superficie"{
   let factor=a.ajuste_cenario?.first{$0.tomada==mundo.tomada[i] && $0.aplicado}?.fator ?? 1
   let support=a.fator_apoio?.indices.contains(index)==true ? a.fator_apoio![index]:1
   let local=a.tipo=="ponto" ? [vec(row.t)]:(a.vertices ?? []).map{mul(row.R,vec($0))+vec(row.t)}
   return local.map{world($0*(factor*support),i)}
  }
  if live.isEmpty,retainOffscreen,let state=a.estado,state.indices.contains(index),state[index]=="ausente",let guide=a.geometria{
   if kind(a,i)=="fixo",let locked=guide.fixos?.first(where:{$0.tomada==mundo.tomada[i]}){
    return locked.vertices.map(vec)
   }
   if kind(a,i) != "fixo",let grip=guide.apoio_mao?.first(where:{$0.quadro==i}) ?? guide.continuidade?.first(where:{$0.quadro==i}){
    let fit=a.ajuste_cenario?.first{$0.tomada==mundo.tomada[i] && $0.aplicado}?.fator ?? 1
    let contact=a.fator_apoio?.indices.contains(index)==true ? a.fator_apoio![index]:1
    return guide.vertices.map{world((mul(grip.R,vec($0))+vec(grip.t))*(fit*contact),i)}
   }
  }
  if !live.isEmpty,kind(a,i)=="fixo"{
   if let locked=a.geometria?.fixos?.first(where:{$0.tomada==mundo.tomada[i]}){return locked.vertices.map(vec)}
   if let v=a.fixo?.first(where:{$0.tomada==mundo.tomada[i] && $0.estado=="fixo"})?.vertices,!v.isEmpty{return v.map(vec)}
  }
  let factor=a.ajuste_cenario?.first{$0.tomada==mundo.tomada[i] && $0.aplicado}?.fator ?? 1
  let j=i-(a.inicio ?? 0)
  let foot=a.fator_apoio?.indices.contains(j)==true ? a.fator_apoio![j]:1
  if a.geometria?.sem_suporte != nil || a.geometria?.plano_estimado?.contains(i)==true {
   return live.map{mul(mundo.rotacao_camera[i],$0*(factor*foot))+vec(mundo.origem_camera[i])}
  }
  return live.map{world($0*(factor*foot*a.previewScale(j)),i)}
 }
 func guideFocus(_ i:Int,_ id:String)->(V,Double)?{
  guard let area=areas[id],area.geometria != nil else{return nil}
  let points=placed(area,i,retainOffscreen:true)
  guard points.count>=3 else{return nil}
  let center=points.reduce(V.zero,+)/Double(points.count)
  let radius=points.map{simd_length($0-center)}.max() ?? 0
  return radius>1e-6 ? (center,5.2*radius):nil
 }
 func project(_ p:V,_ i:Int)->CGPoint?{
  let r=mundo.rotacao_camera[i],v=p-vec(mundo.origem_camera[i])
  guard r.count==3,r.allSatisfy({$0.count==3}) else{return nil}
  let q=vec(r[0])*v.x+vec(r[1])*v.y+vec(r[2])*v.z
  guard q.z>0.0001 else{return nil}
  return CGPoint(x:0.5+q.x/q.z*mundo.focal_px[i]/tamanho[0],y:0.5+q.y/q.z*mundo.focal_px[i]/tamanho[1])
 }
}
import simd
let mint = Color(red:0.29,green:0.91,blue:0.79)
final class PlayerView:NSView {
 let video=AVPlayerLayer()
 override init(frame:NSRect){super.init(frame:frame);wantsLayer=true;layer=video;video.videoGravity = .resize}
 required init?(coder:NSCoder){fatalError()}
}
struct Movie:NSViewRepresentable {
 let player:AVPlayer
 func makeNSView(context:Context)->PlayerView{let v=PlayerView(frame:.zero);v.video.player=player;return v}
 func updateNSView(_ v:PlayerView,context:Context){}
}
struct BodyMesh {
 let vertices:[Float], triangles:[Int32], frames:[Int:Int]
 init?(_ url:URL){
  guard let raw=try? Data(contentsOf:url,options:.mappedIfSafe) else{return nil}
  // Stored NumPy arrays written by capture_body (C order, little endian).
  func array<T>(_ name:String,_ type:T.Type,_ format:String,_ count:Int)->[T]?{
   let marker=Data((name+".npy").utf8)
   guard let start=raw.range(of:marker)?.upperBound, start+256<raw.count,
    let h=raw.range(of:Data([147,78,85,77,80,89,1,0]),in:start..<(start+100))?.upperBound else{return nil}
   let end=h+2+Int(raw[h])+256*Int(raw[h+1])
   guard end<=raw.count,count<=((raw.count-end)/4),let desc=String(data:raw[h+2..<end],encoding:.ascii),desc.contains(format),desc.contains("False") else{return nil}
   return raw.subdata(in:end..<(end+count*4)).withUnsafeBytes{Array($0.bindMemory(to:T.self))}
  }
  guard let pos=raw.range(of:Data("linhas.npy".utf8))?.upperBound,pos+256<raw.count,
    let text=String(data:raw[pos..<pos+256],encoding:.isoLatin1) ?? Optional(String(decoding:raw[pos..<pos+256],as:UTF8.self)),
    let prefix=text.range(of:"'shape': ("),let n=Int(text[prefix.upperBound...].prefix(while:{$0.isNumber})),n>0,n<=raw.count/(18439*3*4),
    let rows=array("linhas",Float.self,"<f4",n*6),let v=array("malha",Float.self,"<f4",n*18439*3),let t=array("faces",Int32.self,"<i4",36874*3),
    t.allSatisfy({$0>=0 && $0<18439}),v.allSatisfy({$0.isFinite}) else{return nil}
  var lookup=[Int:Int]()
  for i in 0..<n{guard let f=Int(exactly:rows[i*6]) else{return nil};lookup[f]=i}
  frames=lookup;vertices=v;triangles=t
 }
}

final class Studio:ObservableObject {
 @Published var tracking=TrackingOptions()
 @Published var mapReference:URL?
 var referenceSignature:String?
 static func mapHash(_ url:URL)throws->String{
  let values=try url.resourceValues(forKeys:[.isRegularFileKey,.isSymbolicLinkKey,.fileSizeKey])
  guard url.pathExtension.lowercased()=="json",values.isRegularFile==true,values.isSymbolicLink != true,
        (1...134217728).contains(values.fileSize ?? 0) else{throw CocoaError(.fileReadCorruptFile)}
  let bytes=try Data(contentsOf:url,options:.mappedIfSafe)
  return Data(SHA256.hash(data:bytes)).base64EncodedString()
 }
 func selectReference(_ url:URL?){
  do{
   let digest=try url.map{try Self.mapHash($0)}
   saveEdit(ui("Referência de câmera","Camera reference"))
   referenceSignature=digest;mapReference=url;tracking.usesMap=url != nil
  }catch{status=ui("Escolha um JSON de tracking válido com até 128 MB.","Choose a valid tracking JSON up to 128 MB.")}
 }
 var mesh:BodyMesh?
 @Published var showMesh=true
 @Published var still:NSImage?
 @Published var strip=[Int:NSImage]()   // miniaturas do vídeo inteiro, na régua do trecho
 @Published var trimming=false           // arrastando a régua: o vídeo mostra a ponta, sem as guias
 let player=AVPlayer()
 @Published var data:SceneData?; @Published var file=URL(fileURLWithPath:"/dev/null"); @Published var output:URL? {didSet{mesh=output.flatMap{url in data?.areas["Corpo"]?.mhr.flatMap{BodyMesh(url.deletingLastPathComponent().appendingPathComponent(($0.arquivo as NSString).lastPathComponent))}};reloadSplats()}}; @Published var frame=0; @Published var frames=150; @Published var fps=30.0; @Published var start=0.0; @Published var total=5.0; @Published var ratio=16.0/9
 @Published var exporting=false
 @Published var busy=false; @Published var status=""; @Published var playing=false; @Published var orbit=false; @Published var people=1; @Published var names=""; @Published var quality="leve"; @Published var seconds=5.0
 @Published var face=false; @Published var hands=false; @Published var body=false; @Published var autoCycle=false; @Published var fineDepth=false; @Published var deep=true; @Published var mark: CGRect?; @Published var point:CGPoint?; @Published var tool=0; @Published var cloud=true; @Published var surfaces=true; @Published var actors=true; @Published var showPredictions=true
 @Published var selected=Set<String>()
 @Published var boxes=[(Int,CGRect)]()
 @Published var pins=[(Int,CGPoint)]()
 // Alvos pedidos ao motor. "edited" = a lista mudou e ainda não foi medida.
 @Published var wishes=[Wish](); @Published var edited=false; @Published var candidates=[String](); @Published var who=""; @Published var side=""; @Published var joint=""; @Published var link = -1
 @Published var floor="auto"; @Published var aligned=true
 @Published var motion=[String:String]()
 var base:SessionRecipe?
 var marksChanged:Bool{
  guard let base else{return false}
  let now=SessionRecipe(self,"")
  return !now.matches(base)
 }
 // Arquivos antigos não registravam o retângulo original. Oferece o contorno
 // medido como ponto de partida explícito e reversível, sem substituir o arquivo.
 func recoverLegacy(){
  guard let d=data,base==nil,rects.isEmpty,dots.isEmpty,!busy else{return}
  let bounds=CGRect(x:0,y:0,width:d.tamanho[0],height:d.tamanho[1])
  var r=[(Int,CGRect)](),p=[(Int,CGPoint)]()
  for id in d.areas.keys.sorted(by:{$0.localizedStandardCompare($1) == .orderedAscending}){
   guard let a=d.areas[id],["superficie","ponto"].contains(a.tipo) else{continue}
   let wanted=a.tipo=="ponto" ? "marcada":"medida"
   guard let j=a.estado?.firstIndex(of:wanted) else{continue}
   let f=(a.inicio ?? 0)+j
   guard (0..<d.quadros).contains(f) else{continue}
   let guideFocal=(a.geometria?.sem_suporte != nil || a.geometria?.plano_estimado?.contains(f)==true) ? d.mundo.focal_px[f]:d.focal_px
   let points=a.local(f).filter{$0.z>0.0001}.map{CGPoint(x:$0.x/$0.z*guideFocal+bounds.midX,y:$0.y/$0.z*guideFocal+bounds.midY)}
   if a.tipo=="ponto",let q=points.first,bounds.contains(q){p.append((f,q))}
   if a.tipo=="superficie",points.count==4{
    var box=CGRect.null
    for q in points{box=box.union(CGRect(origin:q,size:.zero))}
    box=box.intersection(bounds)
    if box.width>6 && box.height>6{r.append((f,box))}
   }
  }
  guard !r.isEmpty || !p.isEmpty else{status=ui("Não encontrei marcas medidas. Marque o trecho e rastreie novamente.", "No measured marks found. Mark the range and track again.");return}
  saveEdit(ui("Recuperar marcas", "Recover marks"));boxes=r;pins=p;tool=1;pause();seek(r.first?.0 ?? p.first?.0 ?? 0)
  status=ui("Marcas aproximadas. Confira as posições e as opções antes de rastrear novamente.", "Approximate marks. Check their positions and the settings before tracking again.")
 }
 var bodyLike:String?{data?.areas[who].map(\.tipo).flatMap{["corpo","mao"].contains($0) ? $0:nil}}
 var wishReady:Bool{
  guard data?.areas[who] != nil else{return false}
  return !(bodyLike=="corpo" && !joint.isEmpty && joint != "nariz" && side.isEmpty) && !(bodyLike=="corpo" && joint.isEmpty && !side.isEmpty)
 }
 func addWish(){
  guard wishReady else{return}
  let part=bodyLike != nil
  let w=Wish(id:who,lado:part && !side.isEmpty && joint != "nariz" ? side:nil,articulacao:part && !joint.isEmpty ? joint:nil,interage_com:wishes.indices.contains(link) ? link:nil)
  saveEdit(ui("Adicionar alvo", "Add target"));wishes.append(w);edited=true;link = -1
 }
 func dropWish(_ i:Int){
  guard wishes.indices.contains(i) else{return}
  saveEdit(ui("Remover alvo", "Remove target"));wishes.remove(at:i);edited=true;link = -1
  for j in wishes.indices{if let k=wishes[j].interage_com{wishes[j].interage_com=k==i ? nil:k>i ? k-1:k}}
 }
 func target(_ i:Int)->Target?{edited || data?.alvos?.indices.contains(i) != true ? nil:data?.alvos?[i]}
 func choose(_ id:String){candidates=[];who=id;side="";joint="";selected=[id];status=ui("Alvo escolhido: ", "Selected target: ")+id}
 // Histórico isolado. O editor de texto mantém seu próprio desfazer.
 let undo:UndoManager? = {
  let m=UndoManager();m.groupsByEvent=false;m.levelsOfUndo=24;return m
 }()
 @Published var undoAvailable=false
 @Published var step=0
 var stageTotal=4
 var stagePrefix:String{
  ui("Etapa \(max(1,step)) de \(stageTotal) · ","Step \(max(1,step)) of \(stageTotal) · ")
 }
 var draggingStart=false{didSet{if !draggingStart{dragSource=nil}}}
 var dragSource:(Double,[(Int,CGRect)],[(Int,CGPoint)])?
 var rects:[(Int,CGRect)]{boxes + (mark.map{[(markFrame,$0)]} ?? [])}
 var dots:[(Int,CGPoint)]{pins + (point.map{[(pointFrame,$0)]} ?? [])}
 func saveEdit(_ title:String){
  guard let manager=undo else{return}
  let settings=SessionRecipe(self,""),oldFile=file,oldTotal=total,oldWidth=width,oldRatio=ratio
  let oldData=data,url=output,args=base,sel=selected,oldFloor=floor,oldFrame=frame,oldMotion=motion,oldMap=mapReference
  let t=start,length=seconds,n=frames,rate=fps,requests=wishes,changed=edited
  let person=who,part=joint,lateral=side,other=link,choices=candidates
  let r=boxes,p=pins,m=mark,q=point,i=markFrame,j=pointFrame,mode=tool
  let manual = !manager.isUndoing && !manager.isRedoing
  if manual{manager.beginUndoGrouping()}
  defer{if manual{manager.endUndoGrouping()}}
  manager.registerUndo(withTarget:self){[weak manager] s in
   guard let manager else{return}
   guard !s.busy else{return}
   s.saveEdit(title);s.pause()
   if s.file != oldFile{
    s.file=oldFile;s.total=oldTotal;s.width=oldWidth;s.ratio=oldRatio
    s.player.replaceCurrentItem(with:AVPlayerItem(url:oldFile));s.shots()
   }
   settings.apply(s);s.mapReference=oldMap
   s.start=t;s.seconds=length;s.frames=n;s.fps=rate;s.data=oldData;s.output=url;s.base=args
   s.motion=oldMotion;s.selected=sel;s.floor=oldFloor;s.wishes=requests;s.edited=changed;s.who=person
   s.joint=part;s.side=lateral;s.link=other;s.candidates=choices
   s.boxes=r;s.pins=p;s.mark=m;s.point=q;s.markFrame=i;s.pointFrame=j;s.tool=mode
   s.seek(oldFrame);s.status=manager.isRedoing ? ui("Alteração refeita.", "Change redone."):ui("Alteração desfeita.", "Change undone.")
   DispatchQueue.main.async{s.undoAvailable=manager.canUndo}
  }
  manager.setActionName(title);undoAvailable=true
 }
 static let shots=12
 var length:Int{max(first+frames,1,Int((total*fps).rounded()))}
 var first:Int{data?.primeiro_quadro ?? Int((start*fps).rounded())}
 func shots(){
  strip=[:]
  let url=file,g=AVAssetImageGenerator(asset:AVURLAsset(url:url))
  g.appliesPreferredTrackTransform=true;g.maximumSize=CGSize(width:200,height:120)
  let times=(0..<Self.shots).map{NSValue(time:CMTime(seconds:total*(Double($0)+0.5)/Double(Self.shots),preferredTimescale:600))}
  g.generateCGImagesAsynchronously(forTimes:times){ [weak self] at,image,_,_,_ in
   guard let image,let i=times.firstIndex(where:{$0.timeValue==at}) else{return}
   DispatchQueue.main.async{if let s=self,s.file==url{s.strip[i]=NSImage(cgImage:image,size:.zero)}}
  }
 }
 /// Mostra um quadro do vídeo inteiro, mesmo fora do trecho.
 func peek(_ f:Int){player.seek(to:CMTime(seconds:Double(max(0,min(length-1,f)))/fps,preferredTimescale:60000),toleranceBefore:.zero,toleranceAfter:.zero)}
 /// a = primeiro quadro, b = depois do último.
 func setRange(_ a:Int,_ b:Int,showEnd:Bool=false){
  guard !busy,a != first || b-a != frames else{return}
  changeRange(Double(a)/fps,Double(b-a)/fps)
  if showEnd{seek(frames-1)}
 }
 func changeRange(_ t:Double,_ duration:Double){
  guard !busy,t != start || duration != seconds else{return}
  if dragSource==nil{
   saveEdit(ui("Alterar trecho", "Change range"))
   if draggingStart{dragSource=(start,rects,dots)}
  }
  let (origin,r,p)=dragSource ?? (start,rects,dots)
  let shift=Int(((origin-t)*fps).rounded())
  start=t;seconds=duration;reset()
  boxes=r.map{($0.0+shift,$0.1)}.filter{(0..<frames).contains($0.0)}
  pins=p.map{($0.0+shift,$0.1)}.filter{(0..<frames).contains($0.0)}
  status=ui("Trecho alterado. Rastreie de novo ou use ⌘Z para recuperar o trecho anterior.", "Range changed. Track again or press ⌘Z to restore the previous range.")
 }
 func removeMark(_ area:Bool,_ index:Int){
  guard !busy,(area ? rects.count:dots.count)>index,index>=0 else{return}
  saveEdit(ui("Remover marca", "Remove mark"))
  if area{boxes=rects;mark=nil;boxes.remove(at:index)}
  else{pins=dots;point=nil;pins.remove(at:index)}
 }
 func clearMarks(){boxes=[];pins=[];mark=nil;point=nil}
 func toggleID(_ id:String){
  if !selected.insert(id).inserted{selected.remove(id)}
 }
 func hitsAt(_ pos:CGPoint,_ size:CGSize)->[String]{
  guard let d=data,size.width>0,size.height>0 else{return []}
  var hits=[(String,Double)]()
  for (id,a) in d.areas where a.tipo != "camera" && a.tipo != "cenario"{
   let q=d.placed(a,frame).compactMap{d.project($0,frame)}
   let distances=q.map{hypot($0.x*size.width-pos.x,$0.y*size.height-pos.y)}
   if let dist=distances.min(),dist<=18{hits.append((id,dist))}
  }
  hits.sort{$0.1<$1.1}
  if hits.isEmpty{   // fora dos pontos: vale a caixa do objeto ou o contorno do alvo neste quadro
   let x=pos.x/size.width*d.tamanho[0],y=pos.y/size.height*d.tamanho[1]
   for (id,a) in d.areas where a.tipo != "camera" && a.tipo != "cenario"{
    if let b=a.caixas?.first(where:{$0.count==5 && $0[0]==Double(frame)}),x>=b[1],y>=b[2],x<=b[3],y<=b[4]{hits.append((id,0));continue}
    let q=d.placed(a,frame).compactMap{d.project($0,frame)}
    guard q.count>1,let l=q.map(\.x).min(),let r=q.map(\.x).max(),let t=q.map(\.y).min(),let u=q.map(\.y).max() else{continue}
    if x/d.tamanho[0]>=l,x/d.tamanho[0]<=r,y/d.tamanho[1]>=t,y/d.tamanho[1]<=u{hits.append((id,0))}
   }
  }
  guard let first=hits.first else{return []}
  return hits.filter{$0.1-first.1<4}.map(\.0).sorted()
 }
 func pick(_ pos:CGPoint,_ size:CGSize){
  pause();candidates=[]
  let close=hitsAt(pos,size)
  guard let id=close.first else{status=ui("Nenhum alvo aqui. Clique sobre uma marca ou escolha na lista.", "No target here. Click a mark or choose from the list.");return}
  if close.count>1{candidates=close;status=ui("Mais de um alvo nesse ponto. Escolha qual deles ao lado.", "Multiple targets here. Choose one in the sidebar.");return}
  if !selected.contains(id){who=id;side="";joint=""}
  toggleID(id);status=selected.isEmpty ? ui("Todos os alvos visíveis", "All targets visible"):ui("Seleção visual: ", "Selection: ")+selected.sorted().joined(separator:", ")
 }
 var job:Process?,observer:Any?,markFrame=0,pointFrame=0
 var restoring=false,saver:Any?
 init(restoring:Bool=false){
  player.isMuted=true
  defer{
   if restoring{
    self.restoring=true
    saver=objectWillChange.debounce(for:.seconds(1),scheduler:RunLoop.main).sink{[weak self] _ in self?.remember()}
   }
  }
  observer=player.addPeriodicTimeObserver(forInterval:CMTime(value:1,timescale:60),queue:.main){[weak self] t in
   guard let s=self,s.playing,t.seconds.isFinite else{return}
   let f=s.data?.index(at:t.seconds) ?? Int(((t.seconds-s.start)*s.fps).rounded())
   if f>=s.frames-1{s.pause();s.seek(s.frames-1)}else if f>=0 && f != s.frame{s.frame=f}
  }
  let args=CommandLine.arguments
  if (args.count==4 || args.count==5 || (args.count==7 && args[5]=="-base4D")) && args[1]=="-abrirResultado" {
   load(URL(fileURLWithPath:args[2]),URL(fileURLWithPath:args[3]))
   if data != nil {if args.count>=5,let n=Int(args[4]),n>=0,n<frames{seek(n)};return}
  }
  if restoring && recall(){return}
  status=ui("Abra um vídeo para começar.", "Open a video to start.")
 }
 func pause(){player.pause();playing=false}
 func seek(_ i:Int){frame=max(0,min(frames-1,i));player.seek(to:CMTime(seconds:data?.time(frame) ?? (start+Double(frame)/fps),preferredTimescale:60000),toleranceBefore:.zero,toleranceAfter:.zero)}
 func toggle(){if playing{pause()}else{if frame==frames-1{seek(0)};playing=true;player.play()}}
 func reset(){pause();motion=[:];data=nil;output=nil;clearMarks();selected=[];tool=0;orbit=false;wishes=[];edited=false;candidates=[];who="";side="";joint="";link = -1;floor="auto";base=nil;frames=max(1,Int((min(seconds,total-start)*fps).rounded()));seek(0)}
 var width=960.0
 func load(_ url:URL,_ result:URL?=nil){
  let asset=AVURLAsset(url:url)
  guard let track=asset.tracks(withMediaType:.video).first,asset.duration.seconds.isFinite,asset.duration.seconds>0 else{status=ui("Não consegui abrir o vídeo. Confira se está baixado ou escolha outro MP4 ou MOV.", "Could not open the video. Make sure it is downloaded or choose another MP4 or MOV.");return}
  // Marcas seguem a grade de pixels lida pelo motor, inclusive em vídeos anamórficos.
  var raster=track.naturalSize
  if let format=track.formatDescriptions.first{
   let dims=CMVideoFormatDescriptionGetDimensions(format as! CMVideoFormatDescription)
   if dims.width>0 && dims.height>0{raster=CGSize(width:Int(dims.width),height:Int(dims.height))}
  }
  if data != nil || !rects.isEmpty || !dots.isEmpty || !wishes.isEmpty{saveEdit(ui("Abrir vídeo", "Open video"))}
  let size=raster.applying(track.preferredTransform)
  width=abs(size.width);ratio=abs(size.width/size.height);fps=track.nominalFrameRate>0 ? Double(track.nominalFrameRate):30
  mapReference=nil;referenceSignature=nil;tracking=TrackingOptions()
  if result==nil{names="";face=false;hands=false;body=false;deep=true;automatic4D=true;light4D=false;aligned=true;actors=true;surfaces=true}
  file=url;start=0;total=asset.duration.seconds;seconds=total;player.replaceCurrentItem(with:AVPlayerItem(asset:asset));reset();shots();status=ui("Escolha o trecho e clique em Rastrear.", "Choose a range and click Track.")
  if let u=result{read(u,initial:true)}
 }
 func read(_ u:URL,initial:Bool=false){
  do{let d=try SceneData.read(u)
   guard abs(d.tamanho[0]/d.tamanho[1]-ratio)<0.02,d.time(d.quadros-1)<total+0.15 else{status=ui("Confira o vídeo e o resultado escolhido.", "Check the video and the selected result.");return}
   if let r=d.studio{
    guard r.valid(d),abs(width-d.tamanho[0])<1,(d.tempo != nil || abs(fps-d.fps)<max(0.2,d.fps*0.01)),
          (try? SessionRecipe.digest(file))==r.video else{
      status=ui("Resultado incompatível. Abra o vídeo original e escolha o resultado correspondente.", "Incompatible result. Open the original video and select its matching result.");return
    }
   }
   if !initial{saveEdit(ui("Carregar resultado", "Load result"));mapReference=nil;referenceSignature=nil;tracking.usesMap=false};pause();data=d;output=u;base=nil;candidates=[];link = -1
   motion=d.areas.compactMapValues{$0.fixo?.first{$0.forcado==true}?.estado}
   wishes=(d.alvos ?? []).map{$0.pedido ?? Wish(id:$0.id)};edited=false;floor=d.mundo.alinhamento?.compactMap(\.plano).first ?? "auto"
   if d.areas[who]==nil{who=d.areas.filter{$0.value.tipo != "camera" && $0.value.tipo != "cenario"}.keys.sorted().first ?? "";side="";joint=""}
   fps=d.fps;start=d.time(0);frames=d.quadros;seconds=min(total-start,d.time(frames-1)-start+1/fps);clearMarks();selected=[];tool=0;seek(0);status=d.avisos.map(diagnostic).joined(separator:" · ")
   if let r=d.studio{
    r.apply(self);base=r
    if r.floor=="nao" || r.floor=="auto" || d.areas[r.floor]?.tipo=="superficie"{floor=r.floor}
   }else{status=ui("Resultado carregado sem ajustes salvos. Para editar, selecione o trecho e rastreie novamente.", "No saved settings for this older result. Mark the range and track again to edit it.")}
  }catch{status=ui("Arquivo inválido. Abra um resultado salvo pelo MOV.3D.", "Invalid file. Open a result saved by MOV.3D.")}
 }
 func choose(_ json:Bool){
  pause();let p=NSOpenPanel();p.allowedContentTypes=json ? [.json]:[.movie,.video];p.allowsMultipleSelection=false
  if p.runModal() == .OK,let u=p.url{if json{read(u)}else{load(u)}}
 }
 var jobUndo:UndoManager?
 @Published var stageHistory:[String]=[]
 @Published var measuredProgress:Double?
 var activeMask=""
 var pendingLog=""
 var cancelling=false
 @Published var splats:SplatScene?
 @Published var viewpoint=OrbitPose()
 @Published var sceneWarning=""
 func freeView(){
  if viewpoint.anchor == nil {viewpoint.anchor=frame}
 }
 func dragScene(_ previous:CGSize,_ next:CGSize){
  if previous != next{freeView()}
  let angles=OrbitInput.rotate(viewpoint.yaw,viewpoint.pitch,previous,next)
  viewpoint.yaw=angles.0;viewpoint.pitch=angles.1
 }
 func warning(_ i:Int)->String{
  if let scene=splats,scene.index.indices.contains(i){
   let entry=scene.index[i]
   if show4D && entry.1+entry.3==0{return ui("Sem gaussianos nesta tomada. Mostrando pontos.", "No Gaussian splats in this shot. Showing points.")}
  }
  if making4D && splats==nil{return ui("Gerando os gaussianos desta cena. Eles aparecem aqui quando terminar.", "Generating Gaussian splats. They will appear here when ready.")}
  return sceneWarning
 }
 @Published var solo4D=false
 @Published var show4D=true
 @Published var compare4D=false
 @Published var whole4D=true
 @Published var making4D=false
 private func compatibleBase(_ result:URL)->URL?{
  let args=CommandLine.arguments
  guard args.count==7,args[1]=="-abrirResultado",args[5]=="-base4D",result.path==args[3] else{return nil}
  let base=URL(fileURLWithPath:args[6])
  guard base.deletingLastPathComponent()==result.deletingLastPathComponent() else{return nil}
  func inputs(_ url:URL)throws->NSDictionary{
   guard var root=try JSONSerialization.jsonObject(with:Data(contentsOf:url,options:.mappedIfSafe)) as? [String:Any],
         var areas=root["areas"] as? [String:[String:Any]] else{throw CocoaError(.fileReadCorruptFile)}
   for name in Array(areas.keys){areas[name]?.removeValue(forKey:"ancoras_locais")}
   root["areas"]=areas
   return root as NSDictionary
  }
  do{return try inputs(base).isEqual(inputs(result)) ? base:nil}catch{return nil}
 }
 func reloadSplats(){
  focus4D=false;solo4D=false
  let previous=splats != nil
  splats=nil
  sceneWarning=""
  if let u=output,let d=data{
   do{
    let preferred=try SplatScene.url(u,file,light:light4D)
    let alt=try SplatScene.url(u,file,light:!light4D)
    let usePreferred=FileManager.default.fileExists(atPath:preferred.path)
    splats=try SplatScene(u,file,d.quadros,source:usePreferred ? preferred:alt)
    if !usePreferred{sceneWarning=light4D ? ui("Exibindo 4D completo salvo.", "Showing the saved full 4D scene."):ui("Exibindo 4D leve salvo.", "Showing the saved lightweight 4D scene.")}
   }
   catch{
    if let base=compatibleBase(u){
     for light in [light4D,!light4D]{
      if let source=try? SplatScene.url(base,file,light:light),
         let valid=try? SplatScene(base,file,d.quadros,source:source){
       splats=valid
       sceneWarning=ui("4D reutilizado · apenas guias alteradas.","Reused 4D · only guides changed.")
       break
      }
     }
    }
    let made=[true,false].contains{l in (try? SplatScene.url(u,file,light:l)).map{FileManager.default.fileExists(atPath:$0.path)} ?? false}
    if splats==nil{sceneWarning=d.areas["Cenario"]==nil ? ui("Sem gaussianos. Rastreie a câmera e as distâncias.", "No splats. Track the camera and estimate distances."):made ? ui("Os gaussianos salvos não combinam com este resultado. Gere a cena de novo.", "Saved splats do not match this result. Generate the scene again."):ui("Os gaussianos desta cena ainda não foram gerados.", "No Gaussian splats generated for this scene yet.")}
   }
  }
  if splats != nil{cloud=false;show4D=true;viewpoint = OrbitPose(yaw: -77 * .pi / 180,pitch:9 * .pi / 180,zoom:1,filmed:false)}
  else if previous || output != nil{cloud=true;viewpoint=OrbitPose()}
  compare4D=splats != nil
 }
 @Published var focus4D=false
 @Published var automatic4D=true
 @Published var light4D=false {didSet{reloadSplats()}}
 func observeProgress(_ task:Process){
  pendingLog="";activeMask="";measuredProgress=nil
  let pipe=Pipe();task.standardOutput=pipe;task.standardError=pipe
  pipe.fileHandleForReading.readabilityHandler={ [weak self] h in
   let chunk=h.availableData
   if chunk.isEmpty{h.readabilityHandler=nil;return}
   let text=String(decoding:chunk,as:UTF8.self)
   DispatchQueue.main.async{
    guard let s=self,s.job === task,!s.cancelling else{return}
    s.pendingLog+=text
    while let end=s.pendingLog.firstIndex(of:"\n"){
     let line=String(s.pendingLog[..<end]);s.pendingLog.removeSubrange(...end)
     if line.hasPrefix("TA4D_PROGRESS="),let pct=Int(line.dropFirst("TA4D_PROGRESS=".count)),(0...100).contains(pct){
      s.measuredProgress=Double(pct)/100
      s.status=s.stagePrefix+ui("Cena 4D · ","4D scene · ")+String(pct)+"%"
      if s.stageHistory.last?.hasPrefix(s.stagePrefix+ui("Cena 4D · ","4D scene · "))==true{s.stageHistory.removeLast()}
      s.stageHistory.append(s.status)
     }
     if line.hasPrefix("STUDIO_WORK=") {
      let fields=line.dropFirst(12).split(separator:"|")
      if fields.count==4,let n=Int(fields[2]),let total=Int(fields[3]),n>=0,total>=n {
       var title=ui(String(fields[0]),String(fields[1]))
       if fields[0].hasPrefix("Máscaras · ") {
        if total==0 {s.activeMask=String(fields[0].dropFirst("Máscaras · ".count))}
        else if !s.activeMask.isEmpty {
         title=s.activeMask+" · "+String(fields[0].dropFirst("Máscaras · ".count))
        }
       }
       s.measuredProgress=total>0 ? Double(n)/Double(total):nil
       title=s.stagePrefix+title
       s.status=title+(total>0 ? " · "+String(n)+" / "+String(total):"")
       if s.stageHistory.last==title || (s.stageHistory.last?.hasPrefix(title+" · ")==true && s.stageHistory.last?.hasSuffix(" / "+String(total))==true) {s.stageHistory.removeLast()}
       s.stageHistory.append(s.status)
       if s.stageHistory.count>60 {s.stageHistory.removeFirst()}
      }
     }
     if line.hasPrefix("STUDIO_STAGE="),let i=Int(line.dropFirst(13)),(1...4).contains(i){
      s.measuredProgress=nil;s.step=i;s.status=s.stagePrefix+["",ui("Lendo o vídeo", "Reading video"),ui("Analisando a cena", "Analyzing scene"),ui("Calculando movimentos", "Calculating motion"),ui("Salvando o resultado", "Saving result")][i]
     }
    }
    if s.pendingLog.count>4096{s.pendingLog=""}
   }
  }
 }
 func makeSplats(automatic:Bool=false){
  guard !busy,let result=output,base != nil,!marksChanged,let d=data,d.areas["Cenario"] != nil,
    let dest=try? SplatScene.url(result,file,light:light4D) else{status=ui("Rastreie o trecho com câmera e distância antes de gerar a cena.", "Track the camera and estimate distances before generating the scene.");return}
  pause()
  let task=Process()
  task.executableURL=root.appendingPathComponent(".venv/bin/python")
  task.arguments=["-u",root.appendingPathComponent("src/mov_to_3d_engine/areas_splats.py").path,file.path,result.path,dest.path]+(light4D ? ["--leve"]:[])
  task.currentDirectoryURL=root
  task.environment=workerEnvironment()
  observeProgress(task)
  task.terminationHandler={ [weak self] t in DispatchQueue.main.async{
   guard let s=self,s.job === t else{return}
   s.jobUndo?.enableUndoRegistration();s.jobUndo=nil;s.job=nil;s.busy=false;s.making4D=false
   if s.cancelling{s.cancelling=false;s.status=ui("Geração cancelada. As marcas foram mantidas.", "Generation canceled. Your marks were kept.");return}
   if t.terminationStatus==0,s.output==result{let angle=s.viewpoint;s.reloadSplats();s.viewpoint=angle}
   s.status=t.terminationStatus==0 && s.splats != nil ? ui("Cena pronta. Arraste na vista 3D para conferir.", "Scene ready. Drag in the 3D view to inspect it."):ui("Não consegui gerar a cena. Use um trecho com mais textura e movimento da câmera.", "Could not generate the scene. Try a clip with more texture and camera motion.")
   if t.terminationStatus==0,s.splats != nil,s.output==result,
      let bytes=try? Data(contentsOf:dest.appendingPathExtension("audit.json")),
      let note=try? JSONDecoder().decode([String:Int].self,from:bytes),
      let edits=note["ajustes"],let frames=note["comparados"],let alerts=note["divergencias"]{
      s.status=ui("Polimento concluído · \(edits) ajustes · ", "Refinement complete · \(edits) adjustments · ")+(frames==0 ? ui("Sem referência 4D móvel.", "No moving 4D reference."):ui("4D comparado em \(frames) quadros · \(alerts) divergências", "4D compared across \(frames) frames · \(alerts) differences"))
   }
  }}
  job=task;busy=true;making4D=true;cancelling=false;jobUndo=undo;jobUndo?.disableUndoRegistration()
  if !automatic{stageHistory=[]}
  stageTotal=automatic ? 5:1;step=stageTotal
  status=stagePrefix+ui("Separando cenário e movimento. A primeira leitura pode levar alguns minutos.", "Separating background from motion. The first pass may take a few minutes.")
  do{try task.run()}catch{jobUndo?.enableUndoRegistration();jobUndo=nil;job=nil;busy=false;making4D=false;status=ui("Confira a instalação do motor local e tente de novo.", "Check the local engine installation and try again.")}
 }
 func cancel(){
  guard let task=job,task.isRunning else{return}
  cancelling=true;status=ui("Cancelando…", "Canceling…");task.terminate()
 }
 // refine: repete o mesmo rastreio, aproveitando o cache, só com outros alvos ou outro chão.
 func run(refine:Bool=false){
  if refine && marksChanged{status=ui("Marcas ou ajustes mudaram. Rastreie de novo ou desfaça a alteração.", "Marks or settings changed. Track again or undo the change.");return}
  guard !busy,frames>=3,!refine || base != nil else{return};pause();tool=0;cancelling=false
  let dir=support.appendingPathComponent("Results.noindex")
  let u=dir.appendingPathComponent("Tracking-"+UUID().uuidString+".json")
  let ground=floor,at=frame
  guard ground=="auto" || ground=="nao" || (ground.hasPrefix("Superficie_") && data?.areas[ground]?.tipo=="superficie") else{status=ui("Escolha um dos planos desta cena para alinhar o chão.", "Choose a plane in this scene to align the floor.");return}
  guard let digest=try? SessionRecipe.digest(file) else{status=ui("Não consegui ler o vídeo. Tente abrir o arquivo original novamente.", "Could not read the video. Try opening the original file again.");return}
  if refine && digest != base?.video{status=ui("O vídeo mudou. Abra o original para aplicar este ajuste.", "The video changed. Open the original to apply this adjustment.");return}
  var recipe=refine ? base! : SessionRecipe(self,digest)
  recipe.floor=refine || ground=="nao" ? ground:"auto"
  var args=["-u",root.appendingPathComponent("src/mov_to_3d_engine/areas.py").path,file.path,u.path,"--inicio",String(Int((start*fps).rounded())),"--quadros",String(start==0 && abs(seconds-total)<0.001 ? 0:frames),"--pessoas",String(recipe.people),"--qualidade",recipe.quality,"--areas","camera"]
  let wanted=namedAreas(recipe.names)
  if recipe.face || wanted.contains("rosto"){args.append("rosto")};if recipe.hands || wanted.contains("maos"){args.append("maos")};if recipe.body || wanted.contains("corpo"){args.append("corpo")};if recipe.deep{args.append("profundidade");if recipe.fine{args.append("--refinar-distancias")}}
  if recipe.cycle{args+=["--ciclo","auto"]}
  let options=recipe.effective
  guard let extra=options.arguments(recipe.names) else{
   status=ui("Confira a lente e use até 20 nomes simples separados por vírgulas.","Check the lens and use up to 20 plain names separated by commas.");return
  }
  args+=extra
  if options.usesMap && options.maps{
   guard let url=mapReference,let digest=try? Self.mapHash(url),digest==recipe.mapDigest else{
    status=ui("Selecione novamente o mapa original ou retire a referência para rastrear sem ela.","Reselect the original map or remove the reference to track without it.");return
   }
   args+=["--referencia",url.path]
  }
  let snapshot=recipe
  for b in recipe.boxes{let m=b.rect;args+=["--superficie","\(b.frame):\(m.minX),\(m.minY),\(m.width),\(m.height)"]}
  for p in recipe.pins{args+=["--ponto","\(p.frame):\(p.position.x),\(p.position.y)"]}
  args+=["--chao",refine || !ground.hasPrefix("Superficie") ? ground:"auto"]
  if refine{for key in motion.keys.sorted(){if let mode=motion[key],["fixo","movel"].contains(mode),!key.hasPrefix("-"){args+=["--movimento",key+"="+mode]}}}
  if refine{for w in wishes{if let j=try? JSONEncoder().encode(w),let t=String(data:j,encoding:.utf8){args+=["--alvo",t]}}}
  let task=Process();task.executableURL=root.appendingPathComponent(".venv/bin/python");task.arguments=args;task.currentDirectoryURL=root
  var env=workerEnvironment();if case .success(nil)=packagedEngine{env["PATH"]="/opt/homebrew/bin:/usr/bin:/bin"};env["PYTHONUNBUFFERED"]="1";env["TRACK_STUDIO_PROGRESS"]="1";task.environment=env
  observeProgress(task)
  task.terminationHandler={ [weak self] t in DispatchQueue.main.async{
   guard let s=self,s.job === t else{return}
   s.busy=false;s.job=nil;s.jobUndo?.enableUndoRegistration();s.jobUndo=nil
   if s.cancelling{s.status=ui("Rastreio cancelado. Suas marcas foram mantidas.", "Tracking canceled. Your marks were kept.")}else if t.terminationStatus==0{
    do{
     try snapshot.write(u)
     s.saveEdit(ui("Rastrear", "Track"))
     let current=SessionRecipe(s,"")
     s.read(u,initial:true)
     if s.output==u && refine{current.apply(s);s.seek(at)}
     if s.output==u && s.automatic4D && s.splats==nil && s.data?.areas["Cenario"] != nil && s.data?.areas["Camera"] != nil && !s.marksChanged{s.makeSplats(automatic:true)}
    }catch{s.status=ui("Não consegui salvar as marcas. Confira o espaço livre e tente outra vez.", "Could not save the marks. Check available space and try again.")}
   }else{s.status=s.step==4 ? ui("Não consegui salvar. Confira o espaço livre e tente de novo.", "Could not save. Check available space and try again."):ui("Não consegui rastrear. Tente um trecho menor com detalhes visíveis ou abra outro vídeo.", "Tracking failed. Try a shorter range with visible details or open another video.")}
  }}
  do{try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:true,attributes:[.posixPermissions:0o700]);job=task;busy=true;step=0;stageTotal=(automatic4D && recipe.deep) ? 5:4;stageHistory=[];measuredProgress=nil;pendingLog="";status=stagePrefix+ui("Preparando o vídeo…", "Preparing video…");jobUndo=undo;jobUndo?.disableUndoRegistration();try task.run()}catch{if busy{jobUndo?.enableUndoRegistration();jobUndo=nil};busy=false;job=nil;status=ui("Não consegui iniciar. Confira o acesso à pasta do projeto e ao motor local.", "Could not start. Check access to the project folder and local engine.")}
 }
}
/// O que ler em detalhe para seguir bem cada nome pedido: quem pede "cabeça" não precisa saber que isso usa o rosto e o corpo.
func namedAreas(_ names:String)->Set<String>{
 var out=Set<String>()
 for raw in names.split(separator:","){
  let words=raw.folding(options:[.diacriticInsensitive,.caseInsensitive],locale:Locale(identifier:"pt_BR")).split(whereSeparator:{!$0.isLetter}).map(String.init)
  for w in words{
   if ["cabeca","cabecas","rosto","rostos","cara","head","face"].contains(w){out.formUnion(["rosto","corpo"])}
   if ["mao","maos","hand","hands"].contains(w){out.insert("maos")}
   if ["corpo","pessoa","pessoas","perna","pernas","braco","bracos","person","body","leg"].contains(w){out.insert("corpo")}
  }
 }
 return out
}
/// Nome que o motor grava, do jeito que a pessoa fala.
func plainName(_ k:String)->String{
 let parts=k.split(separator:"_"),base=parts.first.map(String.init) ?? k
 let known=["Bottle":"Garrafa","Cup":"Copo","Ball":"Bola","Book":"Livro","Laptop":"Notebook","Box":"Caixa","Bag":"Bolsa","Microphone":"Microfone","Car":"Carro","Toy":"Brinquedo","Tool":"Ferramenta","Camera":"Câmera","Cenario":"Cenário","Head":"Cabeça","Hand":"Mão","Can":"Lata","Leg":"Perna","Phone":"Celular","Cell":"Celular","Person":"Pessoa","Mao":"Mão (dedos)","Rosto":"Rosto","Corpo":"Corpo","Ponto":"Ponto","Superficie":"Plano"]
 guard let name=portuguese ? known[base] : (["Cenario":"Scene","Mao":"Hand (fingers)","Rosto":"Face","Corpo":"Body","Ponto":"Point","Superficie":"Plane"][base] ?? (known[base] == nil ? nil : base)) else{return k.replacingOccurrences(of:"_",with:" ")}
 return parts.count>1 && Int(parts.last!) != nil ? "\(name) \(parts.last!)":name
}
let plainState=["medida":ui("medido","measured"),"textura":ui("textura","texture"),"marcada":ui("marcado","marked"),"recuperada":ui("retomado","reacquired"),"detectada":ui("detectado","detected"),"estimada":ui("estimado","estimated"),"ausente":ui("sem leitura","no reading")]
struct TrackingBreakdown:View {
 let q:TrackingAudit
 private func line(_ title:String,_ count:Int,_ key:String?=nil)->some View{
  VStack(alignment:.leading,spacing:2){
   HStack{Text(title);Spacer();Text(String(count)).monospacedDigit()}
   if let key=key,let sample=q.residuos[key],let median=sample.mediana_px,let p90=sample.p90_px{
    Text(String(format:ui("Mediana %.2f px · P90 %.2f px · %d amostras","Median %.2f px · P90 %.2f px · %d samples"),median,p90,sample.amostras)).font(.caption2).foregroundColor(.secondary)
   }
  }
 }
 var body:some View{
  DisclosureGroup{
   VStack(alignment:.leading,spacing:5){
    line(ui("Medições visíveis","Visible measurements"),q.medidos,"medidos")
    if q.deteccoes>0{line(ui("Só detecção","Detection only"),q.deteccoes,"deteccoes")}
    if q.retomados>0{line(ui("Retornos verificados","Verified returns"),q.retomados,"retomados")}
    if let n=q.reobservados,n>0{line(ui("Reaparecimentos sem identificação","Unverified reappearances"),n,"reobservados")}
    if q.estimados>0{line(ui("Estimativas","Estimates"),q.estimados).foregroundColor(.orange)}
    if q.fora_da_tela>0{line(ui("  Fora do quadro","  Offscreen"),q.fora_da_tela)}
    if let n=q.oclusao,n>0{line(ui("  Durante a oclusão","  During occlusion"),n)}
    if q.apoio_mao>0{line(ui("  Apoio da mão","  Hand support"),q.apoio_mao)}
    if q.ausentes>0{line(ui("Sem solução","Unresolved"),q.ausentes)}
    if q.incertos>0{line(ui("Incertos","Uncertain"),q.incertos)}
    if let image=q.observacoes_2d{
     Divider()
     line(ui("Imagem 2D · medições","2D image · measured"),image["medidos"] ?? 0)
     line(ui("Imagem 2D · retornos","2D image · verified returns"),image["retomados"] ?? 0)
     line(ui("Imagem 2D · sem leitura","2D image · unavailable"),image["ausentes"] ?? 0)
    }
    if q.malha_interpolada>0{line(ui("Malha interpolada","Interpolated mesh"),q.malha_interpolada)}
    Text(ui("Erro de ajuste em pixels, separado por origem. Sem referência, a previsão não recebe nota.","Pixel residuals are grouped by source. Predictions without a reference are unscored.")).foregroundColor(.secondary).fixedSize(horizontal:false,vertical:true)
   }.padding(.vertical,5)
  } label:{
   Text(ui("Qualidade · \(q.total) quadros","Quality · \(q.total) frames")).foregroundColor(.secondary)
  }.font(.caption)
 }
}
struct SampleBadge:View {
 let a:Area,index:Int,frame:Int
 var body:some View{
  if let state=a.estado,state.indices.contains(index){
   let forecast=a.isForecast(frame)
   let observed=a.validacao?.reaparecimentos?.contains(frame)==true ? ui("reapareceu","reappeared"):state[index]
   let tag=forecast ? "estimada":(a.validacao?.retornos.contains(frame)==true ? "recuperada":observed)
   Text(plainState[tag] ?? tag).foregroundColor(forecast ? .orange:.secondary)
  }
 }
}
struct OrbitPose:Codable {
 var yaw = 0.0, pitch=0.0, zoom=1.0
 var filmed:Bool? = true
 var anchor:Int?
 var panX:Double?,panY:Double?
 static let away=40.0
 static let overview=OrbitPose(yaw:0.72,pitch:0.32,zoom:1,filmed:false)
 static let front=OrbitPose(yaw:0,pitch:0,zoom:1,filmed:false)
 static let side=OrbitPose(yaw:Double.pi/2,pitch:0,zoom:1,filmed:false)
}

enum OrbitInput {
 static func rotate(_ yaw:Double,_ pitch:Double,_ previous:CGSize,_ next:CGSize)->(Double,Double){
  (yaw-(next.width-previous.width)/170,min(1.55,max(-1.55,pitch+(next.height-previous.height)/170)))
 }
 static func scale(_ zoom:Double,_ ratio:Double)->Double{
  guard ratio>0,ratio.isFinite else{return zoom}
  return min(12,max(0.05,zoom*ratio))
 }
}
// Entrada local da vista Gaussian. Guarde a última posição na janela
// para continuar o arraste mesmo quando o vídeo redesenhar o Canvas.
final class OrbitSurface:NSView {
 weak var studio:Studio?
 private var previous:NSPoint?
 override var mouseDownCanMoveWindow:Bool{false}
 private var panning=false
 override func mouseDown(with event:NSEvent){
  previous=event.locationInWindow
  panning=event.modifierFlags.contains(.shift)
 }
 override func rightMouseDown(with event:NSEvent){previous=event.locationInWindow;panning=true}
 override func otherMouseDown(with event:NSEvent){rightMouseDown(with:event)}
 private func pan(_ dx:Double,_ dy:Double){
  guard let s=studio,bounds.width>0,bounds.height>0 else{return}
  s.freeView()
  s.viewpoint.panX=(s.viewpoint.panX ?? 0)+dx/bounds.width
  s.viewpoint.panY=(s.viewpoint.panY ?? 0)+dy/bounds.height
 }
 override func mouseDragged(with event:NSEvent){
  guard let old=previous else{return}
  let p=event.locationInWindow
  previous=p
  let dx=p.x-old.x,dy=old.y-p.y
  if panning || event.modifierFlags.contains(.shift){pan(dx,dy)}
  else if p != old{studio?.dragScene(.zero,CGSize(width:dx,height:dy))}
 }
 override func rightMouseDragged(with event:NSEvent){mouseDragged(with:event)}
 override func otherMouseDragged(with event:NSEvent){mouseDragged(with:event)}
 override func mouseUp(with event:NSEvent){mouseDragged(with:event);previous=nil}
 override func rightMouseUp(with event:NSEvent){mouseUp(with:event)}
 override func otherMouseUp(with event:NSEvent){mouseUp(with:event)}
 override func scrollWheel(with event:NSEvent){
  if event.modifierFlags.contains(.shift){pan(event.scrollingDeltaX,event.scrollingDeltaY);return}
  zoom(exp(max(-0.5,min(0.5,event.scrollingDeltaY*(event.hasPreciseScrollingDeltas ? 0.012:0.08)))))
 }
 override func magnify(with event:NSEvent){zoom(1+event.magnification)}
 private func zoom(_ ratio:Double){
  guard let s=studio else{return}
  s.freeView();s.viewpoint.zoom=OrbitInput.scale(s.viewpoint.zoom,ratio)
 }
}
struct GaussianInput:NSViewRepresentable{
 let studio:Studio
 func makeNSView(context:Context)->OrbitSurface{let v=OrbitSurface();v.studio=studio;return v}
 func updateNSView(_ v:OrbitSurface,context:Context){v.studio=studio}
}
struct Stage:View {
 @ObservedObject var s:Studio
 let orbit:Bool

 @State var from=CGPoint.zero; @State var last=CGSize.zero; @State var pinch=1.0
 @State var hover:CGPoint?
 @GestureState var box:CGRect?=nil
 func draw(_ ctx:inout GraphicsContext,_ size:CGSize,_ a:Double,_ b:Double,_ zoom:Double){
  let w=size.width,h=size.height
  guard !s.trimming,let d=s.data,s.frame<d.quadros else{return}
  let f=s.frame,shot=d.mundo.tomada[f],ids=d.areas["Cenario"]?.tomada_por_ponto
  let points=(d.areas["Cenario"]?.pontos ?? []).enumerated().compactMap{i,v in ids?.indices.contains(i)==true && ids![i] != shot ? nil:vec(v)}
  let filmed=orbit && s.viewpoint.filmed==true && !s.focus4D
  let anchor=min(max(0,s.viewpoint.anchor ?? f),d.quadros-1)
  let ref=orbit && d.mundo.tomada[anchor]==shot ? anchor:f
  let base=orbit ? (d.mundo.tomada.firstIndex(of:shot) ?? f):f
  let ground=orbit && !filmed && s.aligned ? d.ground(base).flatMap{$0.rotacao == nil ? nil:$0}:nil
  let middle=points.isEmpty ? V(0,0,1):points.reduce(V.zero,+)/Double(points.count)
  let center=ground?.apply(middle) ?? middle
  let target=s.selected.sorted().first ?? s.who
  let card=orbit && s.focus4D && d.areas[target]?.geometria?.plano_estimado != nil && d.areas[target]?.geometria?.base_visivel == nil
   func axis(_ v:V)->V{
    if card,let area=d.areas[target],let rotations=area.geometria?.R{
     let j=f-(area.inicio ?? 0)
     if rotations.indices.contains(j){return mul(d.mundo.rotacao_camera[f],mul(rotations[j],v))}
    }
    if filmed{return mul(d.mundo.rotacao_camera[ref],v)}
    guard let m=ground?.rotacao,m.count==3 else{return v}
    return vec(m[0])*v.x+vec(m[1])*v.y+vec(m[2])*v.z
   }
   let r=d.mundo.rotacao_camera[ref]
   let ex=orbit ? axis(V(cos(a),0,sin(a))):V(r[0][0],r[1][0],r[2][0])
   let ey=orbit ? axis(V(sin(a)*sin(b),cos(b),-cos(a)*sin(b))):V(r[0][1],r[1][1],r[2][1])
  let ez=simd_cross(ex,ey)
  // Mesma câmera de inspeção para gaussianos e guias. Alternar a camada
  // não muda o enquadramento. Girar nunca altera as posições do arquivo.
  let volume=orbit ? s.splats?.bounds[base]:nil
  let sceneRadius=simd_length(middle-vec(d.mundo.origem_camera[base]))
  let distance=volume.map{$0.radius*3.1} ?? max(sceneRadius,0.4)*2.2
  let pivot=volume?.center ?? middle
  let focus=orbit && s.focus4D ? (d.guideFocus(f,target) ?? s.splats?.focus(d,f,target)):nil
  // Vista externa quase paralela: quem anda na direção do observador não cresce.
  // Afastar e fechar a lente na mesma medida mantém o enquadramento.
  let away=orbit && !filmed && focus==nil ? OrbitPose.away:1
  let orbitDistance=max(focus?.1 ?? distance,0.01)*away
  let imageLens=d.mundo.focal_px[ref]*min(w/d.tamanho[0],h/d.tamanho[1])*zoom
  let lens=filmed ? imageLens:(orbit ? max(min(w,h),1)*1.55*zoom*away:d.mundo.focal_px[f]*w/d.tamanho[0])
  let pan=ex*((s.viewpoint.panX ?? 0)*w*orbitDistance/lens)
         + ey*((s.viewpoint.panY ?? 0)*h*orbitDistance/lens)
  let captureOrigin=vec(d.mundo.origem_camera[ref])
  let captureForward=V(r[0][2],r[1][2],r[2][2])
  let cameraOrbit=captureOrigin+(captureForward-ez)*max(0.01,simd_dot(middle-captureOrigin,captureForward))
  let origin=filmed ? cameraOrbit:(orbit ? (focus?.0 ?? pivot)-ez*orbitDistance-pan:captureOrigin)
  func screen(_ p:V)->CGPoint?{
   if !orbit{
    guard let q=d.project(p,f),q.x >= -1,q.x<=2,q.y >= -1,q.y<=2 else{return nil}
    return CGPoint(x:q.x*w,y:q.y*h)
   }
   let v=p-origin,z=simd_dot(ez,v)
   guard z>(filmed ? 0.0001:0.015*orbitDistance) else{return nil}
   return CGPoint(x:w/2+simd_dot(ex,v)*lens/z+(filmed ? (s.viewpoint.panX ?? 0)*w:0),y:h/2+simd_dot(ey,v)*lens/z+(filmed ? (s.viewpoint.panY ?? 0)*h:0))
  }
  func line(_ pts:[V],_ color:Color,_ closed:Bool=false){
   let q=pts.compactMap(screen);guard q.count==pts.count,q.count>1 else{return}
   var path=Path();path.addLines(q)
   if closed{path.closeSubpath();ctx.fill(path,with:.color(color.opacity(0.11)))}
   ctx.stroke(path,with:.color(color),lineWidth:1.5)
  }
  func dots(_ pts:[V],_ color:Color,_ radius:Double){
   var path=Path()
   for p in pts{if let q=screen(p),q.x>=0,q.y>=0,q.x<w,q.y<h{path.addEllipse(in:CGRect(x:q.x-radius,y:q.y-radius,width:radius*2,height:radius*2))}}
   ctx.fill(path,with:.color(color))
  }
  if !card,let scene=s.splats,s.show4D,orbit || s.compare4D{
   if let img=scene.image(f,size,origin,ex,ey,lens,orbit ? orbitDistance*0.015:0.0001,whole:s.whole4D){
    var layer=ctx;layer.opacity=orbit ? 1:0.65
    layer.draw(Image(decorative:img,scale:1),in:CGRect(origin:.zero,size:size))
   }
  }
  if s.solo4D && s.show4D && s.splats?.bounds[f] != nil{return}
  if !card && (s.cloud || (orbit && s.splats != nil && volume==nil)){dots(points,mint.opacity(0.82),1.6)}
  if s.surfaces{for plane in d.mundo.planos_origem ?? [] where plane.tomada==shot && d.areas[plane.area].flatMap({d.kind($0,f)}) != "fixo" && (s.selected.isEmpty || s.selected.contains(plane.area)){line(plane.vertices.map(vec),.white.opacity(0.55),true)}}
  if orbit{
   let r=volume.map{$0.radius*0.16} ?? (max(0.1,abs(center.z))*0.1)
   // Grade só quando existe chão medido ou escolhido.
   if !card,let g=ground,let R=g.rotacao{
    let o=vec(g.origem ?? []),c=V(center.x,0,center.z)
    func floor(_ x:Double,_ z:Double)->V{let q=c+V(x,0,z);return o+vec(R[0])*q.x+vec(R[1])*q.y+vec(R[2])*q.z}
    for i in -10...10{
     let u=Double(i)*r
     line([floor(u,-10*r),floor(u,10*r)],.white.opacity(0.22));line([floor(-10*r,u),floor(10*r,u)],.white.opacity(0.22))
    }
   }
   if !card && (volume == nil || abs(sin(a))+abs(sin(b))>0.12){
   let camera=vec(d.mundo.origem_camera[f])
   let dx=d.tamanho[0]/(2*d.mundo.focal_px[f]),dy=d.tamanho[1]/(2*d.mundo.focal_px[f])
   let corners=[V(-dx,-dy,1),V(dx,-dy,1),V(dx,dy,1),V(-dx,dy,1)].map{d.world($0*r,f)}
   for p in corners{line([camera,p],.orange)}
   line(corners,.orange,true);line(d.mundo.origem_camera.enumerated().compactMap{j,v in d.mundo.tomada[j]==shot ? vec(v):nil},.orange)
  }
  }
  func silhouette(_ shapes:[[M]]?)->Path{
   var path=Path()
   if !orbit,let rows=shapes,rows.indices.contains(f){
    for polygon in rows[f] where polygon.count>=3 && polygon.allSatisfy({$0.count==2 && $0.allSatisfy({$0>=0 && $0<=1})}){
     path.addLines(polygon.map{CGPoint(x:$0[0]*w,y:$0[1]*h)});path.closeSubpath()
    }
   }
   return path
  }
  var foreground=Path()
  if !orbit && s.selected.isEmpty{
   for obj in d.areas.values{foreground.addPath(silhouette(obj.geometria?.frente_2d))}
  }
  if s.showMesh,let mesh=s.mesh,let index=mesh.frames[f],s.selected.isEmpty || s.selected.contains("Corpo"){
   let prev=f>0 && d.mundo.tomada[f-1]==shot ? mesh.frames[f-1]:nil
   let next=f+1<d.quadros && d.mundo.tomada[f+1]==shot ? mesh.frames[f+1]:nil
   let pts:[CGPoint?]=(0..<18439).map{j in
    let k=(index*18439+j)*3
    func vertex(_ offset:Int)->V{
     V(Double(mesh.vertices[offset]),Double(mesh.vertices[offset+1]),Double(mesh.vertices[offset+2]))
    }
    var v=vertex(k)
    if let l=prev,let r=next{
     let left=vertex((l*18439+j)*3),right=vertex((r*18439+j)*3)
     let diff=(left+right)*0.5-v
     let motion=simd_length(right-left)/max(v.z,0.001)
     let gate=0.48/(1+pow(motion/0.055,2))
     v += diff*min(gate,0.012*abs(v.z)/max(1e-8,simd_length(diff)))
    }
    v.z *= d.focal_px/d.mundo.focal_px[f]
    return screen(d.world(v,f))
   }
   var surface=Path()
   for k in stride(from:0,to:mesh.triangles.count,by:3){
    guard let a=pts[Int(mesh.triangles[k])],let b=pts[Int(mesh.triangles[k+1])],let c=pts[Int(mesh.triangles[k+2])] else{continue}
    guard (b.x-a.x)*(c.y-a.y) > (b.y-a.y)*(c.x-a.x) else{continue}
    surface.move(to:a);surface.addLine(to:b);surface.addLine(to:c);surface.closeSubpath()
   }
   var skinContext=ctx
   if !foreground.isEmpty{skinContext.clip(to:foreground,options:.inverse)}
   skinContext.fill(surface,with:.color(.mint.opacity(0.36)))
   skinContext.stroke(surface,with:.color(.mint.opacity(0.42)),lineWidth:0.35)
  }
  for (id,area) in d.areas where (s.selected.isEmpty || s.selected.contains(id)) && area.tipo != "camera" && area.tipo != "cenario"{
   if let anchor=d.sceneAnchor(area,f){
    if s.actors && (orbit || s.showPredictions){
     let points=anchor.points(f,orbit:orbit)
     for face in anchor.faces {line((face+[face[0]]).map{points[$0]},.orange)}
    }
    continue
   }
   let predicted=area.isForecast(f) || (area.geometria != nil && d.kind(area,f)=="fixo" && area.estado?.dropFirst(max(0,f-(area.inicio ?? 0))).first=="ausente")
   if !orbit && predicted && (!s.showPredictions || area.geometria?.fixos?.contains(where:{$0.quadros_fora?.contains(f)==true})==true){continue}
   let p=d.placed(area,f,retainOffscreen:orbit || s.showPredictions),fixed=d.kind(area,f)=="fixo"
   let color:Color=predicted || fixed ? .orange:(d.kind(area,f)=="movel" ? .purple:.gray)
   if let state=d.kind(area,f),let q=p.compactMap(screen).first,
      (area.tipo=="superficie" && s.surfaces || s.selected.contains(id) && (area.tipo=="ponto" || s.actors)),
      q.x>=0,q.y>=0,q.x<w,q.y<h{
    let text=ctx.resolve(Text(["fixo":ui("Fixo", "Static"),"movel":ui("Móvel", "Moving")][state] ?? ui("Indefinido", "Unknown")).font(.caption.bold()).foregroundColor(state=="indefinido" ? .white:color))
    let sz=text.measure(in:size),x=min(w-sz.width-8,max(4,q.x)),y=max(4,q.y-sz.height-10)
    ctx.fill(Path(roundedRect:CGRect(x:x-3,y:y-2,width:sz.width+6,height:sz.height+4),cornerRadius:4),with:.color(.black.opacity(0.83)))
    ctx.draw(text,at:CGPoint(x:x,y:y),anchor:.topLeading)
   }
   // A selected limb can still be inspected separately.
   if (s.selected.isEmpty || s.selected.contains("Corpo")),s.showMesh,s.mesh?.frames[f] != nil,area.malha_parcial != nil,
      let body=d.areas["Corpo"],let pts=body.pontos2d,
      let boxes=area.caixas,boxes.contains(where:{box in
       guard box.count>=5,abs(box[0]-Double(f))<=1 else{return false}
       let time=Int(box[0]),idx=time-(body.inicio ?? 0)
       guard d.mundo.tomada.indices.contains(time),d.mundo.tomada[time]==shot,pts.indices.contains(idx) else{return false}
       return coveredLimb(id,pts[idx],box)
      }){continue}
   if s.actors,let samples=area.malha_parcial,samples.indices.contains(f),let surface=samples[f],
      surface.vertices.allSatisfy({$0.count==3 && $0.allSatisfy({$0.isFinite}) && $0[2]>0}){
    let scale=area.ajuste_cenario?.first{$0.tomada==shot && $0.aplicado}?.fator ?? 1
    let pixels=surface.vertices.map{screen(d.world(vec($0)*(scale*area.previewScale(f)),f))}
    var net=Path(),extensionNet=Path()
    let predictedVertices=Set(surface.vertices_previstos ?? [])
    for face in surface.faces where (face.count==3 || face.count==4) && face.allSatisfy({pixels.indices.contains($0)}){
     let q=face.compactMap{pixels[$0]}
     if q.count==face.count{
      if orbit && face.allSatisfy({predictedVertices.contains($0)}){extensionNet.addLines(q);extensionNet.closeSubpath()}
      else{net.addLines(q);net.closeSubpath()}
     }
    }
    ctx.stroke(extensionNet,with:.color(.orange.opacity(0.7)),lineWidth:0.65)
    var partialContext=ctx
    if !foreground.isEmpty{partialContext.clip(to:foreground,options:.inverse)}
    partialContext.fill(net,with:.color(.mint.opacity(0.14)))
    partialContext.stroke(net,with:.color(.mint.opacity(0.7)),lineWidth:0.65)
    continue
   }
   if area.tipo=="superficie"{
    if s.surfaces{if !fixed && d.mundo.planos_origem==nil && shot==0{line(area.local(0).map{d.world($0,0)},.white.opacity(0.55),true)};line(p,color,true);dots(p,color,3)}
   }else if area.tipo=="ponto"{dots(p,color,5)}
   else if s.actors,let guide=area.geometria,p.count==guide.vertices.count,
           !fixed || guide.fixos?.contains(where:{$0.tomada==shot})==true{
    let j=f-(area.inicio ?? 0)
    let estimated=guide.inclinacao_estimada?.contains(f)==true || area.estado?[j]=="estimada" || area.estado?[j]=="ausente" || guide.quadros_interpolados?.contains(f)==true
    let ink:Color=estimated ? .orange:color
    let projected=p.map(screen)
    var wire=Path(),baseWire=Path()
    if orbit && s.focus4D && target==id {
     let inside=CGRect(x:0,y:0,width:1,height:1)
     var seen=Path(),outside=Path(),cuts=Path()
     func inFrame(_ v:V)->Bool{guard let q=d.project(v,f) else{return false};return inside.contains(q)}
     for face in guide.faces {
      var crossings=[CGPoint]()
      for k in face.indices {
       let i=face[k],j=face[(k+1)%face.count]
       guard let start=projected[i],let end=projected[j] else{continue}
       let left=inFrame(p[i]),right=inFrame(p[j])
       if left != right {
        var lo=p[i],hi=p[j]
        for _ in 0..<13 {let mid=(lo+hi)*0.5;if inFrame(mid)==left{lo=mid}else{hi=mid}}
        if let cut=screen(lo){
         crossings.append(cut)
         seen.move(to:left ? start:end);seen.addLine(to:cut)
         outside.move(to:left ? end:start);outside.addLine(to:cut)
        }
       }else if left {seen.move(to:start);seen.addLine(to:end)}
       else {outside.move(to:start);outside.addLine(to:end)}
      }
      if crossings.count==2{cuts.addLines(crossings)}
     }
     ctx.stroke(seen,with:.color(.cyan),lineWidth:1.2)
     ctx.stroke(outside,with:.color(.orange),lineWidth:1.4)
     ctx.stroke(cuts,with:.color(.white),style:.init(lineWidth:1.6,dash:[4,3]))
     continue
    }
    for face in guide.faces{
     for k in face.indices{
      let i=face[k],next=face[(k+1)%face.count]
      // Closed solids have both half-edges. Draw each edge only once.
      if i<next,let from=projected[i],let to=projected[next]{
       if i>=8 && guide.base_visivel != nil{baseWire.move(to:from);baseWire.addLine(to:to)}else{wire.move(to:from);wire.addLine(to:to)}
      }
     }
    }
    if !baseWire.isEmpty{
     var planeContext=ctx
     let visible=silhouette(guide.base_visivel)
     if !orbit && !visible.isEmpty && s.selected.isEmpty{planeContext.clip(to:visible)}
     if !orbit && s.selected.isEmpty,let rotations=guide.R,let offsets=guide.t,
        rotations.indices.contains(j),offsets.indices.contains(j),projected.count==16 {
      let r=rotations[j],t=offsets[j]
      // Camera beyond the lid. The opaque panel hides the keyboard behind it.
      var side:Double=0
      if r.count==3,t.count==3,r.allSatisfy({$0.count==3}) {
       for k in 0..<3 {side+=r[k][2]*t[k]}
      }
      if side<0 {
       let corners=projected.prefix(4).compactMap{$0}
       if corners.count==4 {var lid=Path();lid.addLines(corners);lid.closeSubpath();planeContext.clip(to:lid,options:.inverse)}
      }
     }
     planeContext.stroke(baseWire,with:.color(ink.opacity(0.85)),style:.init(lineWidth:1,dash:estimated ? [4,3]:[]))
    }
    var panelContext=ctx
    if guide.base_visivel != nil && s.selected.isEmpty && !orbit {
     let panelMask=silhouette(guide.base_visivel)
     if !panelMask.isEmpty {panelContext.clip(to:panelMask)}
    }
    panelContext.stroke(wire,with:.color(ink.opacity(0.85)),style:.init(lineWidth:1,dash:estimated ? [4,3]:[]))
    if p.count==96,area.origem_rotacao?.contains("estampa")==true{
     line([p[0],p[24],p[48],p[72]],.yellow);dots([p[24]],.yellow,4)
    }
   }
   else if s.actors && area.tipo=="objeto" && p.count==96 && area.origem_rotacao?.contains("estampa")==true{
    let ink:Color=area.estado?.dropFirst(f).first=="estimada" ? .orange:color
    for j in [0,24,48,72]{line(Array(p[j..<(j+24)]),ink,true)}
    for j in stride(from:0,to:24,by:4){line([p[j],p[j+24],p[j+48],p[j+72]],j==0 ? .yellow:ink)}
    dots([p[24]],.yellow,4)
   }
   else if s.actors{dots(p,predicted ? .orange:(area.tipo=="objeto" ? color:(area.tipo=="mao" ? .pink : .cyan)),area.tipo=="rosto" ? 1.3:3)}
  }
  func spot(_ t:Target)->CGPoint?{
   if orbit{return t.place(f).flatMap(screen)}
   return t.pixel(f).map{CGPoint(x:$0[0]/d.tamanho[0]*w,y:$0[1]/d.tamanho[1]*h)}
  }
  for i in s.wishes.indices{
   guard let t=s.target(i),let q=spot(t) else{continue}
   if let j=s.wishes[i].interage_com,let o=s.target(j),let e=spot(o),let gap=t.gap(f){
    var path=Path();path.addLines([q,e]);ctx.stroke(path,with:.color(.yellow),style:.init(lineWidth:1.5,dash:[5,4]))
    if !orbit{
     let label=ctx.resolve(Text("\(Int(gap.rounded())) px").font(.caption.bold()).foregroundColor(.yellow))
     let sz=label.measure(in:size),x=min(w-sz.width/2-5,max(sz.width/2+5,(q.x+e.x)/2)),y=min(h-11,max(11,(q.y+e.y)/2-10))
     ctx.fill(Path(roundedRect:CGRect(x:x-sz.width/2-4,y:y-sz.height/2-2,width:sz.width+8,height:sz.height+4),cornerRadius:4),with:.color(.black.opacity(0.83)))
     ctx.draw(label,at:CGPoint(x:x,y:y))
    }
   }
   ctx.stroke(Path(ellipseIn:CGRect(x:q.x-8,y:q.y-8,width:16,height:16)),with:.color(.yellow),lineWidth:2)
   ctx.draw(Text("\(i+1)").font(.caption.bold()).foregroundColor(.yellow),at:CGPoint(x:q.x+14,y:q.y-10))
  }
 }
 // Gira a cada movimento do mouse, não só ao soltar.
 func turn(_ v:DragGesture.Value){
  if v.startLocation != from{from=v.startLocation;last = .zero}
  s.dragScene(last,v.translation);last=v.translation
 }
 var body:some View{
  let a=s.viewpoint.yaw,b=s.viewpoint.pitch,near=s.viewpoint.zoom
  return GeometryReader{g in
   ZStack{
    Color(white:0.05)
    if !orbit{Movie(player:s.player)}
    if !orbit,let still=s.still{Image(nsImage:still).resizable()}
    Canvas{ctx,size in draw(&ctx,size,a,b,near)}
    if !orbit,s.tool==3,!s.busy,let cursor=hover,let d=s.data{
     let ids=s.hitsAt(cursor,g.size)
     if !ids.isEmpty{
      Canvas{ctx,size in
       for id in ids{
        guard let area=d.areas[id] else{continue}
        var pts=d.placed(area,s.frame).compactMap{d.project($0,s.frame)}
        if let b=area.caixas?.first(where:{$0.count==5 && Int($0[0])==s.frame}){
         pts=[CGPoint(x:b[1]/d.tamanho[0],y:b[2]/d.tamanho[1]),CGPoint(x:b[3]/d.tamanho[0],y:b[4]/d.tamanho[1])]
        }
        var bounds=CGRect.null
        for p in pts{bounds=bounds.union(CGRect(x:p.x*size.width,y:p.y*size.height,width:1,height:1))}
        if !bounds.isNull{ctx.stroke(Path(roundedRect:bounds.insetBy(dx:-9,dy:-9),cornerRadius:7),with:.color(.yellow),lineWidth:2)}
       }
      }
      Text(ids.joined(separator:" / ")).font(.caption.bold()).padding(5).background(.black.opacity(0.85)).foregroundColor(.yellow).frame(maxWidth:g.size.width, maxHeight:g.size.height,alignment:.bottom)
     }
    }
    if !orbit,let b=box,s.tool==1{Rectangle().stroke(.orange,lineWidth:2).frame(width:b.width,height:b.height).position(x:b.midX,y:b.midY)}
    if !orbit,(s.data==nil || s.tool==1 || s.tool==2){
     let k=g.size.width/s.width
     ForEach(s.boxes.indices,id:\.self){i in
      if s.boxes.indices.contains(i){let (f,m)=s.boxes[i]
      if f==s.frame{Rectangle().stroke(.orange,lineWidth:2).frame(width:m.width*k,height:m.height*k).position(x:m.midX*k,y:m.midY*k)}}
     }
     ForEach(s.pins.indices,id:\.self){i in
      if s.pins.indices.contains(i){let (f,p)=s.pins[i]
      if f==s.frame{Circle().fill(.yellow).frame(width:10,height:10).position(x:p.x*k,y:p.y*k)}}
     }
     if let m=s.mark,s.frame==s.markFrame{Rectangle().stroke(.orange,lineWidth:2).frame(width:m.width*k,height:m.height*k).position(x:m.midX*k,y:m.midY*k)}
     if let p=s.point,s.frame==s.pointFrame{Circle().fill(.yellow).frame(width:10,height:10).position(x:p.x*k,y:p.y*k)}
    }
   }.clipped().contentShape(Rectangle()).onContinuousHover{phase in
    if !orbit,s.tool==3,case .active(let p)=phase{hover=p}else if hover != nil{hover=nil}
   }.onChange(of:s.tool){_ in hover=nil}.gesture(DragGesture(minimumDistance:0).updating($box){v,x,_ in x=CGRect(origin:v.startLocation,size:v.translation).standardized}.onChanged{v in if orbit{turn(v)}}.onEnded{v in
    if orbit{turn(v);last = .zero;return}
    guard !s.busy,g.size.width>0 else{return}
    let k=s.width/g.size.width
    if s.tool==3{s.pick(v.startLocation,g.size);return}
    if s.tool==1{
     let rect=CGRect(origin:v.startLocation,size:v.translation).standardized.intersection(CGRect(origin:.zero,size:g.size))
     if rect.width>6 && rect.height>6{s.saveEdit(ui("Marcar área", "Mark area"));if let old=s.mark{s.boxes.append((s.markFrame,old))};s.mark=rect.applying(.init(scaleX:k,y:k));s.markFrame=s.frame}
    }else if s.tool==2{s.saveEdit(ui("Marcar ponto", "Mark point"));if let old=s.point{s.pins.append((s.pointFrame,old))};s.point=CGPoint(x:v.startLocation.x*k,y:v.startLocation.y*k);s.pointFrame=s.frame}
   }).simultaneousGesture(MagnificationGesture().onChanged{v in if orbit{s.freeView();s.viewpoint.zoom=OrbitInput.scale(s.viewpoint.zoom,v/pinch);pinch=v}}.onEnded{_ in pinch=1})
  }.overlay{if orbit{GaussianInput(studio:s).padding(.bottom,42)}}.overlay(alignment:.topLeading){
   if orbit,let d=s.data{
    let g=d.ground(s.frame)
    Text(g==nil ? ui("Chão não analisado", "Floor not analyzed"):g!.estado=="indefinido" ? ui("Chão indefinido", "Floor unknown"):(g!.estado=="automatico" ? ui("Chão automático", "Automatic floor"):ui("Chão escolhido", "Selected floor"))+(s.aligned ? "":ui(", sem alinhar", ", unaligned"))).font(.caption).foregroundColor(g?.rotacao==nil ? .orange:mint).padding(8).help(diagnostic(g?.aviso ?? ""))
   }
  }.overlay(alignment:.topTrailing){
   if orbit,s.splats != nil{
    Text(String(format:"%.0f°  ·  %.0f°",a*180/Double.pi,b*180/Double.pi))
     .monospacedDigit().font(.caption).padding(6).background(.black.opacity(0.72)).allowsHitTesting(false)
   }
  }.overlay(alignment:.bottomTrailing){
   if orbit{HStack(spacing:5){
    if s.splats != nil || s.data?.areas[s.selected.sorted().first ?? s.who]?.geometria != nil{
     Button(s.focus4D ? ui("Cena", "Scene"):ui("Alvo", "Target")){s.focus4D.toggle();if s.focus4D{s.solo4D=false;s.actors=true;s.viewpoint = .overview}}.disabled(s.data?.areas[s.selected.sorted().first ?? s.who]?.caixas?.isEmpty != false).help(ui("Gire em torno da área selecionada quando houver profundidade disponível.", "Orbit the selected area when depth is available."))
     Button(ui("Frente", "Front")){s.viewpoint = .front}
     Button(ui("Oblíqua", "Oblique")){s.viewpoint = .overview}
     Button(ui("Lateral", "Side")){s.viewpoint = .side}
    }
    Button(s.viewpoint.filmed==true && s.viewpoint.anchor==nil && !s.focus4D ? ui("Liberar","Unlock"):ui("Câmera","Camera")){
     if s.viewpoint.filmed==true && s.viewpoint.anchor==nil && !s.focus4D{s.freeView()}
     else{s.focus4D=false;s.viewpoint=OrbitPose()}
    }.help(ui("Arraste para girar. Shift ou botão direito + arraste para mover. Role ou faça pinça para aproximar.", "Drag to orbit. Shift-drag or right-drag to pan. Scroll or pinch to zoom."))
    Button("−"){s.freeView();s.viewpoint.zoom=OrbitInput.scale(near,1/1.25)}
    Button("+"){s.freeView();s.viewpoint.zoom=OrbitInput.scale(near,1.25)}
   }.padding(8)}
  }.aspectRatio(orbit ? 1.25:s.ratio,contentMode:.fit)
 }
}
/// Régua do vídeo inteiro: as duas pontas escolhem onde o rastreio começa e termina.
struct TrimBar:View{
 @ObservedObject var s:Studio
 @State var draft:(a:Int,b:Int)?
 @State var grip=0          // 1 início, 2 fim, 3 meio
 static func moved(_ grip:Int,_ a:Int,_ b:Int,_ d:Int,_ total:Int)->(a:Int,b:Int){
  let least=min(3,total)
  switch grip{
  case 1:let x=max(0,min(b-least,a+d));return (x,b)
  case 2:let y=min(total,max(a+least,b+d));return (a,y)
  default:let x=max(0,min(total-(b-a),a+d));return (x,x+b-a)
  }
 }
 func clock(_ f:Int)->String{let t=f==s.first+s.frames ? s.start+s.seconds:(f==s.first ? s.start:Double(f)/s.fps);return String(format:"%d:%05.2f",Int(t)/60,t.truncatingRemainder(dividingBy:60))}
 var body:some View{
  let now=draft ?? (a:s.first,b:min(s.length,s.first+s.frames)),count=now.b-now.a
  VStack(spacing:6){
   HStack(spacing:10){
    Text(ui("Trecho a rastrear", "Tracking range")).font(.headline)
    Text(ui("\(clock(now.a)) até \(clock(now.b))", "\(clock(now.a)) to \(clock(now.b))")).monospacedDigit().foregroundColor(mint)
    Text(String(format:ui("%.1f s  ·  %d quadros", "%.1f s  ·  %d frames"),draft == nil ? s.seconds : Double(count)/s.fps,count)).monospacedDigit().foregroundColor(.secondary)
    Spacer()
    Button(ui("Começar aqui", "Start here")){s.setRange(s.first+s.frame,s.first+s.frames)}.disabled(s.frame==0 || s.frames-s.frame<3).help(ui("O trecho passa a começar no quadro que está na tela.", "Start the range at the current frame."))
    Button(ui("Terminar aqui", "End here")){s.setRange(s.first,s.first+s.frame+1,showEnd:true)}.disabled(s.frame<2 || s.frame>=s.frames-1).help(ui("O trecho passa a terminar no quadro que está na tela.", "End the range at the current frame."))
   }.lineLimit(1)
   GeometryReader{g in
    let edge=9.0,w=max(1,g.size.width-2*edge),h=g.size.height
    let x=edge+w*Double(now.a)/Double(s.length),y=max(x+2,edge+w*Double(now.b)/Double(s.length))
    ZStack(alignment:.topLeading){
     HStack(spacing:0){ForEach(0..<Studio.shots,id:\.self){i in
      ZStack{Color(white:0.16);if let image=s.strip[i]{Image(nsImage:image).resizable().scaledToFill()}}.frame(width:w/Double(Studio.shots),height:h).clipped()
     }}.offset(x:edge)
     Color.black.opacity(0.68).frame(width:max(0,x-edge),height:h).offset(x:edge)
     Color.black.opacity(0.68).frame(width:max(0,edge+w-y),height:h).offset(x:y)
     Rectangle().stroke(mint,lineWidth:2).frame(width:y-x,height:h-2).offset(x:x,y:1)
     if draft==nil{Rectangle().fill(.white).frame(width:2,height:h).offset(x:edge+w*(Double(s.first+s.frame)+0.5)/Double(s.length)-1)}
     ForEach([x-edge,y],id:\.self){at in
      RoundedRectangle(cornerRadius:3).fill(mint).frame(width:edge,height:h).overlay(Capsule().fill(.black.opacity(0.55)).frame(width:2,height:h*0.4)).offset(x:at)
     }
    }
    .contentShape(Rectangle())
    .gesture(DragGesture(minimumDistance:0).onChanged{v in
     guard !s.busy else{return}
     if grip==0{
      let p=v.startLocation.x,l=abs(p-(x-edge/2)),r=abs(p-(y+edge/2))
      grip=min(l,r)<=12 ? (l<r ? 1:2):(p>x && p<y ? 3:4)
      s.pause()
     }
     guard grip<4,abs(v.translation.width)>=2 || draft != nil else{return}
     s.trimming=true
     let n=TrimBar.moved(grip,s.first,s.first+s.frames,Int((v.translation.width/w*Double(s.length)).rounded()),s.length)
     draft=n;s.peek(grip==2 ? n.b-1:n.a)
    }.onEnded{v in
     let held=grip,n=draft;grip=0;draft=nil;s.trimming=false
     guard !s.busy,held>0 else{return}
     let f=Int((v.location.x-edge)/w*Double(s.length))
     if let n{
      if n.a==s.first && n.b-n.a==s.frames{s.seek(s.frame)}else{s.setRange(n.a,n.b,showEnd:held==2)}
     }else if held==4{s.status=ui("Essa parte está fora do trecho. Arraste as pontas verdes para incluí-la.", "Outside the selected range. Drag the green handles to include it.")}
     else{s.seek(f-s.first)}
    })
   }.frame(height:46)
   .accessibilityElement().accessibilityLabel(ui("Régua do trecho", "Range timeline")).accessibilityValue(ui("\(clock(now.a)) até \(clock(now.b))", "\(clock(now.a)) to \(clock(now.b))"))
  }.disabled(s.busy).opacity(s.busy ? 0.5:1)
 }
}
struct Panel:View {
 @ObservedObject var s:Studio
 @AppStorage("vista") var mode=0
 var body:some View{
  VStack(spacing:0){
   HStack(spacing:14){
    Image(systemName:"viewfinder").font(.title).foregroundColor(mint)
    Text(previewBuild ? "MOV.3D · Build \(buildNumber)" : "MOV.3D").font(.title3.bold())
    Divider().frame(height:18)
    Text(s.file.lastPathComponent).lineLimit(1).truncationMode(.middle).foregroundColor(.secondary)
    Spacer()
    Button(ui("Abrir vídeo…", "Open video…")){s.choose(false)}.keyboardShortcut("o")
    Button(ui("Abrir resultado…", "Open result…")){s.choose(true)}.help(ui("Abra primeiro o vídeo correspondente e depois o resultado salvo.", "Open the matching video first, then the saved result."))
   }.padding(16).disabled(s.busy)
   HStack{Text(ui("1  Escolha o trecho     ›     2  Rastreie     ›     3  Confira e exporte", "1  Choose range     ›     2  Track     ›     3  Review and export")).font(.callout);Spacer()}.padding(.horizontal,16).padding(.bottom,10).foregroundColor(mint)
   Divider()
   HStack(spacing:0){
    VStack(spacing:14){
     HStack{
      Picker("",selection:$mode){Text(ui("Lado a lado", "Side by side")).tag(0);Text(ui("Câmera", "Camera")).tag(1);Text(ui("Cena 3D", "3D scene")).tag(2)}.labelsHidden().pickerStyle(.segmented).frame(width:285).onChange(of:s.tool){v in if v>0 && mode==2{mode=0}}
      Spacer()
      if let d=s.data{
       Text(s.splats != nil && s.show4D ? ui("Reconstrução estimada", "Estimated reconstruction"):ui("\(d.areas["Cenario"]?.pontos?.count ?? 0) pontos   ·   escala estimada", "\(d.areas["Cenario"]?.pontos?.count ?? 0) points   ·   estimated scale")).foregroundColor(.secondary)
      }
     }
     Spacer(minLength:0)
     HStack(spacing:10){
      if mode != 2{VStack{Text(ui("Câmera  ·  vídeo original", "Camera  ·  original video")).font(.headline);Stage(s:s,orbit:false)}.frame(maxWidth:.infinity)}
      if mode != 1{VStack{Text(s.show4D && s.splats != nil ? ui("Gaussian 4D  ·  arraste para girar", "4D Gaussian splats  ·  drag to orbit"):ui("Cena 3D  ·  arraste para girar", "3D scene  ·  drag to orbit")).font(.headline);Stage(s:s,orbit:true)}.frame(maxWidth:.infinity)}
     }
     Spacer(minLength:0)
     HStack{
      Button{ s.seek(s.frame-1);s.pause() }label:{Image(systemName:"backward.frame.fill")}
      Button{ s.toggle() }label:{Image(systemName:s.playing ? "pause.fill":"play.fill")}.keyboardShortcut(.space,modifiers:[])
      Button{ s.seek(s.frame+1);s.pause() }label:{Image(systemName:"forward.frame.fill")}
      Slider(value:Binding(get:{Double(s.frame)},set:{s.pause();s.seek(Int($0))}),in:0...Double(max(1,s.frames-1)),step:1)
      Text("\(s.frame+1) / \(s.frames)").monospacedDigit()
     }
     TrimBar(s:s)
     HStack{Text(ui("Ver", "View")).foregroundColor(.secondary)
      Spacer();if s.solo4D && s.show4D && s.warning(s.frame).isEmpty{Button(ui("Mostrar guias", "Show guides")){s.solo4D=false}}else{Toggle(ui("Pontos", "Points"),isOn:$s.cloud);Toggle(ui("Planos", "Planes"),isOn:$s.surfaces);Toggle(ui("Objetos", "Objects"),isOn:$s.actors);Toggle(ui("Previsões 2D","2D estimates"),isOn:$s.showPredictions).help(ui("Inclui em laranja as estimativas sobre o vídeo. A exportação para o Fusion segue esta opção.","Include estimates in orange on the video. Fusion export follows this setting."));if s.mesh != nil{Toggle(ui("Malha", "Mesh"),isOn:$s.showMesh)}};Toggle(ui("Alinhar ao chão", "Align to floor"),isOn:$s.aligned).disabled(s.data?.ground(s.frame)?.rotacao==nil)
     }.toggleStyle(.checkbox)
    }.padding(18).frame(maxWidth:.infinity,maxHeight:.infinity).background(Color(white:0.075))
    Divider()
    sidebar.frame(width:275)
   }
   Divider()
   HStack{if s.busy{if let fraction=s.measuredProgress{ProgressView(value:fraction,total:1).frame(width:85)}else{ProgressView().controlSize(.small)};Button(ui("Cancelar", "Cancel")){s.cancel()}.disabled(s.cancelling)};Text(s.status.isEmpty ? ui("Resultado carregado", "Result loaded"):s.status).lineLimit(2).help(s.status);Spacer();if !s.stageHistory.isEmpty{Menu(ui("Etapas","Steps")){ForEach(Array(s.stageHistory.indices.reversed()),id:\.self){idx in Text(s.stageHistory[idx])}}.fixedSize()};Text(String(format:ui("Vídeo · %.2f fps", "Video · %.2f fps"),s.fps)).monospacedDigit()}.padding(12)
  }.disabled(s.exporting).frame(minWidth:930,minHeight:640).preferredColorScheme(.dark).tint(mint)
 }
 @State var marking=false
 @State var advanced=false
 @State var tuning=false
 var sidebar:some View{
  ScrollView{
   VStack(alignment:.leading,spacing:13){
    Group{
     Text(ui("Trecho", "Range")).font(.headline)
     Text(ui("Arraste as pontas verdes na régua embaixo do vídeo.", "Drag the green handles on the timeline below the video.")).font(.caption).foregroundColor(.secondary)
     Button(ui("Vídeo inteiro", "Entire video")){s.changeRange(0,s.total)}
     Divider()
    }
    Group{
     Button{ mode=0;s.actors=true;s.surfaces=true;s.aligned=true;s.run() }label:{Text(ui("Rastrear", "Track")).frame(maxWidth:.infinity)}.buttonStyle(.borderedProminent).controlSize(.large).disabled(s.frames<3)
     Text(String(format:ui("%.1f s de vídeo  ·  %d quadros", "%.1f s of video  ·  %d frames"),s.seconds,s.frames)).font(.caption).foregroundColor(.secondary)
     if let u=s.output{Button(ui("Localizar resultado no Finder", "Show result in Finder")){NSWorkspace.shared.activateFileViewerSelecting([u])}.help(ui("Mostra o arquivo que você pode abrir depois com este vídeo.", "Show the file you can reopen later with this video."))}
     Divider()
     if s.data != nil{
     Button(ui("Exportar cena para Blender…", "Export scene to Blender…")){s.exportScene()}.disabled(s.output == nil || s.marksChanged || s.edited)
     Button(ui("Exportar tracking para After Effects…", "Export tracking to After Effects…")){s.exportScene(after:true)}.disabled(s.output == nil || s.marksChanged || s.edited)
     Button(ui("Exportar para Fusion do Resolve…","Export to Resolve Fusion…")){s.exportScene(fusion:true)}.disabled(s.output == nil || s.marksChanged || s.edited)
     Text(ui("Blender inclui malhas e gaussianos. After Effects inclui câmera e nulos 3D. Fusion recebe trajetórias 2D.","Blender includes meshes and splats. After Effects gets a camera and 3D nulls. Fusion gets 2D paths.")).font(.caption).foregroundColor(.secondary)
     }
     DisclosureGroup(ui("Rastreio e lente","Tracking and lens")){TrackingControls(s:s).padding(.top,8)}
     DisclosureGroup(ui("Personalizar alvos", "Customize targets")){VStack(alignment:.leading,spacing:8){
     Text(ui("Alvos opcionais", "Optional targets")).font(.headline)
     TextField(ui("Automático • detectar na cena", "Auto • detect in scene"),text:$s.names).textFieldStyle(.roundedBorder)
     HStack(spacing:6){ForEach(portuguese ? ["Cabeça","Mão","Celular","Pessoa"] : ["Head","Hand","Cell phone","Person"],id:\.self){n in
      let on=s.asks(n)
      Button(n){s.ask(n)}.controlSize(.small).foregroundColor(on ? mint:.primary).accessibilityValue(on ? ui("ligado", "on"):ui("desligado", "off"))
     }}
     Text(s.tracking.profile=="manual" ? ui("Use nomes ou marcas no vídeo.","Use names or marks on the video."):ui("Inclua alvos extras sem desligar a busca automática.","Add targets without turning off automatic detection.")).font(.caption).foregroundColor(.secondary)
     }.padding(.top,8)}
     DisclosureGroup(ui("Marcar no vídeo", "Mark on video"),isExpanded:$marking){VStack(alignment:.leading,spacing:10){
      Picker("",selection:$s.tool){Text(ui("Ver", "View")).tag(0);Text(ui("Área", "Area")).tag(1);Text(ui("Ponto", "Point")).tag(2);Text(ui("Alvo", "Target")).tag(3)}.labelsHidden().pickerStyle(.segmented).onChange(of:s.tool){_ in if s.tool>0{s.pause();s.orbit=false}}
      Text(s.tool==3 ? ui("Passe o cursor sobre o vídeo e clique no alvo destacado.", "Hover over the video and click the highlighted target."):s.tool==1 ? ui("Arraste um retângulo sobre a superfície.", "Drag a rectangle over the surface."):s.tool==2 ? ui("Clique no ponto desejado.", "Click the desired point."):s.data==nil ? ui("Opcional. Marque um ponto ou uma área que o nome não descreve.", "Optional. Mark a point or area that is hard to describe by name."):ui("Use Alvo para selecionar o que foi rastreado.", "Use Target to select a tracked item.")).foregroundColor(.secondary).font(.callout).fixedSize(horizontal:false,vertical:true)
      if s.data != nil && s.base==nil && s.rects.isEmpty && s.dots.isEmpty{
       Button(ui("Recuperar marcas aproximadas", "Recover approximate marks")){s.recoverLegacy()}.help(ui("Usa o primeiro contorno medido em cada área. Confira as posições antes de rastrear.", "Uses the first measured outline for each area. Check positions before tracking."))
      }
      markControls
     }.padding(.top,8)}
     DisclosureGroup(ui("Ajustes avançados", "Advanced settings"),isExpanded:$advanced){VStack(alignment:.leading,spacing:10){
      Picker(ui("Qualidade", "Quality"),selection:$s.quality){Text(ui("Leve", "Light")).tag("leve");Text(ui("Média", "Medium")).tag("padrao");Text(ui("Máxima", "Maximum")).tag("maxima")}
      Stepper(ui("Pessoas   \(s.people)", "People   \(s.people)"),value:$s.people,in:1...6)
      HStack{Toggle(ui("Rosto", "Face"),isOn:$s.face);Toggle(ui("Mãos", "Hands"),isOn:$s.hands);Toggle(ui("Corpo", "Body"),isOn:$s.body)}
      Toggle(ui("Estimar distâncias em 3D", "Estimate 3D distances"),isOn:$s.deep).help(ui("Calcula o que está perto ou longe da câmera. As distâncias não são em metros.", "Estimates how close or far objects are from the camera. Distances are not in meters."))
      if s.deep{Toggle(ui("Refinar distâncias", "Refine distances"),isOn:$s.fineDepth).help(ui("Mede mais quadros para aparições curtas. Leva mais tempo.", "Samples more frames for brief appearances. Takes longer."))}
      Toggle(ui("Buscar apoios fixos", "Find static anchors"),isOn:$s.autoCycle).help(ui("Experimental. Procura planos e grupos no cenário e testa a correção em pontos separados. Inclui profundidade.", "Experimental. Finds planes and groups in the scene and tests the correction on separate points. Includes depth."))
      if s.deep || s.autoCycle{Toggle(ui("4D automático", "Automatic 4D"),isOn:$s.automatic4D); Toggle(ui("4D leve", "Light 4D"),isOn:$s.light4D).disabled(s.busy).help(ui("Menos pontos, sem malha corporal. Desmarque para gerar o 4D completo.", "Fewer points and no body mesh. Turn off for full 4D."))}
     }.padding(.top,8)}
    }
    if !s.candidates.isEmpty{
     Text(ui("Qual deles?", "Which target?")).font(.headline)
     ForEach(s.candidates,id:\.self){c in Button(plainName(c)){s.choose(c)}}
    }
    if let d=s.data{
     if !s.warning(s.frame).isEmpty{Text(s.warning(s.frame)+(s.base==nil && s.splats==nil ? ui(" Rastreie o trecho para gerar a cena.", " Track the range to generate the scene."):"")).foregroundColor(.orange).font(.callout)}
     if let scene=s.splats{
      Toggle(ui("Gaussian 4D", "4D Gaussian splats"),isOn:$s.show4D).onChange(of:s.show4D){enabled in if !enabled{s.solo4D=false;s.cloud=true}}
      if s.show4D{
       Toggle(ui("Só gaussianos", "Splats only"),isOn:$s.solo4D).help(ui("Oculta as guias nas duas vistas sem remover as marcas. Desmarque para voltar.", "Hide guides in both views without removing marks. Turn off to restore."))
       Toggle(ui("Sobrepor ao vídeo", "Overlay on video"),isOn:$s.compare4D)
       let at=min(max(0,s.frame),scene.index.count-1),entry=scene.index[at]
       if scene.invented[at]>0{Toggle(ui("Completar o que a câmera não viu", "Fill unseen areas"),isOn:$s.whole4D).help(ui("Continua o cenário atrás de quem se move e um pouco além do quadro. Essa parte é inventada, não medida.", "Extends the scene behind moving subjects and beyond the frame. These areas are synthesized, not measured."))}
       if !s.sceneWarning.isEmpty{Button(s.light4D ? ui("Gerar versão leve", "Generate light version"):ui("Gerar versão completa", "Generate full version")){s.makeSplats()}.disabled(s.busy || s.marksChanged || s.base==nil)}
       Text(entry.1+entry.3==0 ? ui("Sem dados nesta tomada", "No data for this shot"):ui("\(entry.1-scene.invented[at]) fixos · \(entry.3) móveis neste quadro", "\(entry.1-scene.invented[at]) static · \(entry.3) moving in this frame")+(scene.invented[at]>0 && s.whole4D ? ui(" · \(scene.invented[at]) inventados", " · \(scene.invented[at]) synthesized"):"")).font(.caption)
      }
     }else if d.areas["Cenario"] != nil && s.base != nil{
      Button(ui("Gerar cena Gaussian 4D", "Generate 4D Gaussian scene")){s.makeSplats()}.disabled(s.marksChanged).help(ui("Reconstrói o que aparece no vídeo. A profundidade é estimada. O que a câmera não viu é completado por aproximação.", "Reconstructs the visible scene with estimated depth. Unseen areas are approximated."))
     }
    }
    if let d=s.data{
     Divider();Text(ui("Encontrado", "Detected")).font(.headline)
     if !s.selected.isEmpty{Button(ui("Mostrar todos", "Show all")){s.selected=[];s.status=ui("Todos os alvos visíveis", "All targets visible")}}
     ForEach(d.areas.keys.filter{$0 != "Cenario"}.sorted{plainName($0)<plainName($1)},id:\.self){k in
      if let a=d.areas[k]{
      let j=s.frame-(a.inicio ?? 0)
      HStack{if a.tipo=="camera" || a.tipo=="cenario"{Text(plainName(k))}else{Button{ s.toggleID(k);s.status="" }label:{Label(plainName(k),systemImage:s.selected.contains(k) ? "checkmark.circle.fill":"circle")}.buttonStyle(.plain)};Spacer();if tuning,let t=d.kind(a,s.frame){Text(["fixo":ui("Fixo","Static"),"movel":ui("Móvel","Moving")][t] ?? ui("Indefinido","Unknown")).foregroundColor(t=="fixo" ? .orange:t=="movel" ? .purple:.secondary)};SampleBadge(a:a,index:j,frame:s.frame)}
      if let audit=a.validacao{TrackingBreakdown(q:audit)}
      if tuning,a.fixo != nil{
       Picker(ui("Movimento", "Motion"),selection:Binding(get:{s.motion[k] ?? "auto"},set:{s.motion[k]=$0})){
        Text(ui("Automático", "Automatic")).tag("auto");Text(ui("Fixo", "Static")).tag("fixo");Text(ui("Móvel", "Moving")).tag("movel")
       }.disabled(s.base==nil)
       if (s.motion[k] ?? "auto") != (a.fixo?.first{$0.forcado==true}?.estado ?? "auto"){refineButton(ui("Aplicar movimento", "Apply motion"))}
       if a.fixo?.first(where:{$0.tomada==d.mundo.tomada[s.frame]})?.forcado==true{Text(ui("Definido manualmente", "Set manually")).font(.caption)}
      }
      if tuning,let t=a.distancia_camera?.text(s.frame){Text(t).font(.caption).foregroundColor(.secondary)}}
     }
     DisclosureGroup(ui("Corrigir o resultado", "Adjust result"),isExpanded:$tuning){VStack(alignment:.leading,spacing:10){ground(d);targets(d)}.padding(.top,4)}
    }
   }.padding(16).disabled(s.busy)
  }
 }
}
extension Studio {
 func exportScene(after:Bool=false,fusion:Bool=false){
  let ext=fusion ? "setting" : after ? "jsx" : "blend"
  guard !busy,!exporting,!marksChanged,!edited,let result=output else{return}
  guard after || fusion || !making4D else{status=ui("Aguarde a geração dos gaussianos para exportar a cena completa.", "Wait for Gaussian splats to finish before exporting the complete scene.");return}
  let cloud=[light4D,!light4D].compactMap{try? SplatScene.url(result,file,light:$0)}.first{FileManager.default.fileExists(atPath:$0.path)}
  guard after || fusion || (splats != nil && cloud != nil) else{status=ui("Gere os gaussianos antes de exportar a cena completa.", "Generate Gaussian splats before exporting the complete scene.");return}
  let panel=NSSavePanel()
  panel.nameFieldStringValue=file.deletingPathExtension().lastPathComponent+" - Tracking."+ext
  panel.allowedContentTypes=[UTType(filenameExtension:ext) ?? .data]
  guard panel.runModal() == .OK,let destination=panel.url else{return}
  guard !FileManager.default.fileExists(atPath:destination.path) else{status=ui("Escolha um nome novo para preservar a cena existente.", "Choose a new name to preserve the existing scene.");return}
  pause()
  let task=Process(),pipe=Pipe()
  task.executableURL=root.appendingPathComponent(".venv/bin/python")
  if fusion {
   task.arguments=[root.appendingPathComponent("scripts/export_fusion.py").path,result.path,destination.path,showPredictions ? "--with-estimates":"--observations-only"]
  } else if after {
   task.arguments=[root.appendingPathComponent("scripts/export_after.py").path,result.path,file.path,destination.path]
  } else if let cloud {
   task.arguments=[root.appendingPathComponent("scripts/export_studio.py").path,result.path,file.path,destination.path,cloud.path]
  } else {return}
  task.environment=workerEnvironment()
  task.standardError=pipe
  task.terminationHandler={ [weak self] t in
   let error=String(decoding:pipe.fileHandleForReading.readDataToEndOfFile(),as:UTF8.self)
   DispatchQueue.main.async{
    self?.exporting=false
    self?.status=t.terminationStatus==0 ? ui("Exportação salva em ", "Export saved to ")+destination.path:(error.isEmpty ? ui("Não consegui exportar a cena.", "Could not export the scene."):error)
   }
  }
  exporting=true;status=ui("Exportando cena editável…", "Exporting editable scene…")
  do{try task.run()}catch{exporting=false;status=ui("Motor de exportação indisponível.", "Export engine unavailable.")}
 }
 var asked:[String]{names.split(separator:",").map{$0.trimmingCharacters(in:.whitespaces)}.filter{!$0.isEmpty}}
 func asks(_ n:String)->Bool{asked.contains{$0.compare(n,options:[.caseInsensitive,.diacriticInsensitive]) == .orderedSame}}
 /// Liga ou desliga um nome pronto sem mexer no que a pessoa escreveu.
 func ask(_ n:String){
  names=(asks(n) ? asked.filter{$0.compare(n,options:[.caseInsensitive,.diacriticInsensitive]) != .orderedSame}:asked+[n.lowercased()]).joined(separator:", ")
 }
}
extension Panel {
 var markControls:some View{
  VStack(alignment:.leading,spacing:6){
   HStack{
    Button(ui("Desfazer ⌘Z", "Undo ⌘Z")){s.undo?.undo()}.keyboardShortcut("z",modifiers:.command).disabled(!s.undoAvailable || s.busy)
    if !s.rects.isEmpty || !s.dots.isEmpty{Button(ui("Limpar marcas", "Clear marks")){s.saveEdit(ui("Limpar marcas", "Clear marks"));s.clearMarks()}}
   }
   ForEach([true,false],id:\.self){area in
    let frames=area ? s.rects.map{$0.0}:s.dots.map{$0.0}
    ForEach(Array(frames.enumerated()),id:\.offset){i,f in
     HStack{
      Button(ui("\(area ? "Área":"Ponto") \(i+1) · quadro \(f+1)", "\(area ? "Area":"Point") \(i+1) · frame \(f+1)")){s.pause();s.seek(f)}.buttonStyle(.plain)
      Spacer()
      if !area && !s.marksChanged && s.data?.areas["Ponto_\(i+1)"]?.unconfirmed(s.frame)==true{
       Text(ui("Sem medição", "No measurement")).font(.caption).foregroundColor(.orange).help(ui("Neste quadro só há uma estimativa. O ponto fica oculto até ser localizado.", "Only an estimate is available for this frame. The point stays hidden until located."))
      }
      Button{ s.removeMark(area,i) }label:{Image(systemName:"xmark.circle")}.help(ui("Remover esta marca", "Remove this mark")).accessibilityLabel(ui("Remover \(area ? "área":"ponto") \(i+1)", "Remove \(area ? "area":"point") \(i+1)"))
     }
    }
   }
  }
 }

 func refineButton(_ title:String)->some View{
  VStack(alignment:.leading,spacing:4){
   Button(title){s.run(refine:true)}.disabled(s.base==nil || s.marksChanged)
   if s.marksChanged{Text(ui("Marcas ou ajustes mudaram. Rastreie novamente para exportar.", "Marks or settings changed. Track again before exporting.")).font(.caption).foregroundColor(.orange)}
   if s.base==nil{Text(ui("Resultado antigo. Confira as marcas e rastreie para editar.", "Older result. Check marks and track again to edit.")).font(.caption).foregroundColor(.secondary)}
  }
 }
 @ViewBuilder func ground(_ d:SceneData)->some View{
  let planes=d.areas.filter{$0.value.tipo=="superficie"}.keys.sorted()
  Divider();Text(ui("Chão", "Floor")).font(.headline)
  Picker(ui("Plano", "Plane"),selection:$s.floor){Text(ui("Automático", "Automatic")).tag("auto");Text(ui("Não alinhar", "Do not align")).tag("nao");ForEach(planes,id:\.self){Text(plainName($0)).tag($0)}}
  if let g=d.ground(s.frame){
   if let t=g.aviso{Text(diagnostic(t)).font(.caption).foregroundColor(.orange).fixedSize(horizontal:false,vertical:true)}
  }
  refineButton(ui("Aplicar chão", "Apply floor"))
 }
 @ViewBuilder func targets(_ d:SceneData)->some View{
  let ids=d.areas.filter{$0.value.tipo != "camera" && $0.value.tipo != "cenario"}.keys.sorted()
  Divider();Text(ui("Alvos", "Targets")).font(.headline)
  if ids.isEmpty{Text(ui("Nada rastreado para usar como alvo.", "No tracked items to use as targets.")).font(.callout).foregroundColor(.secondary)}else{
   Picker(ui("Quem", "Subject"),selection:Binding(get:{s.who},set:{s.who=$0;s.side="";s.joint=""})){ForEach(ids,id:\.self){Text(plainName($0)).tag($0)}}
   if let kind=s.bodyLike{
    Picker(ui("Parte", "Part"),selection:$s.joint){Text(ui("Inteiro", "Whole")).tag("");ForEach(kind=="corpo" ? bodyJoints:handJoints,id:\.self){Text((joints[$0] ?? $0).capitalized).tag($0)}}
    if kind=="mao" || !(s.joint.isEmpty || s.joint=="nariz"){Picker(ui("Lado", "Side"),selection:$s.side){Text(kind=="mao" ? ui("Qualquer", "Any"):ui("Escolha", "Choose")).tag("");Text(ui("Esquerda", "Left")).tag("esquerda");Text(ui("Direita", "Right")).tag("direita")}}
   }
   if !s.wishes.isEmpty{Picker(ui("Distância até", "Distance to"),selection:$s.link){Text(ui("Nenhum", "None")).tag(-1);ForEach(s.wishes.indices,id:\.self){i in Text("\(i+1). \(s.wishes[i].name)").tag(i)}}}
   Button(ui("Adicionar alvo", "Add target")){s.addWish()}.disabled(!s.wishReady)
   ForEach(Array(s.wishes.enumerated()),id:\.offset){i,w in
    VStack(alignment:.leading,spacing:2){
     HStack{Text("\(i+1). \(w.name)").lineLimit(1);Spacer();Button{ s.dropWish(i) }label:{Image(systemName:"xmark")}.buttonStyle(.plain).help(ui("Remover alvo", "Remove target"))}
     if let t=s.target(i){
      if t.estado=="ambiguo"{
       Text(ui("Mais de um candidato. Escolha:", "Multiple candidates. Choose one:")).font(.caption).foregroundColor(.orange)
       ForEach(t.candidatos,id:\.self){c in Button(plainName(c)){s.saveEdit(ui("Escolher alvo", "Choose target"));s.wishes[i].id=c;s.edited=true}.controlSize(.small)}
      }else{let state=t.estados?.indices.contains(s.frame)==true ? t.estados![s.frame]:t.estado; Text((plainState[state] ?? state)+(t.gap(s.frame).map{" · \(Int($0.rounded())) px \(ui("até","to")) \((w.interage_com ?? 0)+1)"} ?? "")).font(.caption).foregroundColor(.secondary)}
      if let motion=t.movimento_cena,motion.indices.contains(s.frame){Text(["fixo":ui("Fixo", "Static"),"movel":ui("Móvel", "Moving")][motion[s.frame]] ?? ui("Indefinido", "Unknown")).font(.caption)}
      if let t=t.distancia_camera?.text(s.frame){Text(t).font(.caption).foregroundColor(.secondary)}
     }else{Text(ui("Ainda não medido", "Not measured yet")).font(.caption).foregroundColor(.secondary)}
    }
   }
   if !s.wishes.isEmpty || s.edited{refineButton(ui("Medir alvos", "Measure targets"))}
  }
 }
}
@main struct TrackApp:App{
 init(){
  // Stream exactly the same guide used by the canvas, without presenting a window.
  if let index=CommandLine.arguments.firstIndex(where:{["--guide-projection","--guide-world"].contains($0)}) {
   let args=CommandLine.arguments
   guard args.count==index+3 else{exit(64)}
   do {
    _=try packagedEngine.get()
    let scene=try SceneData.read(URL(fileURLWithPath:args[index+1]))
    guard let area=scene.areas[args[index+2]],area.geometria != nil || ["ponto","superficie","corpo","mao","rosto"].contains(area.tipo) else{exit(65)}
    let encoder=JSONEncoder()
    for i in 0..<scene.quadros {
     let orbital=args[index]=="--guide-world"
     let points=scene.placed(area,i,retainOffscreen:orbital).map{p -> [Double]? in
      if orbital{return [p.x,p.y,p.z]}
      guard let q=scene.project(p,i) else{return nil}
      return [Double(q.x)*scene.tamanho[0],Double(q.y)*scene.tamanho[1]]
     }
     var line=try encoder.encode(points)
     line.append(10)
     FileHandle.standardOutput.write(line)
    }
    exit(0)
   } catch {exit(66)}
  }
  if CommandLine.arguments.contains("--bundle-check"){
   do {
    guard let engine=try packagedEngine.get() else{exit(65)}
    print(engine.root(in:support).path);exit(0)
   } catch {print(error.localizedDescription);exit(78)}
  }
  if CommandLine.arguments.contains("--check"),case .failure(let error)=packagedEngine{
   print(error.localizedDescription);exit(78)
  }
  if CommandLine.arguments.contains("--cache-path"){let a=CommandLine.arguments.map{URL(fileURLWithPath:$0)};guard a.count>3 else{exit(64)};print(try! SplatScene.url(a[2],a[3],light:CommandLine.arguments.contains("--leve")).path);exit(0)}
  // Desenha uma tela sem abrir janela: --foto areas.json saida.png quadro video
  if let k=CommandLine.arguments.firstIndex(of:"--foto"),CommandLine.arguments.count>k+4{
   let a=CommandLine.arguments
   MainActor.assumeIsolated{
    let studio=Studio();studio.file=URL(fileURLWithPath:a[k+4]);studio.load(studio.file,URL(fileURLWithPath:a[k+1]));studio.seek(Int(a[k+3]) ?? 0)
    studio.showPredictions = !a.contains("--observations-only")
    if let src=a.firstIndex(of:"--4d-source"),a.indices.contains(src+1),let d=studio.data{
     studio.splats=try? SplatScene(URL(fileURLWithPath:a[k+1]),studio.file,d.quadros,source:URL(fileURLWithPath:a[src+1]))
     guard studio.splats != nil else{exit(14)}
     studio.show4D=true;studio.cloud=false;studio.sceneWarning=""
    }
    if let arg=a.firstIndex(of:"--orbit-target"),a.indices.contains(arg+1){
     guard studio.data?.areas[a[arg+1]]?.geometria != nil else{exit(65)}
     studio.selected=[a[arg+1]];studio.focus4D=true;studio.solo4D=false;studio.actors=true;studio.viewpoint = .overview
    }
    if let arg=a.firstIndex(of:"--orbit-view"),a.indices.contains(arg+2),let yaw=Double(a[arg+1]),let pitch=Double(a[arg+2]){
     studio.viewpoint=OrbitPose(yaw:yaw * .pi/180,pitch:pitch * .pi/180,zoom:1,filmed:false);studio.solo4D=a.contains("--solo-4d")
    }
    // O bitmap fora da tela não captura a camada de reprodução.
    let generator=AVAssetImageGenerator(asset:AVURLAsset(url:studio.file))
    generator.appliesPreferredTrackTransform=true
    generator.requestedTimeToleranceBefore = .zero
    generator.requestedTimeToleranceAfter = .zero
    let at=CMTime(seconds:studio.data?.time(studio.frame) ?? (studio.start+Double(studio.frame)/studio.fps),preferredTimescale:60000)
    guard let cg=try? generator.copyCGImage(at:at,actualTime:nil) else{exit(12)}
    studio.still=NSImage(cgImage:cg,size:.zero)
    let view=NSHostingView(rootView:Panel(s:studio).background(Color(white:0.12)));view.frame=NSRect(x:0,y:0,width:1500,height:1250)
    let window=NSWindow(contentRect:view.frame,styleMask:.borderless,backing:.buffered,defer:false);window.appearance=NSAppearance(named:.darkAqua);window.contentView=view
    RunLoop.current.run(until:Date().addingTimeInterval(1.5))
    guard let image=view.bitmapImageRepForCachingDisplay(in:view.bounds) else{exit(8)}
    view.cacheDisplay(in:view.bounds,to:image)
    try? image.representation(using:.png,properties:[:])?.write(to:URL(fileURLWithPath:a[k+2]))
    print(studio.status);exit(studio.data==nil ? 9:0)
   }
  }
  if CommandLine.arguments.contains("--check"){
   var limbTest=Array(repeating:[Double](),count:17)
   limbTest[13]=[20,40];limbTest[15]=[80,40]
   precondition(coveredLimb("Arm_1",limbTest,[0,45,35,55,45]))
   precondition(!coveredLimb("Arm_2",limbTest,[0,45,60,55,80]))
   precondition(!coveredLimb("Arm_1",[],[0,45,35,55,45]))

   if let expected=ProcessInfo.processInfo.environment["MOV_TO_3D_CHECK_LANGUAGE"] {
    guard ui("pt","en")==expected, plainName("Corpo_1")==ui("Corpo 1","Body 1"),
          diagnostic("Rosto não localizado")==ui("Rosto não localizado","Face not found"),
          diagnostic("unknown")=="unknown" else {exit(46)}
   }
   guard prefersPortuguese(["pt-BR"]), prefersPortuguese(["pt_PT"]), !prefersPortuguese(["en-US","pt-BR"]), !prefersPortuguese([]) else {exit(45)}
   let delta=OrbitInput.rotate(0,0,.zero,CGSize(width:17,height:17))
   guard delta.0<0,delta.1>0,OrbitPose().filmed==true else{exit(47)}
   let defaults=Studio()
   defaults.step=3;defaults.stageTotal=5
   guard defaults.stagePrefix==ui("Etapa 3 de 5 · ","Step 3 of 5 · ") else{exit(54)}
   defaults.step=0;defaults.stageTotal=4
   guard defaults.stagePrefix==ui("Etapa 1 de 4 · ","Step 1 of 4 · ") else{exit(55)}
   guard defaults.deep, defaults.automatic4D, !defaults.light4D, defaults.names.isEmpty else {exit(42)}
   do{
    defaults.viewpoint = .side
    defaults.viewpoint.zoom=2.5
    defaults.viewpoint.panX=0.25
    defaults.dragScene(.zero,CGSize(width:0,height:900))
    guard defaults.viewpoint.anchor==defaults.frame else{exit(47)}
    guard defaults.viewpoint.pitch == 1.55,defaults.viewpoint.panX==0.25 else{exit(44)}
    defaults.actors=false
    let session=try JSONDecoder().decode(Session.self,from:JSONEncoder().encode(defaults.currentSession()))
    guard session.pose?.yaw==OrbitPose.side.yaw,session.pose?.zoom==2.5,session.pose?.panX==0.25,session.actors==false,session.frame==defaults.frame else{exit(43)}
    let sampleObject=try JSONDecoder().decode(Area.self,from:Data(#"{"tipo":"objeto","estado":["medida","ausente"],"centro":[[0,0,2]],"R":[[[0,-1,0],[1,0,0],[0,0,1]]],"t":[[0,0,2]],"pontos":[[1,0,0],[0,1,0]]}"#.utf8))
    guard sampleObject.local(0)==[V(0,1,2),V(-1,0,2)],sampleObject.local(1).isEmpty else{exit(13)}
    let meshText=#"{"tipo":"objeto","estado":["medida","ausente"],"pontos":[[8,0,0]],"R":[[[1,0,0],[0,1,0],[0,0,1]],[[1,0,0],[0,1,0],[0,0,1]]],"t":[[0,0,3],[0,0,3]],"geometria":{"vertices":[[0,0,0],[1,0,0],[0,1,0]],"faces":[[0,1,2]],"R":[[[0,-1,0],[1,0,0],[0,0,1]],[[1,0,0],[0,1,0],[0,0,1]]],"t":[[1,0,2],[0,0,3]]}}"#
    let guide=try JSONDecoder().decode(Area.self,from:Data(meshText.utf8))
    let malformed=try JSONDecoder().decode(Area.self,from:Data(meshText.replacingOccurrences(of:"[0,1,2]",with:"[0,1,9999]").utf8))
    guard guide.local(0)==[V(1,0,2),V(1,1,2),V(0,0,2)],guide.local(1).isEmpty,malformed.local(0)==[V(8,0,3)] else{exit(47)}
    let edited=Studio();edited.base=SessionRecipe(edited,"test")
    guard !edited.marksChanged else{exit(48)}
    edited.tracking.unit="mm";edited.tracking.focal="35"
    guard edited.marksChanged else{exit(49)}
    edited.tracking.unit="auto"
    guard !edited.marksChanged else{exit(50)}
    edited.tracking.usesMap=true;edited.referenceSignature="sample"
    edited.base=SessionRecipe(edited,"test");edited.referenceSignature="changed"
    guard edited.marksChanged else{exit(51)}
    // Alinhamento: origem vai a zero, distâncias não mudam e o chão fica em Y = 0.
    let g=Align(tomada:0,estado:"escolhido",rotacao:[[1,0,0],[0,0,-1],[0,1,0]],origem:[1,2,3],plano:nil,aviso:nil)
    guard g.apply(V(1,2,3))==V.zero,g.apply(V(2,2,3))==V(1,0,0),g.apply(V(1,2,1))==V(0,2,0) else{print("Alinhamento");exit(10)}
    // Remover um alvo conserva os vínculos dos outros.
    let s=Studio();s.wishes=[Wish(id:"A"),Wish(id:"B"),Wish(id:"C",interage_com:1),Wish(id:"D",interage_com:0)];s.dropWish(0)
    guard s.wishes.map(\.interage_com)==[nil,0,nil],String(data:try JSONEncoder().encode(Wish(id:"A")),encoding:.utf8)=="{\"id\":\"A\"}" else{print("Alvos");exit(11)}
    let raw=#"{"pedido":{"id":"Corpo","lado":"esquerda","articulacao":"punho"},"candidatos":["Corpo"],"estado":"medida","id":"Corpo","pixels":[[1,2],null],"xyz":[[1,2,3],null],"distancia_px":[4.5,null]}"#
    let t=try JSONDecoder().decode(Target.self,from:Data(raw.utf8))
    guard t.pixel(0)==[1,2],t.pixel(1)==nil,t.place(0)==V(1,2,3),t.gap(0)==4.5,t.gap(1)==nil,t.pedido?.name==ui("Corpo, punho, esquerda", "Body, wrist, left"),t.pedido?.id=="Corpo",t.pedido?.lado=="esquerda" else{print("Leitura do alvo");exit(12)}
    guard let at=CommandLine.arguments.firstIndex(of:"--check"),CommandLine.arguments.count>at+1 else{print("ok");exit(0)}
    let d=try SceneData.read(URL(fileURLWithPath:CommandLine.arguments[at+1]))
    if CommandLine.arguments.contains("--verify-timing"){
     for i in 0..<d.quadros where d.index(at:d.time(i)) != i {exit(52)}
     print(d.quadros,d.time(d.quadros-1));exit(0)
    }
    if CommandLine.arguments.contains("--verify-locks"){
     var total=0,missing=0
     for a in d.areas.values{
      for lock in a.geometria?.fixos ?? []{
       for i in 0..<d.quadros where d.mundo.tomada[i]==lock.tomada && d.kind(a,i)=="fixo"{
        guard d.placed(a,i,retainOffscreen:true)==lock.vertices.map(vec) else{exit(31)}
        total+=1
        if a.local(i).isEmpty{missing+=1;guard d.placed(a,i).isEmpty else{exit(32)}}
       }
      }
     }
     print(total,missing);exit(total>0 ? 0:33)
    }
    for i in 0..<d.quadros{
     let p=V(0.1,0.2,2)
     guard let q=d.project(d.world(p,i),i),abs(q.x-0.5-d.focal_px*0.05/d.tamanho[0])<0.0001,d.areas["Superficie_1"]?.local(i).count==4 else{exit(2)}
    }
    guard let m=d.areas["Superficie_1"],d.kind(m,0)=="fixo",(0..<d.quadros).allSatisfy({d.placed(m,$0)==d.placed(m,0)}) else{print("Superfície não está fixa");exit(6)}
    print(d.quadros,d.areas["Cenario"]?.pontos?.count ?? 0);exit(0)
   }catch{print(error);exit(1)}
  }
  // Opção de linha de comando não reconhecida nunca abre janela.
  if CommandLine.arguments.dropFirst().contains(where:{$0.hasPrefix("--")}){print("Opção desconhecida");exit(64)}
 }
 // O estado mora no app, não na janela: fechar, minimizar ou reabrir mostra o mesmo trabalho.
 @NSApplicationDelegateAdaptor(Keeper.self) var keeper
 @StateObject var studio=Studio(restoring:true)
 private var editor:some View {Panel(s:studio).onAppear{keeper.studio=studio}}
 @ViewBuilder private var launchView:some View {
  switch packagedEngine {
  case .success(let engine?):
   Welcome(engine:engine){editor}
  case .success(nil):
   editor
  case .failure(let error):
   VStack(spacing:12){
    Text(ui("Não foi possível abrir o pacote do MOV.3D.","Could not open the MOV.3D package.")).font(.headline)
    Text(error.localizedDescription).textSelection(.enabled)
   }.padding(28).frame(maxWidth:.infinity,maxHeight:.infinity)
  }
 }
 var body:some Scene{Window(previewBuild ? "MOV.3D · Build \(buildNumber)" : "MOV.3D",id:"principal"){launchView}.defaultSize(width:1200,height:780)
 .commands {
  CommandMenu(ui("Apoiar", "Support")) {
   Button(ui("Apoiar o MOV.3D", "Support MOV.3D")) { NSWorkspace.shared.open(URL(string:"https://github.com/davisoare55/mov-to-3d#support")!) }
   Button(ui("Conhecer o LETR Pro", "Explore LETR Pro")) { NSWorkspace.shared.open(URL(string:"https://apps.apple.com/app/id6771157732")!) }
  }
 }
 }
}
final class Keeper:NSObject,NSApplicationDelegate {
 weak var studio:Studio?
 func applicationShouldTerminateAfterLastWindowClosed(_ app:NSApplication)->Bool{false}
 func applicationDidResignActive(_ n:Notification){studio?.remember()}
 func applicationShouldTerminate(_ app:NSApplication)->NSApplication.TerminateReply{
  guard let s=studio,s.busy || s.exporting else{return .terminateNow}
  let a=NSAlert()
  a.messageText=s.exporting ? ui("A cena ainda está sendo exportada.", "The scene is still exporting."):ui("O rastreio ainda está em andamento.", "Tracking is still running.")
  a.informativeText=ui("Sair agora cancela esse trabalho. Você pode fechar ou minimizar a janela que ele continua.", "Quitting now cancels this task. Close or minimize the window to keep it running.")
  a.addButton(withTitle:ui("Continuar trabalhando", "Keep working"));a.addButton(withTitle:ui("Sair mesmo assim", "Quit anyway"))
  return a.runModal() == .alertFirstButtonReturn ? .terminateCancel:.terminateNow
 }
 func applicationWillTerminate(_ n:Notification){
  guard let s=studio else{return}
  s.remember()
  if let t=s.job,t.isRunning{t.terminate()}
 }
}
/// O que estava aberto, para voltar igual depois de sair do app.
struct Session:Codable {
 var video:String,result:String?,start:Double,seconds:Double,frame:Int,recipe:SessionRecipe
 var pose:OrbitPose?,points:Bool?,gauss:Bool?,light:Bool?,actors:Bool?,surfaces:Bool?,compare:Bool?,mesh:Bool?,solo:Bool?,focus:Bool?,aligned:Bool?,selection:Set<String>?,target:String?,predictions:Bool?
 static let key="sessao"
}
extension Studio {
 func remember(){
  guard restoring else{return}
  let now=currentSession()
  if let bytes=try? JSONEncoder().encode(now){UserDefaults.standard.set(bytes,forKey:Session.key)}
 }
 func currentSession()->Session{
  Session(video:file.path,result:output?.path,start:start,seconds:seconds,frame:frame,recipe:SessionRecipe(self,""),pose:viewpoint,points:cloud,gauss:show4D,light:light4D,actors:actors,surfaces:surfaces,compare:compare4D,mesh:showMesh,solo:solo4D,focus:focus4D,aligned:aligned,selection:selected,target:who,predictions:showPredictions)
 }
 func recall()->Bool{
  guard let bytes=UserDefaults.standard.data(forKey:Session.key),let old=try? JSONDecoder().decode(Session.self,from:bytes) else{return false}
  let disk=FileManager.default,video=URL(fileURLWithPath:old.video)
  guard disk.fileExists(atPath:video.path) else{return false}
  let result=old.result.map{URL(fileURLWithPath:$0)}.flatMap{disk.fileExists(atPath:$0.path) ? $0:nil}
  load(video,result)
  guard file==video else{return false}
  if output==nil{
   start=max(0,min(old.start,total));seconds=min(old.seconds,total-start);reset()
   status=old.result==nil ? ui("Seu trabalho voltou como estava. Clique em Rastrear quando quiser.", "Session restored. Click Track when ready."):ui("O resultado salvo não está mais no lugar. Rastreie este trecho de novo.", "Saved result not found. Track this range again.")
  }
  let message=status
  old.recipe.apply(self);floor=old.recipe.floor
  if let light=old.light,light != light4D{light4D=light}
  if let pose=old.pose{viewpoint=pose}
  showMesh=old.mesh ?? showMesh;aligned=old.aligned ?? aligned
  if let scene=data{
   selected=(old.selection ?? []).intersection(scene.areas.keys)
   if let name=old.target,scene.areas[name] != nil{who=name}
  }
  actors=old.actors ?? actors;surfaces=old.surfaces ?? surfaces
  showPredictions=old.predictions ?? true
  if splats != nil{
   solo4D=old.solo ?? false;focus4D=old.focus ?? false
   cloud=old.points ?? cloud;show4D=old.gauss ?? show4D;compare4D=old.compare ?? compare4D
  }
  seek(old.frame);status=message
  undo?.removeAllActions();undoAvailable=false
  return true
 }
}



// TA4D0002, gravado por areas_splats.py. 19 Float32 por gaussiano: posição, covariância
// simétrica, RGB, opacidade, grupo, instante central, duração (0 = fixo) e velocidade.
// O bloco fixo vale para a tomada. O móvel é a faixa que pode estar viva no quadro.
final class SplatScene {
 struct Volume {
  let center:V,radius:Double
  // Amostragem só para enquadrar. A posição, o tamanho e a rotação de
  // cada elipsoide vêm do registro completo, inclusive durante arraste.
  init?(_ points:[V]){
   guard !points.isEmpty else{return nil}
   var low=V.zero,high=V.zero
   for k in 0..<3{
    let v=points.map{$0[k]}.sorted(),trim=v.count/100
    low[k]=v[trim];high[k]=v[v.count-1-trim]
   }
   center=(low+high)*0.5
   radius=max(0.0001,simd_length(high-low)*0.5)
  }
 }
 static let fields=19
 let bounds:[Volume?]
 let bytes:Data
 let index:[(Int,Int,Int,Int)]
 // Quantos dos fixos são inventados: o motor marca com grupo negativo o que a câmera não viu.
 let invented:[Int]
 static func url(_ result:URL,_ video:URL,light:Bool=false) throws ->URL{
  var key=SHA256()
  key.update(data:try Data(contentsOf:result))
  let attr=try FileManager.default.attributesOfItem(atPath:video.path)
  let size=(attr[.size] as? NSNumber)?.int64Value ?? 0
  let modified=(attr[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
  key.update(data:Data("\(video.standardizedFileURL.path)|\(size)|\(modified)".utf8))
  if light{key.update(data:Data("leve-2".utf8))}
  let name=key.finalize().map{String(format:"%02x",$0)}.joined()
  return support.appendingPathComponent("Splats.noindex/"+name+".ta4d")
 }
 init(_ result:URL,_ video:URL,_ n:Int,source:URL?=nil)throws{
  let url=try source ?? Self.url(result,video)
  let b=try Data(contentsOf:url,options:.mappedIfSafe)
  guard n>0,n<=b.count/16 else{throw CocoaError(.fileReadCorruptFile)}
  let head=44+n*16
  let digest=SHA256.hash(data:try Data(contentsOf:result))
  guard n>0,b.count>=head,(b.count-head)%(4*Self.fields)==0,
    b.prefix(8)==Data("TA4D0002".utf8),b[8..<40].elementsEqual(digest) else{throw CocoaError(.fileReadCorruptFile)}
  let total=(b.count-head)/(4*Self.fields)
  var list=[(Int,Int,Int,Int)]()
  try b.withUnsafeBytes{(p:UnsafeRawBufferPointer) in
   let v=p.bindMemory(to:UInt32.self)
   guard v[10]==n else{throw CocoaError(.fileReadCorruptFile)}
   for i in 0..<n{
    let j=11+4*i,x=Int(v[j]),y=Int(v[j+1]),u=Int(v[j+2]),w=Int(v[j+3])
    guard x+y<=total,u+w<=total,y+w<=500000 else{throw CocoaError(.fileReadCorruptFile)}
    list.append((x,y,u,w))
   }
  }
  var volumes=[Volume?](repeating:nil,count:n)
  try b.withUnsafeBytes{(p:UnsafeRawBufferPointer) in
   let raw=p.bindMemory(to:Float.self)
   var start=0
   while start<n{
    var end=start+1
    let (base,fixed,_,_)=list[start]
    while end<n && list[end].0==base && list[end].1==fixed{end+=1}
    var xyz=[V]()
    func add(_ offset:Int,_ count:Int,_ budget:Int){
     for j in stride(from:offset,to:offset+count,by:max(1,count/budget)){
      let k=11+4*n+Self.fields*j
      let v=V(Double(raw[k]),Double(raw[k+1]),Double(raw[k+2]))
      if v.x.isFinite && v.y.isFinite && v.z.isFinite && raw[k+12]>0{xyz.append(v)}
     }
    }
    add(base,fixed,4096)
    for i in start..<end{add(list[i].2,list[i].3,max(8,2048/(end-start)))}
    let volume=Volume(xyz)
    for i in start..<end where fixed+list[i].3>0{
     guard volume != nil else{throw CocoaError(.fileReadCorruptFile)}
     volumes[i]=volume
    }
    start=end
   }
  }
  guard volumes.contains(where:{$0 != nil}) else{throw CocoaError(.fileReadCorruptFile)}
  var made=[Int](repeating:0,count:n)
  b.withUnsafeBytes{(p:UnsafeRawBufferPointer) in
   let raw=p.bindMemory(to:Float.self)
   for i in 0..<n{
    if i>0 && list[i].0==list[i-1].0 && list[i].1==list[i-1].1{made[i]=made[i-1];continue}
    for j in list[i].0..<(list[i].0+list[i].1) where raw[11+4*n+Self.fields*j+13]<0{made[i]+=1}
   }
  }
  bounds=volumes;bytes=b;index=list;invented=made
 }
 struct Dot {
  var x,y,z,xx,xy,yy:Float
  var rgba:SIMD4<Float>
 }
 func focus(_ d:SceneData,_ f:Int,_ id:String)->(V,Double)?{
  guard let box=d.areas[id]?.caixas?.first(where:{$0.count==5 && $0[0]==Double(f)}) else{return nil}
  let r=d.mundo.rotacao_camera[f],o=vec(d.mundo.origem_camera[f]),lens=d.mundo.focal_px[f]
  let x=V(r[0][0],r[1][0],r[2][0]),y=V(r[0][1],r[1][1],r[2][1]),z=simd_cross(x,y)
  let u=(box[1]+box[3]-d.tamanho[0])/2,v=(box[2]+box[4]-d.tamanho[1])/2
  let w=max(4,(box[3]-box[1])*0.65),h=max(4,(box[4]-box[2])*0.65)
  let (_,_,start,count)=index[f]
  var hits=[Double]()
  bytes.withUnsafeBytes{(p:UnsafeRawBufferPointer) in
   let a=p.bindMemory(to:Float.self)
   for j in start..<(start+count){
    let k=11+4*index.count+Self.fields*j
    let dt=Float(f)-a[k+14]
    guard a[k+12]>0.05,abs(dt)<2*a[k+15] else{continue}
    let q=V(Double(a[k]+dt*a[k+16]),Double(a[k+1]+dt*a[k+17]),Double(a[k+2]+dt*a[k+18]))-o
    let depth=simd_dot(q,z)
    if depth>0 && abs(simd_dot(q,x)*lens/depth-u)<w && abs(simd_dot(q,y)*lens/depth-v)<h{hits.append(depth)}
   }
  }
  guard hits.count>=3 else{return nil}
  hits.sort()
  let depth=hits[hits.count/2]
  return (o+(z+x*(u/lens)+y*(v/lens))*depth,depth*max(0.08,12*max(w,h)/lens))
 }
 func image(_ frame:Int,_ size:CGSize,_ center:V,_ right:V,_ down:V,_ scale:Double,_ near:Double,whole:Bool=true)->CGImage?{
  guard index.indices.contains(frame),size.width>0,size.height>0 else{return nil}
  let (base,count,moving,live)=index[frame]
  guard count+live>0 else{return nil}
  let ratio=min(1,800/max(size.width,size.height))
  let w=max(1,Int(size.width*ratio)),h=max(1,Int(size.height*ratio))
  let ex=SIMD3<Float>(right),ey=SIMD3<Float>(down),ez=simd_cross(ex,ey)
  let origin=SIMD3<Float>(center),fx=Float(scale*Double(w)/size.width),fy=Float(scale*Double(h)/size.height)
  var dots=[Dot]();dots.reserveCapacity(count+live)
  bytes.withUnsafeBytes{(p:UnsafeRawBufferPointer) in
   let raw=p.bindMemory(to:Float.self)
   for range in [base..<base+count,moving..<moving+live]{
    for j in range{
     let k=11+index.count*4+j*Self.fields
     if !whole && raw[k+13]<0{continue}
     var alpha=raw[k+12],place=SIMD3(raw[k],raw[k+1],raw[k+2])
     if raw[k+15]>0{
      let d=Float(frame)-raw[k+14],life=raw[k+15]
      alpha*=expf(-0.5*d*d/(life*life))
      place+=SIMD3(raw[k+16],raw[k+17],raw[k+18])*d
     }
     guard alpha>0.01 else{continue}
     let v=place-origin
     let z=simd_dot(ez,v)
     guard z.isFinite,z>Float(near) else{continue}
     let dx=simd_dot(ex,v)/z,dy=simd_dot(ey,v)/z
     let x=dx*fx+Float(w-1)*0.5,y=dy*fy+Float(h-1)*0.5
     guard x > -64,x<Float(w+64),y > -64,y<Float(h+64) else{continue}
     let a=(ex-ez*dx)*(fx/z),b=(ey-ez*dy)*(fy/z)
     let m=simd_float3x3(columns:(SIMD3(raw[k+3],raw[k+4],raw[k+5]),SIMD3(raw[k+4],raw[k+6],raw[k+7]),SIMD3(raw[k+5],raw[k+7],raw[k+8])))
     let xx=simd_dot(a,m*a)+0.12,xy=simd_dot(a,m*b),yy=simd_dot(b,m*b)+0.12
     let rgba=SIMD4<Float>(raw[k+9],raw[k+10],raw[k+11],1)*alpha
     guard xx>0,yy>0,(xx*yy-xy*xy).isFinite,(xx*yy-xy*xy)>0,xx.isFinite,yy.isFinite,rgba.x.isFinite,rgba.y.isFinite,rgba.z.isFinite,rgba.w.isFinite,rgba.min()>=0,rgba.max()<=1 else{continue}
     dots.append(Dot(x:x,y:y,z:z,xx:xx,xy:xy,yy:yy,rgba:rgba))
    }
   }
  }
  dots.sort{$0.z<$1.z}
  var pixels=[SIMD4<Float>](repeating:.zero,count:w*h)
  for d in dots{
   // Limites da elipse para potência > -4,6, em cada eixo.
   let rx=min(64,sqrt(9.2*d.xx)),ry=min(64,sqrt(9.2*d.yy))
   let x0=max(0,Int(ceil(d.x-rx))),x1=min(w-1,Int(floor(d.x+rx)))
   let y0=max(0,Int(ceil(d.y-ry))),y1=min(h-1,Int(floor(d.y+ry)))
   if x0>x1 || y0>y1{continue}
   let inv = -0.5/(d.xx*d.yy-d.xy*d.xy)
   for y in y0...y1{
    let dy=Float(y)-d.y
    let c=d.xx*dy*dy,b=2*d.xy*dy
    for x in x0...x1{
     let i=y*w+x,rest=1-pixels[i].w
     if rest<0.005{continue}
     let dx=Float(x)-d.x
     let power=inv*((d.yy*dx-b)*dx+c)
     if power > -4.6{pixels[i]+=d.rgba*(rest*expf(min(0,power)))}
    }
   }
  }
  var data=Data(count:4*w*h)
  data.withUnsafeMutableBytes{(p:UnsafeMutableRawBufferPointer) in
   let out=p.bindMemory(to:UInt8.self)
   for i in pixels.indices{
    let v=pixels[i]*255
    for j in 0..<4{out[i*4+j]=UInt8(clamping:Int(v[j]))}
   }
  }
  guard let provider=CGDataProvider(data:data as CFData) else{return nil}
  return CGImage(width:w,height:h,bitsPerComponent:8,bitsPerPixel:32,bytesPerRow:4*w,space:CGColorSpaceCreateDeviceRGB(),bitmapInfo:CGBitmapInfo(rawValue:CGImageAlphaInfo.premultipliedLast.rawValue),provider:provider,decode:nil,shouldInterpolate:true,intent:.defaultIntent)
 }
}
