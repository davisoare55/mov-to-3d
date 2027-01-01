import simd
import SwiftUI
import Combine
import AVFoundation
import CoreImage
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
 .appendingPathComponent(Bundle.main.bundleIdentifier == "local.mov3d.mac7.multicam" ? "MOVto3D-Multicam7" : previewBuild ? "MOVto3D-Build\(buildNumber)-QA" : "MOVto3D")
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
 @State private var groups=[PackagedEngine.GroupInfo]()
 @State private var selected=Set<String>()
 @State private var progress=""
 @State private var failure:String?
 private func title(_ key:String)->String {
  switch key {
  case "face_landmarker.task": return ui("Rosto","Face")
  case "hand_landmarker.task": return ui("Mãos","Hands")
  case "pose_landmarker_heavy.task": return ui("Pose corporal","Body pose")
  case "geocalib-pinhole.tar": return ui("Calibração da câmera","Camera calibration")
  case "sam2.1_hiera_tiny.pt": return ui("Máscaras · SAM 2.1","Masks · SAM 2.1")
  case "da3-small": return ui("Profundidade · DA3","Depth · DA3")
  case "sam3d-body-6bit": return ui("Corpo e mãos · SAM 3D","Body and hands · SAM 3D")
  case "sam31-mlx": return ui("Objetos · SAM 3.1","Objects · SAM 3.1")
  default: return key
  }
 }
 private func mb(_ n:Int)->String {ByteCountFormatter.string(fromByteCount:Int64(n),countStyle:.decimal)}
 private func refresh() async {
  checking=true
  do {
   groups=try await Task.detached {try engine.modelGroups(in:support)}.value
   selected.formIntersection(groups.filter{$0.bytes>0}.map{$0.id})
  } catch {failure=error.localizedDescription}
  checking=false
 }
 private func download() async {
  defer {busy=false}
  let order=groups.filter{selected.contains($0.id)}
  do {
   for (index,item) in order.enumerated() {
    progress="\(index+1) / \(order.count)   ·   "+title(item.id)
    try await Task.detached {try engine.prepare(in:support,models:true,group:item.id)}.value
    selected.remove(item.id)
   }
  } catch {failure=progress+" — "+error.localizedDescription}
  await refresh()
 }
 var body:some View {
  VStack(alignment:.leading,spacing:13) {
   Text(ui("Modelos de rastreamento","Tracking models")).font(.headline)
   if checking { ProgressView(ui("Conferindo arquivos…","Checking files…")) }
   else if busy { ProgressView(progress) }
   else {
    ForEach(groups) { item in
     HStack {
      Toggle(title(item.id),isOn:Binding(get:{item.bytes==0 || selected.contains(item.id)},set:{on in
       if on {selected.insert(item.id)} else {selected.remove(item.id)}
      })).disabled(item.bytes==0)
      Spacer()
      Text(item.bytes==0 ? ui("Instalado","Installed") : mb(item.bytes)).foregroundStyle(.secondary)
      Text(mb(item.disk)).frame(width:85,alignment:.trailing)
     }
    }
    Divider()
    Text(ui("À direita, espaço estimado em disco. Alguns rastreios usam mais de um modelo.","Right column shows estimated disk space. Some tracking modes need multiple models.")).font(.caption).foregroundStyle(.secondary)
    if groups.contains(where:{$0.bytes>0}) {
     HStack{
      Button(ui("Base · rosto, mãos e pose","Base · face, hands and pose")){selected=Set(groups.filter{$0.bytes>0 && $0.id.hasSuffix(".task")}.map{$0.id})}
      Button(ui("Todos · automático","All · automatic")){selected=Set(groups.filter{$0.bytes>0}.map{$0.id})}
     }
     ModelConsent(accepted:$accepted)
    }
   }
   if let failure {Text(failure).foregroundColor(.orange).textSelection(.enabled)}
   HStack {
    Button(ui("Fechar","Close")){dismiss()}.disabled(busy)
    Spacer()
    if !checking && !busy && !selected.isEmpty {
     Button(ui("Baixar · ","Download · ")+mb(groups.filter{selected.contains($0.id)}.reduce(0){$0+$1.bytes})) {
      busy=true;failure=nil;Task {await download()}
     }.disabled(!accepted)
    }
   }
  }.padding(24).frame(width:520).interactiveDismissDisabled(busy).task {await refresh()}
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
    MOV3DMark().frame(width:195,height:50).accessibilityLabel("MOV.3D")
    if ready==nil || busy {
     ProgressView()
     Text(busy ? ui("Preparando o aplicativo…","Preparing the app…") : ui("Conferindo a instalação…","Checking the installation…"))
    } else {
     Text(ui("A configuração inicial precisa de internet e espaço livre.","First setup needs internet access and free space."))
     if let failure {Text(failure).foregroundColor(.orange).textSelection(.enabled)}
     Toggle(ui("Escolher modelos após a configuração","Choose models after setup"),isOn:$models)
     Text(ui("Você também pode baixar os modelos depois, em Modelos.",
             "You can also download the models later from Models.")).foregroundStyle(.secondary)
     Button(failure==nil ? ui("Continuar","Continue") : ui("Tentar novamente","Try again")) {
      busy=true;failure=nil
      let downloadModels=models
      Task {
       do {
        try await Task.detached {try engine.prepare(in:support)}.value
        ready=true;showModels=downloadModels
       } catch {
        failure=error.localizedDescription
       }
       busy=false
      }
     }.buttonStyle(.bordered)
    }
   }.padding(28).frame(maxWidth:.infinity,maxHeight:.infinity)
    .task {
     if ready==nil {
      models=false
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
 struct Grip:Decodable {let quadro:Int,R:M,t:[Double],suporte:Double?,fonte:String?}
 let apoio_mao:[Grip]?,continuidade:[Grip]?
 let plano_estimado:Set<Int>?,frente_2d:[[M]]?,base_visivel:[[M]]?,inclinacao_estimada:Set<Int>?
 // Image-space observation is independent of the rigid hand-constrained pose.
 let vista_recorte:M?
 let giro_recorte:[M]?
 let recorte_q6:[[M]]?, opacidade_q6:[Double]?
 let oclusores_2d:[[M]?]?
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
 struct Plane:Decodable {
  let origem:String?,pai:String?,relacao:String?,escala:String?,fixo_no_mapa:Bool?
  let marca_original:Bool?,metodo:String?
  let controles:[Int?]?
  let oclusores_2d:[[M]?]?
  func detail(_ index:Int)->String{
   var words=[String]()
   if let source=origem{words.append(plainName(source))}
   if metodo=="bordas"{words.append(ui("Bordas observadas","Observed edges"))}
   if let owner=pai{
    let how=relacao=="borda_compartilhada" ? ui("Borda comum","Shared edge"):ui("Dentro de","Inside")
    words.append(how+" · "+plainName(owner))
   }
   if fixo_no_mapa == true{words.append(ui("Fixo no mapa","Static in map"))}
   else{words.append(ui("Escala estimada","Estimated scale"))}
   if let values=controles,values.indices.contains(index),let n=values[index],n>0 {
    words.append(String(n)+ui(" controles"," checks"))
   }
   return words.joined(separator:" · ")
  }
 }
 let planar:Plane?
 struct LocalAnchor:Decodable {
  let origem:String?
  var confirmedSupport:Bool{origem=="apoio_estatico_confirmado"}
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

 struct Partial:Decodable {let vertices:M, faces:[[Int]], vertices_previstos:[Int]?,visivel_2d:[M]?}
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
 enum Keys:String,CodingKey {case planar,ancoras_locais,pontos2d,escala_previa,malha_parcial,validacao,geometria,continuidade,mhr,origem_rotacao,distancia_camera,caixas,fixo,ajuste_cenario,fator_apoio,tomada_por_ponto,tipo,R,t,vertices,pontos3d,inicio,estado,erro_px,pontos,centro,pontos_vivos,visivel}
 init(from decoder:Decoder)throws {
  let c=try decoder.container(keyedBy:Keys.self)
  planar=try? c.decode(Plane.self,forKey:.planar)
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
struct MultiCameraInfo:Decodable {
 let camera:Int,method:String,points:Int,frames:[Int]
 let error:String?,codec:String?,fps:Double?,offset:Double?,rate:Double?,matched:Int?,first:Int?
 let controls:[String:[[Double]]]?
 var label:String{
  if error != nil{return ui("Falha na leitura","Read failed")}
  switch method{
  case "audio":return ui("Áudio","Audio")
  case "visual":return ui("Movimento estimado","Estimated motion")
  case "timecode":return "Timecode"
  case "independent":return ui("Só cenário","Scene only")
  case "conflict":return ui("Tempos conflitantes","Time conflict")
  case "partial":return ui("Sincronia parcial","Partial sync")
  default:return ui("Sem sincronização","No sync")
  }
 }
}
struct SessionRecipe:Codable {
 var cameraIDs:[String]?
 var sceneOnly:Bool?
 let tracking:TrackingOptions?
 var mapDigest:String?
 var effective:TrackingOptions{
  let legacy=names.isEmpty && !face && !hands && !body && boxes.isEmpty && pins.isEmpty && deep
  return tracking ?? TrackingOptions(profile:legacy ? "auto":"manual")
 }
 func matches(_ old:SessionRecipe)->Bool{
  guard (cameraIDs ?? [])==(old.cameraIDs ?? []),(sceneOnly ?? false)==(old.sceneOnly ?? false),boxes==old.boxes,pins==old.pins,people==old.people,quality==old.quality,names==old.names,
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
  cameraIDs=s.cameraIDs.isEmpty ? nil:s.cameraIDs;sceneOnly=s.cameraIDs.isEmpty ? nil:s.sceneOnly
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
  s.restoreAngles(cameraIDs ?? [],sceneOnly ?? false)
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
 let multicam:[MultiCameraInfo]?
 struct Timing:Decodable {let segundos:[Double]}
 let tempo:Timing?
 func time(_ i:Int)->Double {
  if let t=tempo?.segundos,t.count==quadros,t.indices.contains(i){return t[i]}
  return Double(primeiro_quadro+i)/fps
 }
 func index(at t:Double)->Int {
  // PTS marks the start, not the middle, of a frame.
  guard let times=tempo?.segundos,times.count==quadros else{return Int((t*fps+1e-7).rounded(.down))-primeiro_quadro}
  var l=0,h=quadros
  while l<h{let m=(l+h)/2;if times[m]<=t+1e-9{l=m+1}else{h=m}}
  return max(0,l-1)
 }
 let studio:SessionRecipe?
 let alvos:[Target]?;let areas:[String:Area],mundo:World,quadros:Int,fps:Double,tamanho:[Double],focal_px:Double,primeiro_quadro:Int,avisos:[String]
 static func read(_ url:URL)throws->Self{
  let d=try JSONDecoder().decode(Self.self,from:Data(contentsOf:url))
  let n=d.quadros
  var seen=Set<Int>()
  for row in d.multicam ?? []{
   guard row.camera>=2,seen.insert(row.camera).inserted,row.points>=0,
    (0...Int.max/2).contains(row.first ?? 0),row.frames.isEmpty || row.frames.count==n,
    row.frames.allSatisfy({(-1...Int.max/2-1).contains($0)}) else{throw CocoaError(.fileReadCorruptFile)}
  }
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
  guard !a.confirmedSupport,a.entrada_estimada != true,a.vertices.count==16 else{return a}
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
   if let locked=guide.fixos?.first(where:{$0.tomada==mundo.tomada[i]}),kind(a,i)=="fixo" || locked.quadros_fora?.contains(i)==true{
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
let mint = Color(red:111/255,green:207/255,blue:189/255)
private let timeBlue=Color(red:94/255,green:163/255,blue:236/255)
private struct StudioButton:ButtonStyle {
 var primary=false
 @Environment(\.isEnabled) private var enabled
 func makeBody(configuration:Configuration)->some View {
  configuration.label.font(.system(size:12,weight:primary ? .semibold:.regular))
   .foregroundStyle(Color(white:primary ? 1:220/255)).padding(.horizontal,7).frame(minHeight:26)
   .background(RoundedRectangle(cornerRadius:3).fill(Color(white:configuration.isPressed ? 61/255:(primary ? 86/255:53/255))))
   .overlay(RoundedRectangle(cornerRadius:3).stroke(Color(white:primary ? 112/255:69/255),lineWidth:1))
   .opacity(enabled ? 1:0.48)
 }
}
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

// Only warm a small window after scrubbing settles. Keep original media and exports untouched.
final class ScrubCache {
 private let images=NSCache<NSNumber,NSImage>()
 private var pending:DispatchWorkItem?
 private var generator:AVAssetImageGenerator?
 private var generation=0
 init(){images.countLimit=24;images.totalCostLimit=32*1024*1024}
 func stop(){
  generation &+= 1;pending?.cancel();pending=nil
  generator?.cancelAllCGImageGeneration();generator=nil
 }
 func reset(){stop();images.removeAllObjects()}
 func image(_ time:CMTime)->NSImage?{images.object(forKey:NSNumber(value:time.seconds))}
 func warm(_ studio:Studio){
  stop()
  let token=generation
  let work=DispatchWorkItem{[weak self,weak studio] in
   guard let self,self.generation==token,let s=studio,!s.busy,!s.playing,!s.trimming,!s.seeking,
         let item=s.player.currentItem else{return}
   let indices=[0,-1,1,-2,2].map{s.frame+$0}.filter{(0..<s.frames).contains($0)}
   var targets=[NSValue]()
   for i in indices{
    let t=CMTime(seconds:s.previewTime(i),preferredTimescale:60000000)
    if self.image(t)==nil{targets.append(NSValue(time:t))}
   }
   guard !targets.isEmpty else{return}
   let g=AVAssetImageGenerator(asset:item.asset)
   self.generator=g;g.appliesPreferredTrackTransform=true;g.maximumSize=CGSize(width:960,height:960)
   g.requestedTimeToleranceBefore = .zero;g.requestedTimeToleranceAfter = .zero
   g.generateCGImagesAsynchronously(forTimes:targets){[weak self,weak studio] requested,image,actual,result,_ in
    guard result == .succeeded,let image,actual.seconds.isFinite else{return}
    DispatchQueue.main.async{
     guard let self,self.generation==token,let s=studio,
       s.previewIndex(actual.seconds)==s.previewIndex(requested.seconds) else{return}
     self.images.setObject(NSImage(cgImage:image,size:.zero),forKey:NSNumber(value:requested.seconds),cost:image.bytesPerRow*image.height)
    }
   }
  }
  pending=work;DispatchQueue.main.asyncAfter(deadline:.now()+0.18,execute:work)
 }
}
final class Studio:ObservableObject {
 let cache=ScrubCache()
 @Published private(set) var cached:NSImage?
 @Published var looping=UserDefaults.standard.bool(forKey:"previewLoop"){
  didSet{UserDefaults.standard.set(looping,forKey:"previewLoop")}
 }
 private var endToken:NSObjectProtocol?
 deinit{if let endToken{NotificationCenter.default.removeObserver(endToken)};if let observer{player.removeTimeObserver(observer)}}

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
 @Published var home=false
 @Published var cameraIDs=[String]()
 @Published var sceneOnly=false
 @Published var auxFiles=[String:URL]()
 func restoreAngles(_ ids:[String],_ independent:Bool){
  guard ids.count==Set(ids).count,ids.allSatisfy({Data(base64Encoded:$0)?.count==32}) else{cameraIDs=[];auxFiles=[:];sceneOnly=false;return}
  cameraIDs=ids;sceneOnly=independent
  auxFiles=auxFiles.filter{ids.contains($0.key)}
  for id in ids where auxFiles[id]==nil{
   if let path=UserDefaults.standard.string(forKey:"mov3d.angle."+id){
    let url=URL(fileURLWithPath:path)
    if (try? SessionRecipe.digest(url))==id{auxFiles[id]=url}
   }
  }
 }
 func addAngles(_ urls:[URL]){
  let main=try? SessionRecipe.digest(file)
  for url in urls{
   guard let id=try? SessionRecipe.digest(url),id != main,!cameraIDs.contains(id),
         AVURLAsset(url:url).tracks(withMediaType:.video).first != nil else{
    status=ui("Vídeo repetido ou ilegível ignorado.","Duplicate or unreadable clip skipped.");continue
   }
   cameraIDs.append(id);auxFiles[id]=url
   UserDefaults.standard.set(url.path,forKey:"mov3d.angle."+id)
  }
  if !cameraIDs.isEmpty{tracking.maps=true;deep=true}
 }
 func pickAngles(_ opening:Bool){
  guard !busy else{return}
  pause()
  let p=NSOpenPanel();p.allowedContentTypes=[.movie,.video];p.allowsMultipleSelection=true
  p.message=opening ? ui("Selecione dois ou mais vídeos da cena.","Select two or more clips of the scene."):ui("Selecione os outros ângulos.","Select additional angles.")
  guard p.runModal() == .OK else{return}
  var urls=p.urls
  if opening{
   guard urls.count>=2 else{status=ui("Selecione pelo menos dois vídeos.","Select at least two clips.");return}
   let dialog=NSAlert();dialog.messageText=ui("Qual é a câmera principal?","Which is the main camera?")
   dialog.informativeText=ui("A timeline e a exportação seguem este vídeo.","This video sets the timeline and export.")
   let menu=NSPopUpButton(frame:NSRect(x:0,y:0,width:340,height:26))
   for (i,u) in urls.enumerated(){menu.addItem(withTitle:"\(i+1) · "+u.lastPathComponent)}
   dialog.accessoryView=menu
   dialog.addButton(withTitle:ui("Abrir","Open"));dialog.addButton(withTitle:ui("Cancelar","Cancel"))
   guard dialog.runModal() == .alertFirstButtonReturn else{return}
   let chosen=urls.remove(at:menu.indexOfSelectedItem)
   load(chosen);guard file==chosen else{return}
  }
  addAngles(urls)
 }
 @Published var projectURL:URL?
 @Published var hud=false
 @Published var still:NSImage?
 @Published var strip=[Int:NSImage]()   // miniaturas do vídeo inteiro, na régua do trecho
 @Published var trimming=false           // arrastando a régua: o vídeo mostra a ponta, sem as guias
 let player=AVPlayer()
 private var pixels:AVPlayerItemVideoOutput?
 private let previewContext=CIContext(options:[.cacheIntermediates:false])
 private var orientation=CGAffineTransform.identity
 struct Presented {let index:Int;let image:CGImage}
 @Published private(set) var presented:Presented?
 private func installPreview(_ item:AVPlayerItem){
  presented=nil
  let output=AVPlayerItemVideoOutput(pixelBufferAttributes:nil)
  orientation=item.asset.tracks(withMediaType:.video).first?.preferredTransform ?? .identity
  item.add(output);pixels=output
  player.replaceCurrentItem(with:item)
 }
 // The guide and its background share one render transaction and one decoder PTS.
 func present(_ time:CMTime,expected:Int?=nil){
  guard data != nil,!trimming,let output=pixels,time.isNumeric,
        output.hasNewPixelBuffer(forItemTime:time) else{return}
  var pts=CMTime.invalid
  guard let buffer=output.copyPixelBuffer(forItemTime:time,itemTimeForDisplay:&pts),pts.isNumeric else{return}
  let i=previewIndex(pts.seconds)
  guard (0..<frames).contains(i),expected == nil || expected==i else{return}
  // Track transforms use top-left coordinates, Core Image uses bottom-left.
  let flip=CGAffineTransform(scaleX:1,y:-1)
  let image=CIImage(cvPixelBuffer:buffer).transformed(by:flip.concatenating(orientation).concatenating(flip))
  guard let cg=previewContext.createCGImage(image,from:image.extent) else{return}
  presented=Presented(index:i,image:cg)
 }
 @Published var data:SceneData?; @Published var file=URL(fileURLWithPath:"/dev/null"); @Published var output:URL? {didSet{hud=false;mesh=output.flatMap{url in data?.areas["Corpo"]?.mhr.flatMap{BodyMesh(url.deletingLastPathComponent().appendingPathComponent(($0.arquivo as NSString).lastPathComponent))}};reloadSplats()}}; @Published var frame=0; @Published var frames=150; @Published var fps=30.0; @Published var start=0.0; @Published var total=5.0; @Published var ratio=16.0/9
 @Published var exporting=false
 @Published var busy=false; @Published var status=""; @Published var playing=false; @Published var orbit=false; @Published var people=1; @Published var names=""; @Published var quality="leve"; @Published var seconds=5.0
 @Published var face=false; @Published var hands=false; @Published var body=false; @Published var autoCycle=false; @Published var fineDepth=false; @Published var deep=true; @Published var mark: CGRect?; @Published var point:CGPoint?; @Published var tool=0; @Published var cloud=true; @Published var surfaces=true; @Published var actors=true; @Published var showPredictions=true
 @Published var selected=Set<String>()
 @Published var hiddenLayers=Set<String>()
 @Published var swatches=[String:Int]()
 @Published var corners=[CGPoint]()
 @Published var trails=false
 @Published var manual=false
 var backupActive=false
 var lastBackup:Data?
 var backupDirty=false
 var backupFailed=false
 var backupPending:DispatchWorkItem?
 static let recovery=support.appendingPathComponent("Recovery.noindex/Auto.mov3d")
 func applyDisplay(_ old:Session){
  swatches=(old.colors ?? [:]).filter{(0..<layerPalette.count).contains($0.value)}
  trails=old.trails ?? false
  let pts=old.corners ?? []
  corners=pts.count<=4 && pts.allSatisfy{(0...1).contains($0.x) && (0...1).contains($0.y)} ? pts:[]
 }
 func ink(_ key:String)->Color?{swatches[key].flatMap{layerPalette.indices.contains($0) ? layerPalette[$0]:nil}}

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
   guard let a=d.areas[id],a.planar==nil,["superficie","ponto"].contains(a.tipo) else{continue}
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
  let oldCorners=corners,oldColors=swatches,oldTrails=trails
  let oldProject=projectURL,oldHidden=hiddenLayers,oldHUD=hud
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
    s.cache.reset();s.cached=nil
    s.installPreview(AVPlayerItem(url:oldFile));s.shots()
   }
   settings.apply(s);s.mapReference=oldMap
   s.start=t;s.seconds=length;s.frames=n;s.fps=rate;s.data=oldData;s.output=url;s.base=args;s.projectURL=oldProject;s.hiddenLayers=oldHidden;s.hud=oldHUD
   s.corners=oldCorners;s.swatches=oldColors;s.trails=oldTrails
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
 func peek(_ f:Int){
  let i=max(0,min(length-1,f)),local=i-first
  if let d=data,(0..<d.quadros).contains(local){requestPreview(previewTime(local))}
  else{requestPreview((Double(i)+0.25)/fps)}
 }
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
  if t != start{corners=[]}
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
  for (id,a) in d.areas where !hiddenLayers.contains(id) && a.tipo != "camera" && a.tipo != "cenario"{
   let q=d.placed(a,frame).compactMap{d.project($0,frame)}
   let distances=q.map{hypot($0.x*size.width-pos.x,$0.y*size.height-pos.y)}
   if let dist=distances.min(),dist<=18{hits.append((id,dist))}
  }
  hits.sort{$0.1<$1.1}
  if hits.isEmpty{   // fora dos pontos: vale a caixa do objeto ou o contorno do alvo neste quadro
   let x=pos.x/size.width*d.tamanho[0],y=pos.y/size.height*d.tamanho[1]
   for (id,a) in d.areas where !hiddenLayers.contains(id) && a.tipo != "camera" && a.tipo != "cenario"{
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
 @Published private(set) var seeking=false
 @Published private(set) var confirmedFrame:Int?
 var renderFrame:Int?{
  if still != nil || (cached != nil && !trimming){return frame}
  if trimming{return nil}
  if let pair=visiblePair{return pair.index}
  if data == nil{return seeking ? confirmedFrame:frame}
  return seeking || playing ? nil:frame
 }
 var visiblePair:Presented?{
  guard data != nil,still==nil,cached==nil,!trimming,let pair=presented,
        playing || seeking || pair.index==frame else{return nil}
  return pair
 }
 private var wantedTime=CMTime.zero
 private var seekSerial=0
 private var activeSeek:Int?
 private weak var seekItem:AVPlayerItem?
 var showGuides:Bool{still != nil || (!trimming && !seeking)}
 func previewTime(_ i:Int)->Double{
  let t=data?.time(i) ?? (start+Double(i)/fps)
  let end=i+1<frames ? (data?.time(i+1) ?? start+Double(i+1)/fps) : min(total,t+1/fps)
  return t+min(0.001,max(0,end-t)*0.25)
 }
 // One seek in flight. Drag events replace the destination, never queue old frames.
 private func requestPreview(_ seconds:Double){
  guard let item=player.currentItem else{return}
  let time=CMTime(seconds:min(max(0,total-0.000001),max(0,seconds)),preferredTimescale:60000000)
  if activeSeek != nil && item === seekItem && wantedTime==time{return}
  cache.stop();cached=trimming ? nil:cache.image(time)
  wantedTime=time;seekSerial &+= 1
  if !seeking || item !== seekItem{
   confirmedFrame=nil
   seeking=true
  }
  if activeSeek == nil || item !== seekItem{issuePreview(item)}
 }
 private func issuePreview(_ item:AVPlayerItem){
  let serial=seekSerial
  activeSeek=serial;seekItem=item
  player.seek(to:wantedTime,toleranceBefore:.zero,toleranceAfter:.zero){[weak self,weak item] done in
   DispatchQueue.main.async{
    guard let s=self,s.activeSeek==serial else{return}
    s.activeSeek=nil
    guard let item,item === s.player.currentItem else{s.cached=nil;s.seeking=false;return}
    if serial != s.seekSerial{
     // The slider may have moved again. Only paint the decoded position.
     let t=s.player.currentTime().seconds
     if done,t.isFinite,t>=s.start,t<s.start+s.seconds,!s.trimming{
      let i=s.previewIndex(t)
      s.confirmedFrame=(0..<s.frames).contains(i) ? i:nil
     }else{s.confirmedFrame=nil}
     s.issuePreview(item);return
    }
    if !done{
     s.pause()
     let t=s.player.currentTime().seconds
     if t.isFinite{s.frame=max(0,min(s.frames-1,s.previewIndex(t)))}
     s.status=ui("Não consegui mostrar o quadro solicitado.","Could not display the requested frame.")
    }
    if done{s.present(s.wantedTime,expected:s.frame)}
    s.cached=nil;s.seeking=false
    if s.playing{s.player.play()}else if done{ s.cache.warm(s) }
   }
  }
 }
 func previewIndex(_ t:Double)->Int{
  data?.index(at:t) ?? Int(((t-start)*fps+1e-7).rounded(.down))
 }
 func advancePreview(_ t:Double,ended:Bool=false){
  guard playing,!seeking,t.isFinite else{return}
  let f=previewIndex(t)
  if ended || t>=min(total,start+seconds)-1e-8 || f>=frames{
   pause()
   if looping && frames>1{seek(0);playing=true;if !seeking{player.play()}}
   else{seek(frames-1)}
  }else if f>=0 && f != frame{frame=f}
 }
 var restoring=false,saver:Any?
 init(restoring:Bool=false,readArguments:Bool=true){
  player.isMuted=true
  defer{
   if restoring{
    self.restoring=true
    saver=objectWillChange.debounce(for:.seconds(1),scheduler:RunLoop.main).sink{[weak self] _ in self?.remember()}
   }
  }
  endToken=NotificationCenter.default.addObserver(forName:AVPlayerItem.didPlayToEndTimeNotification,object:nil,queue:.main){[weak self] note in
   guard let s=self,let item=note.object as? AVPlayerItem,item === s.player.currentItem,
         item.currentTime().seconds>=s.total-0.001 else{return}
   s.advancePreview(s.total,ended:true)
  }
  observer=player.addPeriodicTimeObserver(forInterval:CMTime(value:1,timescale:120),queue:.main){[weak self] _ in
   guard let s=self,s.playing,!s.seeking else{return}
   // Read the current player clock even if an older callback waited on the main queue.
   let time=s.player.currentTime()
   s.present(time)
   s.advancePreview(time.seconds)
  }
  let args=CommandLine.arguments
  if readArguments && (args.count==4 || args.count==5 || (args.count==7 && args[5]=="-base4D")) && args[1]=="-abrirResultado" {
   load(URL(fileURLWithPath:args[2]),URL(fileURLWithPath:args[3]))
   if data != nil {if args.count>=5,let n=Int(args[4]),n>=0,n<frames{seek(n)};return}
  }
  if restoring && recall(){return}
  status=ui("Abra um vídeo para começar.", "Open a video to start.")
 }
 func pause(){
  player.pause()
  if playing && !seeking{
   let t=player.currentTime().seconds
   if t.isFinite{frame=max(0,min(frames-1,previewIndex(t)))}
  }
  playing=false
 }
 func seek(_ i:Int){
  if playing{pause()}
  frame=max(0,min(frames-1,i))
  requestPreview(previewTime(frame))
 }
 func toggle(){
  if playing{pause();return}
  cache.stop()
  if frame==frames-1{seek(0)}
  playing=true
  if !seeking{player.play()}
 }
 func reset(){pause();motion=[:];data=nil;output=nil;clearMarks();selected=[];hiddenLayers=[];tool=0;orbit=false;wishes=[];edited=false;candidates=[];who="";side="";joint="";link = -1;floor="auto";base=nil;frames=max(1,Int((min(seconds,total-start)*fps).rounded()));seek(0)}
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
  cache.reset();cached=nil;backupFailed=false;corners=[];swatches=[:];trails=false
  restoreAngles([],false)
  projectURL=nil;home=false;file=url;start=0;total=asset.duration.seconds;seconds=total;installPreview(AVPlayerItem(asset:asset));reset();shots();status=ui("Escolha o trecho e clique em Rastrear.", "Choose a range and click Track.")
  if let u=result{read(u,initial:true)}
  RecentVideo.save(self)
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
   fps=d.fps;start=d.time(0);frames=d.quadros;seconds=min(total-start,d.time(frames-1)-start+1/fps);clearMarks();selected=[];hiddenLayers=[];tool=0;seek(0);status=d.avisos.map(diagnostic).joined(separator:" · ")
   RecentVideo.save(self)
   if let r=d.studio{
    r.apply(self);base=r
    if r.floor=="nao" || r.floor=="auto" || d.areas[r.floor]?.tipo=="superficie"{floor=r.floor}
   }else{restoreAngles([],false);status=ui("Resultado carregado sem ajustes salvos. Para editar, selecione o trecho e rastreie novamente.", "No saved settings for this older result. Mark the range and track again to edit it.")}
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
 @Published var orbitalFill=2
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
  // Keep the original legible. A reconstructed texture can ghost across the
  // subject. Saved projects restore their explicit overlay choice afterwards.
  compare4D=false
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
  if case .success(.some)=packagedEngine {
   var needed=["face_landmarker.task","hand_landmarker.task"]
   if args.contains("corpo") || args.contains("--automatico") || recipe.people>1 {needed.append("pose_landmarker_heavy.task")}
   if recipe.deep || args.contains("--automatico") || options.usesMap {needed.append("da3-small/model.safetensors")}
   if args.contains("--automatico") {needed += ["sam31-mlx/model.safetensors","sam2.1_hiera_tiny.pt","sam3d-body-6bit/model.safetensors"]}
   let absent=needed.filter{!FileManager.default.fileExists(atPath:support.appendingPathComponent("models").appendingPathComponent($0).path)}
   if !absent.isEmpty {status=ui("Abra Modelos e baixe os itens necessários: ","Open Models and download the missing items: ")+absent.map{String($0.split(separator:"/")[0])}.joined(separator:", ");return}
  }
  if options.usesMap && options.maps{
   guard let url=mapReference,let digest=try? Self.mapHash(url),digest==recipe.mapDigest else{
    status=ui("Selecione novamente o mapa original ou retire a referência para rastrear sem ela.","Reselect the original map or remove the reference to track without it.");return
   }
   args+=["--referencia",url.path]
  }
  if !cameraIDs.isEmpty{
   guard options.maps,recipe.deep else{status=ui("Ative mapas e profundidade para usar várias câmeras.","Enable maps and depth for multicam.");return}
   for id in cameraIDs{
    guard let url=auxFiles[id],(try? SessionRecipe.digest(url))==id else{status=ui("Remova a câmera ausente e adicione o vídeo novamente.","Remove the missing camera and add the clip again.");return}
    args+=["--camera-extra",url.path]
   }
   if sceneOnly{args+=["--somente-cenario"]}
  }
  let snapshot=recipe
  for b in recipe.boxes{let m=b.rect;args+=["--superficie","\(b.frame):\(m.minX),\(m.minY),\(m.width),\(m.height)"]}
  for p in recipe.pins{args+=["--ponto","\(p.frame):\(p.position.x),\(p.position.y)"]}
  args+=["--chao",refine || !ground.hasPrefix("Superficie") ? ground:"auto"]
  if refine{for key in motion.keys.sorted(){if let mode=motion[key],["fixo","movel"].contains(mode),!key.hasPrefix("-"){args+=["--movimento",key+"="+mode]}}}
  if refine{for w in wishes{if let j=try? JSONEncoder().encode(w),let t=String(data:j,encoding:.utf8){args+=["--alvo",t]}}}
  let task=Process();task.executableURL=root.appendingPathComponent(".venv/bin/python");task.arguments=args;task.currentDirectoryURL=root
  var env=workerEnvironment()
  // Finder does not include Homebrew tools needed by auxiliary camera workers.
  env["PATH"]="/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin"
  env["PYTHONUNBUFFERED"]="1";env["TRACK_STUDIO_PROGRESS"]="1";task.environment=env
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
 let known=["Bottle":"Garrafa","Cup":"Copo","Ball":"Bola","Book":"Livro","Laptop":"Notebook","Box":"Caixa","Bag":"Bolsa","Microphone":"Microfone","Car":"Carro","Toy":"Brinquedo","Tool":"Ferramenta","Camera":"Câmera","Cenario":"Cenário","Head":"Cabeça","Hand":"Mão","Can":"Lata","Leg":"Perna","Phone":"Celular","Cell":"Celular","Person":"Pessoa","Mao":"Mão (dedos)","Rosto":"Rosto","Corpo":"Corpo","Ponto":"Ponto","Superficie":"Plano","Plano":"Plano 3D","Subplano":"Subplano"]
 guard let name=portuguese ? known[base] : (["Cenario":"Scene","Mao":"Hand (fingers)","Rosto":"Face","Corpo":"Body","Ponto":"Point","Superficie":"Plane","Plano":"3D plane","Subplano":"Subplane"][base] ?? (known[base] == nil ? nil : base)) else{return k.replacingOccurrences(of:"_",with:" ")}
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
   if forecast,let row=a.geometria?.continuidade?.first(where:{$0.quadro==frame}),let score=row.suporte,score.isFinite{
    let source=row.fonte=="retorno_verificado" ? ui("Retorno confirmado","Confirmed return"):ui("Saída prevista","Predicted exit")
    Text(ui("Estimada","Estimated")+" · "+source+" · "+String(format:ui("apoio %.2f","support %.2f"),score)).foregroundColor(.orange)
     .help(ui("Índice relativo do apoio ao movimento de 0 a 1. A posição oculta continua estimada.","Relative motion support from 0 to 1. The hidden position remains an estimate."))
   }else{Text(plainState[tag] ?? tag).foregroundColor(forecast ? .orange:.secondary)}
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
 @State private var cameraScale=1.0
 @State private var pivot=UnitPoint.center

 @GestureState var box:CGRect?=nil
 func draw(_ ctx:inout GraphicsContext,_ size:CGSize,_ a:Double,_ b:Double,_ zoom:Double){
  let w=size.width,h=size.height
  if !orbit,let pair=s.visiblePair{
   ctx.draw(Image(decorative:pair.image,scale:1),in:CGRect(origin:.zero,size:size))
  }
  guard let f=s.renderFrame,let d=s.data,(0..<d.quadros).contains(f) else{return}
  let shot=d.mundo.tomada[f],ids=d.areas["Cenario"]?.tomada_por_ponto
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
  // In filmed view the camera stays fixed. Shift the principal point of both projections.
  let shift=filmed ? CGPoint(x:s.viewpoint.panX ?? 0,y:s.viewpoint.panY ?? 0):.zero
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
   return CGPoint(x:w/2+simd_dot(ex,v)*lens/z+shift.x*w,y:h/2+simd_dot(ey,v)*lens/z+shift.y*h)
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
  if !orbit && s.hud {
   ctx.fill(Path(CGRect(origin:.zero,size:size)),with:.color(.black.opacity(0.96)))
   let light=Color(red:0.79,green:0.89,blue:1)
   var grid=Path()
   let step=max(12,min(w,h)/18)
   for x in stride(from:CGFloat.zero,through:w,by:step) {grid.move(to:CGPoint(x:x,y:0));grid.addLine(to:CGPoint(x:x,y:h))}
   for y in stride(from:0.0,through:Double(h),by:Double(step)) {grid.move(to:CGPoint(x:0,y:y));grid.addLine(to:CGPoint(x:w,y:y))}
   ctx.stroke(grid,with:.color(light.opacity(0.095)),lineWidth:0.5)
   if !s.hiddenLayers.contains("Cenario"){dots(points,light.opacity(0.32),0.8)}
   if !s.hiddenLayers.contains("Corpo"),let mesh=s.mesh,let index=mesh.frames[f] {
    var particles=Path()
    let r=max(0.45,min(w,h)/690)
    for j in 0..<18439 {
     let k=(index*18439+j)*3
     let v=V(Double(mesh.vertices[k]),Double(mesh.vertices[k+1]),Double(mesh.vertices[k+2])*d.focal_px/d.mundo.focal_px[f])
     if let q=screen(d.world(v,f)),q.x>=0,q.x<w,q.y>=0,q.y<h {
      particles.addRect(CGRect(x:q.x-r,y:q.y-r,width:2*r,height:2*r))
     }
    }
    ctx.fill(particles,with:.color(light.opacity(0.94)))
   }
   let label=String(format:"F %05d    %.2f s    %.0f px",f+d.primeiro_quadro,d.time(f),d.mundo.focal_px[f])
   ctx.draw(Text(label).font(.system(size:10,design:.monospaced)).foregroundColor(light),at:CGPoint(x:12,y:14),anchor:.leading)
   return
  }
  if !s.hiddenLayers.contains("Cenario"),!card,let scene=s.splats,s.show4D,orbit || s.compare4D{
   if let img=scene.image(f,size,origin,ex,ey,lens,orbit && !filmed ? orbitDistance*0.015:0.0001,whole:s.whole4D,shift:shift,sides:orbit && !filmed ? s.orbitalFill:0){
    var layer=ctx;layer.opacity=orbit ? 1:0.65
    layer.draw(Image(decorative:img,scale:1),in:CGRect(origin:.zero,size:size))
   }
  }
  if !s.hiddenLayers.contains("Cenario") && s.solo4D && s.show4D && s.splats?.bounds[f] != nil{return}
  if !s.hiddenLayers.contains("Cenario") && !card && (s.cloud || (orbit && s.splats != nil && volume==nil)){dots(points,s.ink("Cenario") ?? Color(red:127/255,green:240/255,blue:216/255).opacity(0.82),1.6)}
  if s.surfaces{for plane in d.mundo.planos_origem ?? [] where !s.hiddenLayers.contains(plane.area) && plane.tomada==shot && d.areas[plane.area].flatMap({d.kind($0,f)}) != "fixo" && (s.selected.isEmpty || s.selected.contains(plane.area)){line(plane.vertices.map(vec),.white.opacity(0.55),true)}}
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
   if !s.hiddenLayers.contains(where:{d.areas[$0]?.tipo=="camera"}) && !card && (volume == nil || abs(sin(a))+abs(sin(b))>0.12){
   let camera=vec(d.mundo.origem_camera[f])
   let dx=d.tamanho[0]/(2*d.mundo.focal_px[f]),dy=d.tamanho[1]/(2*d.mundo.focal_px[f])
   let corners=[V(-dx,-dy,1),V(dx,-dy,1),V(dx,dy,1),V(-dx,dy,1)].map{d.world($0*r,f)}
   for p in corners{line([camera,p],.orange)}
   line(corners,.orange,true);line(d.mundo.origem_camera.enumerated().compactMap{j,v in d.mundo.tomada[j]==shot ? vec(v):nil},.orange)
  }
  }
  func contourPath(_ polygons:[M])->Path{
   var path=Path()
   if !orbit{
    for polygon in polygons where polygon.count>=3 && polygon.allSatisfy({$0.count==2 && $0.allSatisfy({$0>=0 && $0<=1})}){
     path.addLines(polygon.map{CGPoint(x:$0[0]*w,y:$0[1]*h)});path.closeSubpath()
    }
   }
   return path
  }
  func silhouette(_ shapes:[[M]]?)->Path{
   guard let rows=shapes,rows.indices.contains(f) else{return Path()}
   return contourPath(rows[f])
  }
  // Ordem de composição estável entre processos, inclusive nos recortes.
  let orderedIDs=d.areas.keys.sorted()
  var badges:[(text:GraphicsContext.ResolvedText,point:CGPoint,bounds:CGRect)]=[]
  var foreground=Path(),handMask=Path()
  // Collect replacements and occluders in the same stable pass. A hidden
  // replacement must leave its source selectable and visible.
  var refinedMarks=Set<String>()
  if s.selected.isEmpty && (!orbit || s.surfaces){
   for name in orderedIDs{
    guard let obj=d.areas[name] else{continue}
    if s.surfaces,!s.hiddenLayers.contains(name),obj.tipo=="superficie",
       let plane=obj.planar,plane.marca_original==true,let source=plane.origem,
       source != name,d.areas[source]?.tipo=="superficie",d.areas[source]?.planar==nil,
       obj.local(f).count==4{refinedMarks.insert(source)}
    if orbit{continue}
    foreground.addPath(silhouette(obj.geometria?.frente_2d))
    if name.hasPrefix("Hand_"),let samples=obj.malha_parcial,samples.indices.contains(f),
       let polygons=samples[f]?.visivel_2d{handMask.addPath(contourPath(polygons))}
   }
  }
  if !s.hiddenLayers.contains("Corpo"),s.showMesh,let mesh=s.mesh,let index=mesh.frames[f],s.selected.isEmpty || s.selected.contains("Corpo"){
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
    if !orbit{
     guard v.z>0.0001 else{return nil}
     let scale=d.mundo.focal_px[f]/v.z
     let x=0.5+v.x*scale/d.tamanho[0],y=0.5+v.y*scale/d.tamanho[1]
     guard x >= -1,x<=2,y >= -1,y<=2 else{return nil}
     return CGPoint(x:x*w,y:y*h)
    }
    return screen(mul(d.mundo.rotacao_camera[f],v)+vec(d.mundo.origem_camera[f]))
   }
   let trianglesPath=CGMutablePath()
   for k in stride(from:0,to:mesh.triangles.count,by:3){
    guard let a=pts[Int(mesh.triangles[k])],let b=pts[Int(mesh.triangles[k+1])],let c=pts[Int(mesh.triangles[k+2])] else{continue}
    guard (b.x-a.x)*(c.y-a.y) > (b.y-a.y)*(c.x-a.x) else{continue}
    trianglesPath.move(to:a);trianglesPath.addLine(to:b);trianglesPath.addLine(to:c);trianglesPath.closeSubpath()
   }
   let surface=Path(trianglesPath)
   var skinContext=ctx
   if !foreground.isEmpty{skinContext.clip(to:foreground,options:.inverse)}
   skinContext.fill(surface,with:.color(.mint.opacity(0.36)))
   skinContext.stroke(surface,with:.color(.mint.opacity(0.42)),lineWidth:0.35)
  }
  if orbit,s.actors,!s.hiddenLayers.contains("Corpo"),!s.marksChanged{
   for camera in d.multicam ?? []{
    if let rows=camera.controls?[String(f)]{
     dots(rows.compactMap{$0.count==4 ? V($0[1],$0[2],$0[3]):nil},.yellow,2.2)
    }
   }
  }
  for id in orderedIDs where !refinedMarks.contains(id) && !s.hiddenLayers.contains(id) && (s.selected.isEmpty || s.selected.contains(id)){
   guard let area=d.areas[id],area.tipo != "camera",area.tipo != "cenario" else{continue}
   if let anchor=d.sceneAnchor(area,f){
    if anchor.confirmedSupport{
     let j=f-(area.inicio ?? 0)
     if !s.actors || (!orbit && (area.estado?.indices.contains(j) != true || area.estado?[j]=="ausente")){continue}
     let projected=anchor.points(f,orbit:orbit).map(screen)
     var guide=Path()
     for face in anchor.faces{
      for (i,j) in zip(face,face.dropFirst()+[face[0]]){
       if let a=projected[i],let b=projected[j]{guide.move(to:a);guide.addLine(to:b)}
      }
     }
     var layer=ctx
     if !orbit && s.selected.isEmpty{
      if !handMask.isEmpty{layer.clip(to:handMask,options:.inverse)}
      for name in orderedIDs where name != id{
       guard let obj=d.areas[name],obj.geometria?.vertices.count==96 else{continue}
       let mask=silhouette(obj.geometria?.frente_2d)
       if !mask.isEmpty{layer.clip(to:mask,options:.inverse)}
      }
     }
     layer.stroke(guide,with:.color(s.ink(id) ?? .purple),lineWidth:1.25)
     continue
    }
    if s.actors && (orbit || s.showPredictions){
     let points=anchor.points(f,orbit:orbit)
     for face in anchor.faces {line((face+[face[0]]).map{points[$0]},.orange)}
    }
    continue
   }
   let predicted=area.isForecast(f) || (area.geometria != nil && d.kind(area,f)=="fixo" && area.estado?.dropFirst(max(0,f-(area.inicio ?? 0))).first=="ausente")
   // Um objeto oculto conserva sua âncora no mundo sem atravessar o primeiro plano.
   if !orbit && area.tipo=="objeto" && area.estado?.dropFirst(max(0,f-(area.inicio ?? 0))).first=="ausente"{continue}
   if !orbit && predicted && (!s.showPredictions || area.geometria?.fixos?.contains(where:{$0.quadros_fora?.contains(f)==true})==true){continue}
   let p=d.placed(area,f,retainOffscreen:orbit || s.showPredictions),fixed=d.kind(area,f)=="fixo"
   let color:Color=predicted ? .orange:(s.ink(id) ?? (fixed ? .orange:(d.kind(area,f)=="movel" ? .purple:.gray)))
   if !orbit,s.trails,area.tipo=="ponto",f>0{
    var path=Path(),active=false
    for t in max(0,f-15)...f{
     let j=t-(area.inicio ?? 0)
     guard d.mundo.tomada[t]==shot,let states=area.estado,states.indices.contains(j),
       ["medida","recuperada","textura","marcada"].contains(states[j]),
       let v=d.placed(area,t).first,let q=d.project(v,t) else{active=false;continue}
     let point=CGPoint(x:q.x*w,y:q.y*h)
     if active{path.addLine(to:point)}else{path.move(to:point);active=true}
    }
    ctx.stroke(path,with:.color(color.opacity(0.8)),lineWidth:1.5)
   }
   if let state=d.kind(area,f),let q=p.compactMap(screen).first,
      (area.tipo=="superficie" && s.surfaces || s.selected.contains(id) && (area.tipo=="ponto" || s.actors)),
      q.x>=0,q.y>=0,q.x<w,q.y<h{
    let text=ctx.resolve(Text(["fixo":ui("Fixo", "Static"),"movel":ui("Móvel", "Moving")][state] ?? ui("Indefinido", "Unknown")).font(.caption.bold()).foregroundColor(state=="indefinido" ? .white:color))
    let sz=text.measure(in:size),x=min(w-sz.width-8,max(4,q.x)),y=max(4,q.y-sz.height-10)
    badges.append((text,CGPoint(x:x,y:y),CGRect(x:x-3,y:y-2,width:sz.width+6,height:sz.height+4)))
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
    if !orbit,let visible=surface.visivel_2d {
     let outline=contourPath(visible)
     if !outline.isEmpty {partialContext.clip(to:outline)}
    }
    if !foreground.isEmpty{partialContext.clip(to:foreground,options:.inverse)}
    partialContext.fill(net,with:.color(.mint.opacity(0.14)))
    partialContext.stroke(net,with:.color(.mint.opacity(0.7)),lineWidth:0.65)
    continue
   }
   if area.tipo=="superficie"{
    if s.surfaces,let plane=area.planar {
     let corners=p.compactMap(screen)
     guard corners.count==4 else{continue}
     let tint=s.ink(id) ?? (plane.relacao=="borda_compartilhada" ? .yellow:plane.pai==nil ? .cyan:.mint)
     var panel=Path()
     panel.addLines(corners);panel.closeSubpath()
     var layer=ctx
     if !orbit{
      if let rows=plane.oclusores_2d,rows.indices.contains(f),let row=rows[f]{
       let mask=contourPath(row)
       if !mask.isEmpty{layer.clip(to:mask,style:FillStyle(eoFill:true),options:.inverse)}
      }
      if !handMask.isEmpty{layer.clip(to:handMask,options:.inverse)}
     }
     layer.fill(panel,with:.color(tint.opacity(0.055)))
     layer.stroke(panel,with:.color(tint),lineWidth:1.55)
     for q in corners{layer.fill(Path(ellipseIn:CGRect(x:q.x-2.35,y:q.y-2.35,width:4.7,height:4.7)),with:.color(tint))}
    }else if s.surfaces{if !fixed && d.mundo.planos_origem==nil && shot==0{line(area.local(0).map{d.world($0,0)},.white.opacity(0.55),true)};line(p,color,true);dots(p,color,3)}
   }else if area.tipo=="ponto"{dots(p,color,5)}
   else if s.actors,let guide=area.geometria,p.count==guide.vertices.count,
           !fixed || guide.fixos?.contains(where:{$0.tomada==shot})==true{
    let j=f-(area.inicio ?? 0)
    let estimated=guide.inclinacao_estimada?.contains(f)==true || area.estado?[j]=="estimada" || area.estado?[j]=="ausente" || guide.quadros_interpolados?.contains(f)==true
    let ink:Color=estimated ? .orange:color
    var projected=p.map(screen)
    if !orbit,let crop=guide.vista_recorte,crop.indices.contains(j),
       let rot=guide.giro_recorte ?? guide.R,rot.indices.contains(j),crop[j].count==3,
       rot[j].count==3,RigidGuide.coordinates(rot[j]),
       crop[j].allSatisfy({$0.isFinite}),crop[j][2]>0 {
     let shift=vec(crop[j])
     projected=guide.vertices.map{screen(mul(d.mundo.rotacao_camera[f],mul(rot[j],vec($0))+shift)+vec(d.mundo.origem_camera[f]))}
    }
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
    if let alpha=guide.opacidade_q6,alpha.indices.contains(j) {
     panelContext.opacity *= min(1,max(0,alpha[j]))
    }
    if !orbit,let masks=guide.recorte_q6,masks.indices.contains(f) {
     let region=contourPath(masks[f])
     if region.isEmpty {continue}
     panelContext.clip(to:region,style:FillStyle(eoFill:true))
    }
    // Ocultação apenas na câmera de captura. A seleção exibe a guia inteira para inspeção.
    if !orbit && s.selected.isEmpty && guide.recorte_q6 == nil,
       let rows=guide.oclusores_2d,rows.indices.contains(f),let row=rows[f] {
     let occluded=contourPath(row)
     if !occluded.isEmpty {panelContext.clip(to:occluded,style:FillStyle(eoFill:true),options:.inverse)}
    }
    if !orbit && !handMask.isEmpty && (p.count==96 || guide.vista_recorte != nil) {panelContext.clip(to:handMask,options:.inverse)}
    if guide.base_visivel != nil && s.selected.isEmpty && !orbit {
     let panelMask=silhouette(guide.base_visivel)
     if !panelMask.isEmpty {panelContext.clip(to:panelMask)}
    }
    panelContext.stroke(wire,with:.color(ink.opacity(0.85)),style:.init(lineWidth:1,dash:estimated ? [4,3]:[]))
    if p.count==96,area.origem_rotacao?.contains("estampa")==true{
     let stripe=[p[0],p[24],p[48],p[72]].compactMap(screen)
     if stripe.count==4{
      var mark=Path()
      mark.addLines(stripe)
      panelContext.stroke(mark,with:.color(.yellow),lineWidth:1.5)
      panelContext.fill(Path(ellipseIn:CGRect(x:stripe[1].x-4,y:stripe[1].y-4,width:8,height:8)),with:.color(.yellow))
     }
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
  // As etiquetas pertencem à interface e ficam legíveis sobre todas as grades.
  for badge in badges{
   ctx.fill(Path(roundedRect:badge.bounds,cornerRadius:4),with:.color(.black.opacity(0.83)))
   ctx.draw(badge.text,at:badge.point,anchor:.topLeading)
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
    Color(white:22/255)
    if !orbit{Movie(player:s.player).opacity(s.visiblePair == nil ? 1:0)}
    if !orbit,let still=s.still ?? s.cached{Image(nsImage:still).resizable()}
    Canvas{ctx,size in draw(&ctx,size,a,b,near)}
    if !orbit,s.showGuides,s.tool==3,!s.busy,let cursor=hover,let d=s.data{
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
    if !orbit,s.tool==4,s.frame==0,!s.seeking{
     Canvas{context,size in
      var path=Path()
      for (n,p) in s.corners.enumerated(){
       let q=CGPoint(x:p.x*size.width,y:p.y*size.height)
       if n==0{path.move(to:q)}else{path.addLine(to:q)}
       context.fill(Path(ellipseIn:CGRect(x:q.x-5,y:q.y-5,width:10,height:10)),with:.color(.yellow))
       context.draw(Text(String(n+1)).foregroundColor(.white),at:CGPoint(x:q.x+10,y:q.y-9))
      }
      if s.corners.count==4{path.closeSubpath()}
      context.stroke(path,with:.color(.yellow),lineWidth:1.5)
     }
    }
    if !orbit,let b=box,s.tool==1{Rectangle().stroke(.orange,lineWidth:2).frame(width:b.width,height:b.height).position(x:b.midX,y:b.midY)}
    if !orbit,s.showGuides,(s.data==nil || s.tool==1 || s.tool==2){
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
    if s.tool==5{
     let p=UnitPoint(x:v.startLocation.x/g.size.width,y:v.startLocation.y/g.size.height)
     if cameraScale==1{pivot=p}
     cameraScale=min(8,max(1,cameraScale*(NSEvent.modifierFlags.contains(.option) ? 0.5:2)))
     return
    }
    if s.tool==4{
     guard s.frame==0,!s.seeking,s.corners.count<4 else{return}
     s.saveEdit(ui("Marcar canto","Mark corner"))
     s.corners.append(CGPoint(x:min(1,max(0,v.startLocation.x/g.size.width)),y:min(1,max(0,v.startLocation.y/g.size.height))))
     return
    }
    if s.tool==3{s.pick(v.startLocation,g.size);return}
    if s.tool==1{
     let rect=CGRect(origin:v.startLocation,size:v.translation).standardized.intersection(CGRect(origin:.zero,size:g.size))
     if rect.width>6 && rect.height>6{s.saveEdit(ui("Marcar área", "Mark area"));if let old=s.mark{s.boxes.append((s.markFrame,old))};s.mark=rect.applying(.init(scaleX:k,y:k));s.markFrame=s.frame}
    }else if s.tool==2{s.saveEdit(ui("Marcar ponto", "Mark point"));if let old=s.point{s.pins.append((s.pointFrame,old))};s.point=CGPoint(x:v.startLocation.x*k,y:v.startLocation.y*k);s.pointFrame=s.frame}
   }).simultaneousGesture(MagnifyGesture().onChanged{gesture in
    let v=gesture.magnification
    if orbit{s.freeView();s.viewpoint.zoom=OrbitInput.scale(s.viewpoint.zoom,v/pinch);pinch=v}
    else{if cameraScale==1{pivot=gesture.startAnchor};cameraScale=min(8,max(1,cameraScale*v/pinch));pinch=v}
   }.onEnded{_ in pinch=1})
   .scaleEffect(orbit ? 1:cameraScale,anchor:pivot)
   .onChange(of:s.file){_ in cameraScale=1;pivot = .center}
  }.clipped().overlay{if orbit{GaussianInput(studio:s).padding(.bottom,42)}}.overlay(alignment:.topLeading){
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
   }.padding(8)}else{
    HStack(spacing:3){
     Button("−"){cameraScale=max(1,cameraScale/1.25)}.disabled(cameraScale<=1).help(ui("Afastar","Zoom out"))
     Button("\(Int((cameraScale*100).rounded()))%"){cameraScale=1;pivot = .center}.help(ui("Ajustar à janela","Fit to window"))
     Button("+"){if cameraScale==1{pivot = .center};cameraScale=min(8,cameraScale*1.25)}.disabled(cameraScale>=8).help(ui("Aproximar • use a pinça sobre o detalhe","Zoom in • pinch over the detail"))
    }.padding(6)
   }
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
    Text(ui("\(clock(now.a)) até \(clock(now.b))", "\(clock(now.a)) to \(clock(now.b))")).monospacedDigit().foregroundColor(Color(red:94/255,green:163/255,blue:236/255))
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
     Rectangle().stroke(timeBlue,lineWidth:2).frame(width:y-x,height:h-2).offset(x:x,y:1)
     if draft==nil{Rectangle().fill(.white).frame(width:2,height:h).offset(x:edge+w*(Double(s.first+s.frame)+0.5)/Double(s.length)-1)}
     ForEach([x-edge,y],id:\.self){at in
      RoundedRectangle(cornerRadius:3).fill(timeBlue).frame(width:edge,height:h).overlay(Capsule().fill(.black.opacity(0.55)).frame(width:2,height:h*0.4)).offset(x:at)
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
private struct MOV3DMark:View {
 var body:some View {
  if let url=Bundle.main.url(forResource:"Brand",withExtension:"png") ?? Optional(root.appendingPathComponent("app/Brand.png")), let logo=NSImage(contentsOf:url) {
   Image(nsImage:logo).resizable().scaledToFit()
  } else {Image(systemName:"cube")}
 }
}
private struct RecentVideo:Codable,Identifiable {
 let video:String,result:String?,width:Int,height:Int,fps:Double,duration:Double
 var project:String?
 var id:String{project ?? video}
 static let key="mov3d.recentVideos"
 static func all()->[RecentVideo]{
  guard let data=UserDefaults.standard.data(forKey:key) else{return []}
  return (try? JSONDecoder().decode([RecentVideo].self,from:data)) ?? []
 }
 static func save(_ s:Studio){
  guard s.restoring,s.file.path != "/dev/null",s.ratio>0,s.width.isFinite,s.ratio.isFinite,s.width>0,s.width<100000,s.width/s.ratio<100000 else{return}
  let item=RecentVideo(video:s.file.path,result:s.output?.path,width:Int(s.width),height:Int((s.width/s.ratio).rounded()),fps:s.fps,duration:s.total,project:s.projectURL?.path)
  let old=all()
  let list=[item]+Array(old.filter{$0.id != item.id && !(item.project != nil && $0.project==nil && $0.video==item.video)}.prefix(19))
  if let data=try? JSONEncoder().encode(list){UserDefaults.standard.set(data,forKey:key)}
 }
}
private struct StartScreen:View {
 @ObservedObject var s:Studio
 @Binding var home:Bool
 @State private var recent=RecentVideo.all()
 var body:some View {
  HStack(spacing:0) {
   VStack(spacing:16){
    HStack{MOV3DMark().frame(width:150,height:34);Spacer()}
    Button{ s.choose(false);if s.file.path != "/dev/null"{ home=false } }label:{Text(ui("Abrir vídeo…","Open video…")).frame(maxWidth:.infinity,minHeight:26)}
    Button(ui("Multicâmera…","Multicam…")){s.pickAngles(true)}
    Button(ui("Abrir projeto…","Open project…")){s.chooseProject()}
    if s.file.path != "/dev/null"{ Button(ui("Voltar à edição","Back to editing")){home=false} }
    Text(s.status).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal:false,vertical:true)
    Spacer()
   }.padding(16).frame(width:215).background(Color(white:38/255))
   Divider()
   VStack(alignment:.leading,spacing:12) {
    HStack{Text(ui("Recentes","Recent")).font(.headline);Spacer()
     Button(ui("Limpar lista","Clear list")){recent=[];UserDefaults.standard.removeObject(forKey:RecentVideo.key)}.disabled(recent.isEmpty)}
    Divider()
    if recent.isEmpty{Text(ui("Os vídeos abertos neste Mac aparecerão aqui.","Videos opened on this Mac will appear here.")).foregroundStyle(.secondary)}
    ScrollView{
     ForEach(recent){item in
      let exists=FileManager.default.fileExists(atPath:item.id)
      let result=item.result.flatMap{FileManager.default.fileExists(atPath:$0) ? URL(fileURLWithPath:$0):nil}
      Button{
       if let path=item.project{s.openProject(URL(fileURLWithPath:path));return}
       s.load(URL(fileURLWithPath:item.video),result)
       if s.file.path==item.video{home=false}
      }label:{
       HStack(spacing:16){
        Image(systemName:"film").font(.title2).foregroundStyle(.secondary)
        Text(URL(fileURLWithPath:item.id).lastPathComponent).lineLimit(1).truncationMode(.middle)
        Spacer()
        Text("\(item.width) × \(item.height)")
        Text(String(format:"%.2f fps   %.1f s",item.fps,item.duration)).monospacedDigit()
        Text(!exists ? ui("Vídeo indisponível","Video unavailable"):result == nil ? ui("Sem resultado","No result"):ui("Rastreio salvo","Saved track")).foregroundColor(!exists ? .orange:result == nil ? .secondary:mint).frame(width:130,alignment:.leading)
       }.frame(height:46).contentShape(Rectangle())
      }.buttonStyle(.plain).disabled(!exists)
      Divider()
     }
    }
   }.padding(18).background(Color(white:32/255))
  }.frame(minWidth:930,minHeight:640).preferredColorScheme(.dark).buttonStyle(StudioButton()).font(.system(size:12))
 }
}
private let layerPalette:[Color]=[Color(red:63/255,green:166/255,blue:147/255),Color(red:227/255,green:207/255,blue:87/255),Color(red:134/255,green:182/255,blue:238/255),Color(red:221/255,green:143/255,blue:203/255),.orange,.white]
private struct LayerTimeline:View {
 @ObservedObject var s:Studio
 private func layerColor(_ area:Area,_ index:Int)->Color {
  if area.tipo=="camera" || area.tipo=="cenario" {return Color(red:63/255,green:166/255,blue:147/255)}
  if ["corpo","mao","rosto"].contains(area.tipo) {return Color(white:107/255)}
  if area.tipo=="profundidade" {return Color(white:168/255)}
  return [Color(red:227/255,green:207/255,blue:87/255),Color(red:134/255,green:182/255,blue:238/255),Color(red:221/255,green:143/255,blue:203/255)][index%3]
 }
 var body:some View {
  if s.busy {
   HStack{Text(ui("Rastreando","Tracking")).frame(width:140,alignment:.leading)
    if let p=s.measuredProgress {ProgressView(value:p,total:1).tint(Color(red:94/255,green:163/255,blue:236/255))} else {ProgressView().controlSize(.small)}
   }.padding(8)
  } else if let d=s.data {
   let keys=d.areas.keys.sorted()
   ScrollView {
    VStack(spacing:0){
     ForEach(Array(keys.enumerated()),id:\.element){i,key in
      if let area=d.areas[key] {
       let states=area.estado ?? []
       let color=s.ink(key) ?? layerColor(area,i)
       let hidden=s.hiddenLayers.contains(key)
       HStack(spacing:7){
        Button {if hidden{s.hiddenLayers.remove(key)}else{s.hiddenLayers.insert(key)}} label:{Image(systemName:hidden ? "eye.slash":"eye").frame(width:20,height:20)}
         .buttonStyle(.plain).help(hidden ? ui("Mostrar camada","Show layer"):ui("Ocultar camada","Hide layer"))
         .accessibilityLabel((hidden ? ui("Mostrar ","Show "):ui("Ocultar ","Hide "))+plainName(key))
        Menu{
         ForEach(layerPalette.indices,id:\.self){n in
          Button([ui("Verde","Green"),ui("Amarelo","Yellow"),ui("Azul","Blue"),ui("Rosa","Pink"),ui("Laranja","Orange"),ui("Branco","White")][n]){s.swatches[key]=n}
         }
         Button(ui("Padrão","Default")){s.swatches[key]=nil}
        }label:{Rectangle().fill(color).frame(width:12,height:16)}.menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize().help(ui("Cor da camada","Layer color")).accessibilityLabel(ui("Cor de ","Color of ")+plainName(key))
        Text(plainName(key)).lineLimit(1).frame(width:120,alignment:.leading)
        Text(states.isEmpty ? "—" : "\(states.filter{["medida","recuperada","textura","marcada"].contains($0)}.count) / \(d.quadros)").monospacedDigit().frame(width:92,alignment:.trailing)
        Canvas{ctx,size in
         let dx=size.width/CGFloat(max(1,d.quadros))
         var j=0
         while j<states.count {
          let first=j,state=states[j];j+=1
          while j<states.count && states[j]==state{j+=1}
          if !["ausente","incerto","incerta","perdido","perdida"].contains(state) {
           let r=CGRect(x:CGFloat(first+(area.inicio ?? 0))*dx,y:4,width:CGFloat(j-first)*dx,height:8)
           ctx.fill(Path(r),with:.color(color.opacity(["medida","recuperada","textura","marcada"].contains(state) ? 1:0.38)))
          }
         }
         ctx.fill(Path(CGRect(x:CGFloat(s.frame)*dx,y:0,width:1,height:size.height)),with:.color(Color(red:94/255,green:163/255,blue:236/255)))
        }.frame(height:20).opacity(hidden ? 0.4:1)
       }.frame(height:22).padding(.horizontal,8)
      }
     }
    }
   }.frame(height:CGFloat(min(5,max(1,keys.count)))*22).font(.system(size:12)).background(Color(white:38/255))
  }
 }
}
private struct CameraList:View{
 @ObservedObject var s:Studio
 var body:some View{
  VStack(alignment:.leading,spacing:6){
   Button{ s.pickAngles(false) }label:{Label(ui("Adicionar câmera…","Add camera…"),systemImage:"video.badge.plus")}
   if !s.cameraIDs.isEmpty{
    Text(ui("Principal · ","Main · ")+s.file.lastPathComponent).lineLimit(1).truncationMode(.middle)
    Toggle(ui("Takes diferentes · só cenário","Separate takes · scene only"),isOn:$s.sceneOnly)
    ForEach(Array(s.cameraIDs.enumerated()),id: \.element){ i,id in
     HStack{
      Text("\(i+2) · "+(s.auxFiles[id]?.lastPathComponent ?? ui("Ausente","Missing"))).lineLimit(1).truncationMode(.middle)
      Spacer()
      Button{ s.cameraIDs.removeAll{$0==id};s.auxFiles[id]=nil }label:{Image(systemName:"xmark.circle")}.buttonStyle(.plain)
     }
     if !s.marksChanged,let row=s.data?.multicam?.first(where:{$0.camera==i+2}){
      Text(row.label+" · "+(row.codec ?? "")+String(format:" %.2f fps",row.fps ?? 0))
      if let off=row.offset{
       Text(String(format:"%+.3f s · %d/%d",off,row.matched ?? 0,s.frames))
       if let f=s.renderFrame,row.frames.indices.contains(f),row.frames[f]>=0{
        Text(ui("Quadro de origem ","Source frame ")+String(row.frames[f]+(row.first ?? 0)+1))
       }
      }
      Text(String(format:ui("%d pontos 3D · %d quadros com juntas","%d 3D points · %d joint frames"),row.points,row.controls?.count ?? 0))
     }
    }
    Text(ui("Rastrear alinha os tempos. Só entram pontos confirmados por duas vistas.","Track aligns the clips. Only verified points from two views are added.")).foregroundStyle(.secondary)
    Divider()
   }
  }.font(.caption).disabled(s.busy)
 }
}
struct Panel:View {
 @ObservedObject var s:Studio
 @AppStorage("vista") var mode=0

 @State private var exportTab=false
 var body:some View{
  if s.home || s.file.path=="/dev/null" {
   StartScreen(s:s,home:$s.home)
  } else {
  VStack(spacing:0){
   HStack(spacing:14){
    Button {s.pause();RecentVideo.save(s);s.home=true} label:{Image(systemName:"house")}.buttonStyle(.plain).help(ui("Início","Home"))
    MOV3DMark().frame(width:110,height:26).accessibilityLabel("MOV.3D")
    Divider().frame(height:18)
    Text((s.projectURL ?? s.file).lastPathComponent).lineLimit(1).truncationMode(.middle).foregroundColor(.secondary)
    Spacer()
    Button(ui("Abrir vídeo…", "Open video…")){s.choose(false)}
    Button(ui("Multicâmera…","Multicam…")){s.pickAngles(true)}
    Button(ui("Abrir resultado…", "Open result…")){s.choose(true)}.help(ui("Abra primeiro o vídeo correspondente e depois o resultado salvo.", "Open the matching video first, then the saved result."))
   }.padding(10).background(Color(white:46/255)).disabled(s.busy)
   Divider()
   HStack(spacing:0){
    VStack(spacing:4){
     ForEach(0..<6,id:\.self){index in
      let symbols=["cursorarrow","rectangle.dashed","scope","cursorarrow.rays","viewfinder.rectangular","magnifyingglass"]
      let labels=[ui("Ver","View"),ui("Marcar área","Mark area"),ui("Marcar ponto","Mark point"),ui("Selecionar alvo","Select target"),ui("Quatro cantos","Corner Pin"),ui("Lupa • Option para afastar","Magnifier • Option to zoom out")]
      Button {s.tool=index;marking=index<4;exportTab=index==4;if index==4{s.seek(0)};if index>0{s.pause();s.orbit=false}} label:{Image(systemName:symbols[index]).frame(width:32,height:30).background(s.tool==index ? Color(white:61/255):Color.clear)}
       .buttonStyle(.plain).help(labels[index]).accessibilityLabel(labels[index])
     }
     Button {s.tool=0;exportTab=false;advanced=true;marking=false;s.tracking.profile="auto"} label:{Image(systemName:"viewfinder").frame(width:32,height:30)}
      .buttonStyle(.plain).help(ui("Detecção automática","Automatic detection")).accessibilityLabel(ui("Detecção automática","Automatic detection"))
     Spacer()
    }.disabled(s.busy).padding(.vertical,6).frame(width:42).background(Color(white:38/255))
    Divider()
    VStack(spacing:14){
     HStack{
      Picker("",selection:$mode){Text(ui("Lado a lado", "Side by side")).tag(0);Text(ui("Câmera", "Camera")).tag(1);Text(ui("Cena 3D", "3D scene")).tag(2)}.labelsHidden().pickerStyle(.segmented).frame(width:285).onChange(of:s.tool){v in if v>0 && mode==2{mode=0}}
      Spacer()
      Menu(ui("Exibição","Display")) {
       Toggle("HUD",isOn:$s.hud).disabled(s.data==nil)
       if s.solo4D && s.show4D && s.warning(s.frame).isEmpty {Button(ui("Mostrar guias", "Show guides")){s.solo4D=false}}
       else {
        Toggle(ui("Pontos", "Points"),isOn:$s.cloud)
        Toggle(ui("Rastros dos pontos","Point trails"),isOn:$s.trails)
        Toggle(ui("Planos", "Planes"),isOn:$s.surfaces)
        Toggle(ui("Objetos", "Objects"),isOn:$s.actors)
        Toggle(ui("Previsões 2D","2D estimates"),isOn:$s.showPredictions)
        if s.mesh != nil {Toggle(ui("Malha", "Mesh"),isOn:$s.showMesh)}
       }
       Toggle(ui("Alinhar ao chão", "Align to floor"),isOn:$s.aligned).disabled(s.data?.ground(s.frame)?.rotacao==nil)
      }.help(ui("Opções de exibição", "Display options")).onChange(of:s.hud){enabled in if enabled{mode=1}}
     }
     Spacer(minLength:0)
     HStack(spacing:10){
      if mode != 2{VStack{Text(s.hud ? "HUD":ui("Câmera  ·  vídeo original", "Camera  ·  original video")).font(.headline);Stage(s:s,orbit:false)}.frame(maxWidth:.infinity)}
      if mode != 1{VStack{Text(s.show4D && s.splats != nil ? ui("Gaussian 4D  ·  arraste para girar", "4D Gaussian splats  ·  drag to orbit"):ui("Cena 3D  ·  arraste para girar", "3D scene  ·  drag to orbit")).font(.headline);Stage(s:s,orbit:true)}.frame(maxWidth:.infinity)}
     }
     Spacer(minLength:0)
     HStack{
      Button{ s.seek(s.frame-1);s.pause() }label:{Image(systemName:"backward.frame.fill")}
      Button{ s.toggle() }label:{Image(systemName:s.playing ? "pause.fill":"play.fill")}.keyboardShortcut(.space,modifiers:[])
      Button{ s.seek(s.frame+1);s.pause() }label:{Image(systemName:"forward.frame.fill")}
      Button{s.looping.toggle()}label:{Image(systemName:"repeat").foregroundStyle(s.looping ? Color.blue:Color.secondary)}
       .help(ui("Repetir trecho","Loop range")).accessibilityLabel(ui("Repetir trecho","Loop range")).accessibilityValue(s.looping ? ui("Ativado","On"):ui("Desativado","Off"))
      Slider(value:Binding(get:{Double(s.frame)},set:{s.pause();s.seek(Int($0))}),in:0...Double(max(1,s.frames-1)),step:1)
       .onKeyPress(phases:[.down,.repeat]){key in
        guard !s.busy,!s.trimming else{return .ignored}
        switch (key.key,key.modifiers){
        case ("i",[]) where s.frame>0 && s.frames-s.frame>=3:s.setRange(s.first+s.frame,s.first+s.frames)
        case ("o",[]) where s.frame>=2 && s.frame<s.frames-1:s.setRange(s.first,s.first+s.frame+1,showEnd:true)
        case ("z",[]):s.tool=5
        case (.home,[]):s.seek(0)
        case (.end,[]):s.seek(s.frames-1)
        case (.leftArrow,.shift):s.seek(s.frame-10)
        case (.rightArrow,.shift):s.seek(s.frame+10)
        default:return .ignored
        }
        return .handled
       }.help(ui("Home e End vão às pontas. Shift + seta move 10 quadros.","Home and End jump to the edges. Shift + arrow moves 10 frames."))
      Text("\(s.frame+1) / \(s.frames)").monospacedDigit()
     }
     TrimBar(s:s)
     if s.hud && s.mesh?.frames[s.frame]==nil {Text(ui("Sem malha corporal neste quadro","No body mesh on this frame")).foregroundStyle(.secondary)}
    }.padding(8).frame(maxWidth:.infinity,maxHeight:.infinity).background(Color(white:22/255))
    Divider()
    VStack(spacing:0){
     Picker("",selection:$exportTab){Text(ui("Propriedades","Properties")).tag(false);Text(ui("Exportar","Export")).tag(true)}.labelsHidden().pickerStyle(.segmented).padding(8)
     if exportTab { ScrollView{exportTools} } else { sidebar }
    }.frame(width:280).background(Color(white:38/255))
   }
   Divider()
   LayerTimeline(s:s)
   HStack{if s.busy{if let fraction=s.measuredProgress{ProgressView(value:fraction,total:1).frame(width:85)}else{ProgressView().controlSize(.small)};Button(ui("Cancelar", "Cancel")){s.cancel()}.disabled(s.cancelling)};Text(s.status.isEmpty ? ui("Resultado carregado", "Result loaded"):s.status).lineLimit(2).help(s.status);Spacer();if !s.stageHistory.isEmpty{Menu(ui("Etapas","Steps")){ForEach(Array(s.stageHistory.indices.reversed()),id:\.self){idx in Text(s.stageHistory[idx])}}.fixedSize()};Text(String(format:ui("Vídeo · %.2f fps", "Video · %.2f fps"),s.fps)).monospacedDigit()}.padding(8).background(Color(white:46/255))
  }.disabled(s.exporting).frame(minWidth:930,minHeight:640).preferredColorScheme(.dark).buttonStyle(StudioButton()).tint(Color(white:184/255)).background(Color(white:38/255)).font(.system(size:12))
  }
 }
 @State var marking=false
 @State var advanced=false
 @State var tuning=false
 var exportTools:some View{
  VStack(alignment:.leading,spacing:14){
   MapTools(s:s)
   Divider()
   Text(ui("Destino","Destination")).font(.headline)
   if s.hud {Text(ui("Blender · nuvem corporal editável","Blender · editable body cloud")).font(.caption)}
     if s.data != nil{
     Button(ui("Exportar cena para Blender…", "Export scene to Blender…")){s.exportScene()}.disabled(s.output == nil || s.marksChanged || s.edited)
     Button(ui("Exportar tracking para After Effects…", "Export tracking to After Effects…")){s.exportScene(after:true)}.disabled(s.output == nil || s.marksChanged || s.edited)
     Button(ui("Exportar para Fusion do Resolve…","Export to Resolve Fusion…")){s.exportScene(fusion:true)}.disabled(s.output == nil || s.marksChanged || s.edited)
     Text(ui("Blender inclui malhas e gaussianos. After Effects inclui câmera e nulos 3D. Fusion recebe trajetórias 2D.","Blender includes meshes and splats. After Effects gets a camera and 3D nulls. Fusion gets 2D paths.")).font(.caption).foregroundColor(.secondary)
     } else {Text(ui("Rastreie o vídeo para exportar.","Track the video to export."))}
   Spacer()
  }.padding(14).disabled(s.busy)
 }
 var sidebar:some View{
  ScrollView{
   VStack(alignment:.leading,spacing:13){
    Group{
     CameraList(s:s)
     Text(ui("Trecho", "Range")).font(.headline)
     Text(ui("Arraste as pontas da régua embaixo do vídeo.", "Drag the handles on the timeline below the video.")).font(.caption).foregroundColor(.secondary)
     Button(ui("Vídeo inteiro", "Entire video")){s.changeRange(0,s.total)}
     Divider()
    }
    Group{
     Button{ mode=0;s.actors=true;s.surfaces=true;s.aligned=true;s.run() }label:{Text(ui("Rastrear", "Track")).frame(maxWidth:.infinity)}.buttonStyle(StudioButton(primary:true)).disabled(s.frames<3)
     Text(String(format:ui("%.1f s de vídeo  ·  %d quadros", "%.1f s of video  ·  %d frames"),s.seconds,s.frames)).font(.caption).foregroundColor(.secondary)
     if let u=s.output{Button(ui("Localizar resultado no Finder", "Show result in Finder")){NSWorkspace.shared.activateFileViewerSelecting([u])}.help(ui("Mostra o arquivo que você pode abrir depois com este vídeo.", "Show the file you can reopen later with this video."))}
     Divider()
     DisclosureGroup(ui("Rastreio e lente","Tracking and lens")){TrackingControls(s:s).padding(.top,8)}
     DisclosureGroup(ui("Personalizar alvos", "Customize targets")){VStack(alignment:.leading,spacing:8){
     Text(ui("Alvos opcionais", "Optional targets")).font(.headline)
     TextField(ui("Automático • detectar na cena", "Auto • detect in scene"),text:$s.names).textFieldStyle(.roundedBorder)
     HStack(spacing:6){ForEach(portuguese ? ["Cabeça","Mão","Celular","Pessoa"] : ["Head","Hand","Cell phone","Person"],id:\.self){n in
      let on=s.asks(n)
      Button(n){s.ask(n)}.controlSize(.small).foregroundColor(on ? Color(red:94/255,green:163/255,blue:236/255):.primary).accessibilityValue(on ? ui("ligado", "on"):ui("desligado", "off"))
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
       if scene.hasOrbital{
        let layer=scene.orbital[at]
        Picker(ui("Lados ocultos na órbita","Hidden sides in orbit"),selection:$s.orbitalFill){
         Text(ui("Desligado","Off")).tag(0)
         Text(ui("Outras vistas","Other views")).tag(1)
         Text(ui("Incluir estimativas","Include estimates")).tag(2)
        }.help(ui("Outras vistas usa cores observadas no mesmo alvo em outros quadros. As estimativas usam material aproximado e poses previstas. A vista da câmera fica intacta.","Other views uses colors observed on that target in other frames. Estimates add approximate material and predicted poses. Camera view is unchanged."))
        if s.orbitalFill>0{
         Text(ui("\(layer.seen) de outras vistas","\(layer.seen) from other views")+(s.orbitalFill==2 ? ui(" · \(layer.material) estimados · \(layer.predicted) em previsão"," · \(layer.material) estimated · \(layer.predicted) predicted"):"")).font(.caption).foregroundColor(.secondary)
        }
       }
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
      if let plane=a.planar{Text(plane.detail(j)).font(.caption).foregroundColor(.secondary)}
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
  if !after && !fusion && hud && mesh==nil {status=ui("O HUD no Blender requer malha corporal.","Blender HUD requires a body mesh.");return}
  guard after || fusion || hud || (splats != nil && cloud != nil) else{status=ui("Gere os gaussianos antes de exportar a cena completa.", "Generate Gaussian splats before exporting the complete scene.");return}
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
  } else {
   var arguments=[root.appendingPathComponent("scripts/export_studio.py").path,result.path,file.path,destination.path]
   if let cloud {arguments.append(cloud.path)}
   task.arguments=arguments
  }
  var env=workerEnvironment()
  env["MOV3D_MAC_HUD"]=hud ? "1":"0"
  task.environment=env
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
  let planes=d.areas.filter{$0.value.tipo=="superficie" && $0.value.planar==nil}.keys.sorted()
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
    if let ix=a.firstIndex(of:"--angles"){studio.addAngles(a.dropFirst(ix+1).map{URL(fileURLWithPath:$0)})}
    studio.hud=a.contains("--hud")
    studio.showPredictions = !a.contains("--observations-only")
    if let src=a.firstIndex(of:"--4d-source"),a.indices.contains(src+1),let d=studio.data{
     studio.splats=try? SplatScene(URL(fileURLWithPath:a[k+1]),studio.file,d.quadros,source:URL(fileURLWithPath:a[src+1]))
     guard studio.splats != nil else{exit(14)}
     studio.show4D=true;studio.cloud=false;studio.sceneWarning=""
    }
    if let arg=a.firstIndex(of:"--orbital-fill"){
     guard a.indices.contains(arg+1),let mode=Int(a[arg+1]),(0...2).contains(mode) else{exit(64)}
     studio.orbitalFill=mode
    }
    if let arg=a.firstIndex(of:"--orbit-target"),a.indices.contains(arg+1){
     guard studio.data?.areas[a[arg+1]]?.geometria != nil else{exit(65)}
     studio.selected=[a[arg+1]];studio.focus4D=true;studio.solo4D=false;studio.actors=true;studio.viewpoint = .overview
    }
    if let arg=a.firstIndex(of:"--orbit-view"),a.indices.contains(arg+2),let yaw=Double(a[arg+1]),let pitch=Double(a[arg+2]){
     studio.viewpoint=OrbitPose(yaw:yaw * .pi/180,pitch:pitch * .pi/180,zoom:1,filmed:false);studio.solo4D=a.contains("--solo-4d")
    }
    if a.contains("--filmed"){studio.viewpoint.filmed=true;studio.focus4D=false}
    if let i=a.firstIndex(of:"--pan"),a.indices.contains(i+2),let x=Double(a[i+1]),let y=Double(a[i+2]){
     studio.freeView();studio.viewpoint.panX=x;studio.viewpoint.panY=y
    }
    // O bitmap fora da tela não captura a camada de reprodução.
    let generator=AVAssetImageGenerator(asset:AVURLAsset(url:studio.file))
    generator.appliesPreferredTrackTransform=true
    generator.requestedTimeToleranceBefore = .zero
    generator.requestedTimeToleranceAfter = .zero
    // Reuse the preview's interior sample. A truncated timestamp at the frame
    // boundary can place the bitmap one frame behind its measured guides.
    let at=CMTime(seconds:studio.previewTime(studio.frame),preferredTimescale:60000000)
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
 private var editor:some View {Panel(s:studio).onAppear{keeper.studio=studio;keeper.consume() }}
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
 var body:some Scene{Window("MOV.3D · Mac · Build \(buildNumber)",id:"principal"){launchView.sheet(isPresented:$studio.manual){GuideView()}}.defaultSize(width:1200,height:780)
 .commands {
  CommandGroup(replacing:.newItem){
   Button(ui("Abrir projeto…","Open Project…")){studio.chooseProject()}.disabled(!studio.canUseProject)
   Button(ui("Abrir vídeo…","Open Video…")){studio.choose(false)}.keyboardShortcut("o").disabled(!studio.canUseProject)
   Button(ui("Abrir resultado…","Open Result…")){studio.choose(true)}.disabled(!studio.canUseProject || studio.file.path=="/dev/null")
  }
  CommandGroup(replacing:.saveItem){
   Button(ui("Abrir cópia automática","Open autosave")){studio.openProject(Studio.recovery)}.disabled(!studio.canUseProject || !FileManager.default.fileExists(atPath:Studio.recovery.path))
   Button(ui("Salvar","Save")){studio.saveProject()}.keyboardShortcut("s").disabled(!studio.canUseProject || studio.file.path=="/dev/null")
   Button(ui("Salvar como…","Save As…")){studio.saveProject(as:true)}.keyboardShortcut("s",modifiers:[.command,.shift]).disabled(!studio.canUseProject || studio.file.path=="/dev/null")
  }
  CommandGroup(replacing:.help){
   Button(ui("Manual do MOV.3D","MOV.3D Guide")){studio.manual=true}.keyboardShortcut(KeyEquivalent(Character(UnicodeScalar(NSF1FunctionKey)!)),modifiers:[])
  }
  CommandMenu(ui("Apoiar", "Support")) {
   Button(ui("Apoiar o MOV.3D", "Support MOV.3D")) { NSWorkspace.shared.open(URL(string:"https://github.com/davisoare55/mov-to-3d#support")!) }
   Button(ui("Conhecer o LETR Pro", "Explore LETR Pro")) { NSWorkspace.shared.open(URL(string:"https://apps.apple.com/app/id6771157732")!) }
  }
 }
 }
}
final class Keeper:NSObject,NSApplicationDelegate {
 weak var studio:Studio?
 var pending:URL?
 func application(_ application:NSApplication,open urls:[URL]){
  pending=urls.first{$0.isFileURL && $0.pathExtension.lowercased()=="mov3d"}
  consume()
 }
 func consume(){
  guard let s=studio,let u=pending else{return}
  pending=nil;s.openProject(u)
 }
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
 var colors:[String:Int]?,corners:[CGPoint]?,trails:Bool?
 static let key="sessao"
}
extension Studio {
 func remember(){
  guard restoring else{return}
  let now=currentSession()
  if let bytes=try? JSONEncoder().encode(now){UserDefaults.standard.set(bytes,forKey:Session.key)}
  if !backupFailed || !status.contains("⌘S"){scheduleRecovery()}
 }
 func currentSession()->Session{
  Session(video:file.path,result:output?.path,start:start,seconds:seconds,frame:frame,recipe:SessionRecipe(self,""),pose:viewpoint,points:cloud,gauss:show4D,light:light4D,actors:actors,surfaces:surfaces,compare:compare4D,mesh:showMesh,solo:solo4D,focus:focus4D,aligned:aligned,selection:selected,target:who,predictions:showPredictions,colors:swatches,corners:corners,trails:trails)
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
  applyDisplay(old);seek(old.frame);status=message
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
 struct OrbitLayer {
  var start=0,seen=0,material=0,predicted=0
  var count:Int{seen+material+predicted}
 }
 let orbital:[OrbitLayer]
 let hasOrbital:Bool
 // The suffix is optional and unreferenced by every measured range.
 // Ignore the entire suffix if any of its records is incomplete.
 static func orbitalLayers(_ b:Data,_ total:Int,_ list:[(Int,Int,Int,Int)])->[OrbitLayer]{
  let n=list.count,empty=[OrbitLayer](repeating:OrbitLayer(),count:n)
  guard total>=0,n>0,n<=(b.count-44)/16,b.count>=44+16*n,
        (b.count-44-16*n)%76==0,(b.count-44-16*n)/76==total else{return empty}
  let end=list.reduce(0){max($0,max($1.0+$1.1,$1.2+$1.3))}
  guard total>end else{return empty}
  return b.withUnsafeBytes{(p:UnsafeRawBufferPointer) -> [OrbitLayer] in
   let raw=p.bindMemory(to:Float.self)
   var first=total
   while first>end,first>total-384001{
    let k=11+4*n+Self.fields*(first-1),id=raw[k+13]
    if id != -2 && id != -3 && id != -4{break}
    first-=1
   }
   guard first<total,total-first<=384000 else{return empty}
   var result=empty,last = -1
   for j in first..<total{
    let k=11+4*n+Self.fields*j,t=raw[k+14],id=raw[k+13]
    guard raw[k+3]>0,raw[k+6]>0,raw[k+8]>0,
          t.isFinite,t>=0,t<Float(n),t==t.rounded(),raw[k+15]>0,raw[k+15]<=0.2,
          raw[k+12]>0,raw[k+12]<=1,(0..<Self.fields).allSatisfy({raw[k+$0].isFinite}) else{return empty}
    let i=Int(t)
    guard i>=last,i<n,result[i].count<2800,list[i].1+list[i].3+result[i].count<500000 else{return empty}
    if i != last{result[i].start=j;last=i}
    if id == -2{result[i].seen+=1}else if id == -3{result[i].material+=1}else{result[i].predicted+=1}
   }
   return result
  }
 }
 static func url(_ result:URL,_ video:URL,light:Bool=false) throws ->URL{
  let folder=result.deletingLastPathComponent()
  if folder.deletingLastPathComponent().standardizedFileURL.path==support.appendingPathComponent("Projects.noindex").standardizedFileURL.path{
   return folder.appendingPathComponent(light ? "light.ta4d":"full.ta4d")
  }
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
  let extras=Self.orbitalLayers(b,total,list)
  bounds=volumes;bytes=b;index=list;invented=made;orbital=extras
  hasOrbital=extras.contains{$0.count>0}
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
 func image(_ frame:Int,_ size:CGSize,_ center:V,_ right:V,_ down:V,_ scale:Double,_ near:Double,whole:Bool=true,shift:CGPoint = .zero,sides:Int=0)->CGImage?{
  guard index.indices.contains(frame),size.width>0,size.height>0 else{return nil}
  let (base,count,moving,live)=index[frame]
  guard count+live>0 else{return nil}
  let ratio=min(1,800/max(size.width,size.height))
  let w=max(1,Int(size.width*ratio)),h=max(1,Int(size.height*ratio))
  let ex=SIMD3<Float>(right),ey=SIMD3<Float>(down),ez=simd_cross(ex,ey)
  let origin=SIMD3<Float>(center),fx=Float(scale*Double(w)/size.width),fy=Float(scale*Double(h)/size.height)
  let cx=Float(w-1)*0.5+Float(shift.x)*Float(w),cy=Float(h-1)*0.5+Float(shift.y)*Float(h)
  var dots=[Dot]();dots.reserveCapacity(count+live)
  bytes.withUnsafeBytes{(p:UnsafeRawBufferPointer) in
   let raw=p.bindMemory(to:Float.self)
   var ranges=[base..<base+count,moving..<moving+live]
   let extra=orbital[frame]
   if sides>0 && extra.count>0{ranges.append(extra.start..<extra.start+extra.count)}
   for range in ranges{
    for j in range{
     let k=11+index.count*4+j*Self.fields
     if raw[k+13] <= -2 {
      if sides==0 || (sides==1 && raw[k+13] != -2){continue}
     }else if !whole && raw[k+13]<0{continue}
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
     let x=dx*fx+cx,y=dy*fy+cy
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
  // Finite positive Float depths sort in bit order. Keep equal-depth splats stable.
  if dots.count<4096{dots.sort{$0.z<$1.z}}
  else{
   var scratch=Array(repeating:dots[0],count:dots.count)
   for shift in [0,11,22]{
    var offsets=[Int](repeating:0,count:2048)
    for d in dots{offsets[Int((d.z.bitPattern >> shift)&2047)]+=1}
    var start=0
    for k in offsets.indices{let n=offsets[k];offsets[k]=start;start+=n}
    for d in dots{
     let key=Int((d.z.bitPattern >> shift)&2047)
     scratch[offsets[key]]=d;offsets[key]+=1
    }
    swap(&dots,&scratch)
   }
  }
  var pixels=[SIMD4<Float>](repeating:.zero,count:w*h)
  // Disjoint scanline bands keep compositing order identical inside each pixel.
  let bands=min(6,max(1,h/64)),ordered=dots
  pixels.withUnsafeMutableBufferPointer{storage in
   guard let pixels=storage.baseAddress else{return}
   DispatchQueue.concurrentPerform(iterations:bands){band in
    let top=band*h/bands,bottom=(band+1)*h/bands
    for d in ordered{
     let ry=min(Float(64),sqrt(9.2*d.yy))
     if d.y+ry<Float(top) || d.y-ry>=Float(bottom){continue}
   // Limites da elipse para potência > -4,6, em cada eixo.
   let rx=min(64,sqrt(9.2*d.xx))
   let x0=max(0,Int(ceil(d.x-rx))),x1=min(w-1,Int(floor(d.x+rx)))
   let y0=max(top,Int(ceil(d.y-ry))),y1=min(bottom-1,Int(floor(d.y+ry)))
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

// A cópia existente fica no disco enquanto a próxima é escrita em arquivo
// temporário. A capacidade disponível já desconta a cópia anterior.
private enum ProjectSpace {
 static func accepts(free:Int?,lengths:[Int],document:Int)->Bool{
  guard let free,free>256_000_000,document>0 else{return false}
  var remaining=free-256_000_000
  // Requisição ao gravador, cabeçalho, pasta de trabalho e arquivos do pacote.
  for size in [document,document]+lengths{
   guard size>0,size<remaining else{return false}
   remaining-=size
   // Margem para membros incompressíveis e metadados.
   guard size/100<remaining else{return false}
   remaining-=size/100
  }
  return true
 }
}

private let projectType = UTType(exportedAs:"io.github.davisoare55.mov-to-3d.project",conformingTo:.zip)
private struct MacProject:Codable {
 var session:Session, fingerprint:String, relative:String?
 var wishes:[Wish],motion:[String:String],edited:Bool,side:String,joint:String,link:Int
 var hud:Bool,hidden:Set<String>,automatic:Bool,whole:Bool,mode:Int,tool:Int
 var candidates:[String],members:[String]?,orbitalFill:Int?
}
private struct ProjectRequest:Encodable {let document:MacProject,files:[String:String]}
private enum ProjectError:Error {case windows,invalid,unavailable}

extension Studio {
 var canUseProject:Bool{!busy && !exporting && !making4D}
 private func projectIO(_ action:String,_ url:URL,_ auxiliary:URL)throws{
  let p=Process()
  p.executableURL=root.appendingPathComponent(".venv/bin/python")
  p.arguments=["-I","-B",root.appendingPathComponent("app/mac_project.py").path,action,url.path,auxiliary.path]
  p.environment=workerEnvironment()
  try p.run()
  let timer=DispatchWorkItem{if p.isRunning{p.terminate()}}
  DispatchQueue.global().asyncAfter(deadline:.now()+300,execute:timer)
  p.waitUntilExit();timer.cancel()
  if p.terminationStatus==42{throw ProjectError.windows}
  guard p.terminationStatus==0 else{throw ProjectError.invalid}
 }
 func projectBytes()throws->Data{
  guard canUseProject,file.path != "/dev/null" else{throw ProjectError.invalid}
  guard SessionRecipe(self,"").effective.arguments(names) != nil else{throw ProjectError.invalid}
  let doc=MacProject(session:currentSession(),fingerprint:try SessionRecipe.digest(file),relative:nil,
   wishes:wishes,motion:motion,edited:edited,side:side,joint:joint,link:link,hud:hud,hidden:hiddenLayers,
   automatic:automatic4D,whole:whole4D,mode:UserDefaults.standard.integer(forKey:"vista"),tool:tool,candidates:candidates,members:nil,orbitalFill:orbitalFill)
  var files=[String:String]()
  if let out=output{
   files["result.json"]=out.path
   for light in [false,true]{
    let u=try SplatScene.url(out,file,light:light)
    if FileManager.default.fileExists(atPath:u.path){files[light ? "light.ta4d":"full.ta4d"]=u.path}
   }
  }
  if let ref=mapReference,tracking.maps{guard try Self.mapHash(ref)==doc.session.recipe.mapDigest else{throw ProjectError.invalid};files["reference.json"]=ref.path}
  let encoder=JSONEncoder();encoder.outputFormatting = .sortedKeys
  return try encoder.encode(ProjectRequest(document:doc,files:files))
 }
 func writeBytes(_ bytes:Data,_ url:URL)throws{
  let tmp=FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer{try? FileManager.default.removeItem(at:tmp)}
  try bytes.write(to:tmp,options:.withoutOverwriting)
  try projectIO("save",url,tmp)
 }
 func writeProject(_ url:URL)throws{
  try writeBytes(projectBytes(),url)
  projectURL=url;RecentVideo.save(self)
 }
 func saveProject(as copy:Bool=false){
  guard canUseProject,file.path != "/dev/null" else{return}
  var url=copy ? nil:projectURL
  if url==nil {
   let panel=NSSavePanel();panel.allowedContentTypes=[projectType]
   panel.nameFieldStringValue=(projectURL ?? file).deletingPathExtension().lastPathComponent+".mov3d"
   guard panel.runModal() == .OK else{return};url=panel.url
  }
  guard let url else{return}
  do{try writeProject(url);status=ui("Projeto salvo","Project saved")+" · "+url.lastPathComponent}
  catch{projectAlert(ui("Não foi possível salvar o projeto.","Could not save the project."))}
 }
 private func projectAlert(_ text:String){let alert=NSAlert();alert.messageText=text;alert.runModal()}
 func chooseProject(){
  let panel=NSOpenPanel();panel.allowedContentTypes=[projectType];panel.allowsMultipleSelection=false
  if panel.runModal() == .OK,let u=panel.url{openProject(u)}
 }
 func openProject(_ url:URL){
  guard url.isFileURL,url.pathExtension.lowercased()=="mov3d",canUseProject else{return}
  do{try restoreProject(url){
   let panel=NSOpenPanel();panel.allowedContentTypes=[.movie,.video]
   panel.message=ui("Localize o vídeo original deste projeto.","Locate the original video for this project.")
   return panel.runModal() == .OK ? panel.url:nil
  }}catch ProjectError.windows{
   projectAlert(ui("Este projeto foi criado na versão para Windows.","This project was created in the Windows version."))
  }catch ProjectError.unavailable{
   projectAlert(ui("Escolha o mesmo vídeo usado no projeto.","Choose the original video used in this project."))
  }catch{projectAlert(ui("Não foi possível abrir o projeto. Confira o arquivo.","Could not open the project. Check the file."))}
 }
 func restoreProject(_ url:URL,locate:()->URL?)throws{
  guard url.isFileURL,canUseProject else{throw ProjectError.invalid}
  let fm=FileManager.default,parent=support.appendingPathComponent("Projects.noindex",isDirectory:true)
  try fm.createDirectory(at:parent,withIntermediateDirectories:true)
  guard (try parent.resourceValues(forKeys:[.isSymbolicLinkKey])).isSymbolicLink==false else{throw ProjectError.invalid}
  let work=parent.appendingPathComponent(UUID().uuidString,isDirectory:true)
  try projectIO("read",url,work)
  var keep=false
  defer{if !keep{try? fm.removeItem(at:work)}}
  let doc=try JSONDecoder().decode(MacProject.self,from:Data(contentsOf:work.appendingPathComponent("project.json")))
  let old=doc.session,r=old.recipe
  guard let relative=doc.relative,(0...2).contains(doc.mode),(0...5).contains(doc.tool),
        old.start>=0,old.seconds>0,old.frame>=0,(1...6).contains(r.people),
        ["leve","padrao","maxima"].contains(r.quality),r.names.utf8.count<=4096,
        r.boxes.count+r.pins.count<=1024,doc.wishes.count<=1024,doc.link >= -1,doc.link<doc.wishes.count,
        doc.wishes.allSatisfy({w in (w.interage_com.map{doc.wishes.indices.contains($0)} ?? true) && (w.clique?.count ?? 2)==2}),
        (old.pose?.zoom ?? 1)>0,(old.pose?.zoom ?? 1)<100000,
        r.effective.arguments(r.names) != nil else{throw ProjectError.invalid}
  let result=old.result.map{_ in work.appendingPathComponent("result.json")}
  if let result{
   let d=try SceneData.read(result)
   guard old.frame<d.quadros,r.valid(d),d.tamanho.allSatisfy({$0<=100000}),d.time(d.quadros-1).isFinite else{throw ProjectError.invalid}
   if let mesh=d.areas["Corpo"]?.mhr,BodyMesh(work.appendingPathComponent(mesh.arquivo))==nil{throw ProjectError.invalid}
  }
  let ref=work.appendingPathComponent("reference.json")
  let hasRef=fm.fileExists(atPath:ref.path)
  if hasRef{guard try Self.mapHash(ref)==r.mapDigest else{throw ProjectError.invalid}}
  func matches(_ u:URL)->Bool{
   guard (try? u.resourceValues(forKeys:[.isRegularFileKey]).isRegularFile)==true else{return false}
   return (try? SessionRecipe.digest(u))==doc.fingerprint
  }
  let paths=[url.deletingLastPathComponent().appendingPathComponent(relative).standardizedFileURL,URL(fileURLWithPath:old.video)]
  guard let video=paths.first(where:matches) ?? locate() else{return}
  guard matches(video) else{throw ProjectError.unavailable}
  // Validate against a separate player before changing the open document or its recent items.
  let probe=Studio(restoring:false,readArguments:false)
  probe.load(video,result)
  guard probe.file==video,probe.output==result,old.start+old.seconds<=probe.total+0.16 else{throw ProjectError.invalid}
  let n=probe.data?.quadros ?? max(1,Int((old.seconds*probe.fps).rounded()))
  let bounds=CGRect(x:0,y:0,width:probe.width,height:probe.width/probe.ratio).insetBy(dx:-0.01,dy:-0.01)
  guard old.frame<n,r.boxes.allSatisfy({(0..<n).contains($0.frame) && !$0.rect.isEmpty && bounds.contains($0.rect)}),
        r.pins.allSatisfy({(0..<n).contains($0.frame) && bounds.contains($0.position)}) else{throw ProjectError.invalid}
  for name in ["full.ta4d","light.ta4d"] where doc.members?.contains(name)==true {
   guard let result else{throw ProjectError.invalid}
   _=try SplatScene(result,video,n,source:work.appendingPathComponent(name))
  }
  load(video,result)
  if result==nil{start=old.start;seconds=old.seconds;reset()}
  r.apply(self);floor=r.floor;mapReference=hasRef ? ref:nil
  light4D=old.light ?? false;automatic4D=doc.automatic;whole4D=doc.whole
  orbitalFill=min(2,max(0,doc.orbitalFill ?? (doc.whole ? 2:0)))
  viewpoint=old.pose ?? OrbitPose();showMesh=old.mesh ?? true;aligned=old.aligned ?? true
  selected=old.selection ?? [];who=old.target ?? "";actors=old.actors ?? true;surfaces=old.surfaces ?? true
  showPredictions=old.predictions ?? true;cloud=old.points ?? true;show4D=old.gauss ?? true
  solo4D=old.solo ?? false;focus4D=old.focus ?? false;compare4D=old.compare ?? false
  wishes=doc.wishes;motion=doc.motion;edited=doc.edited;side=doc.side;joint=doc.joint;link=doc.link
  applyDisplay(old);tool=doc.tool;candidates=doc.candidates;hiddenLayers=doc.hidden;hud=doc.hud
  UserDefaults.standard.set(doc.mode,forKey:"vista")
  seek(old.frame);undo?.removeAllActions();undoAvailable=false
  projectURL=url==Studio.recovery ? nil:url;keep=result != nil || hasRef;RecentVideo.save(self);home=false
  status=ui("Projeto aberto","Project opened")+" · "+url.lastPathComponent
 }
}

private struct GuideView:View {
 @Environment(\.dismiss) var dismiss
 var body:some View{
  VStack(alignment:.leading,spacing:14){
   Text(ui("Manual do MOV.3D","MOV.3D Guide")).font(.headline)
   Text(ui("Abra um vídeo. Ajuste as pontas da régua e escolha uma ferramenta à esquerda. Marque a área ou o ponto na câmera e clique em Rastrear nas propriedades.","Open a video. Adjust the range, choose a tool on the left, mark the area or point in camera view and click Track in Properties."))
   Text(ui("Espaço reproduz. Com o controle de reprodução em foco, I e O alteram o trecho e invalidam o rastreio atual. ⌘Z desfaz. Home e End vão às pontas. Shift + seta avança ou volta 10 quadros.","Space plays. With the playback slider focused, I and O change the range and clear the current track. Undo with ⌘Z. Home and End jump to the edges. Shift + arrow steps 10 frames."))
   Text(ui("Use a pinça ou a lupa na câmera. Option + clique afasta. Clique na porcentagem para ajustar. Na cena 3D, arraste para girar e use Shift para deslocar.","Pinch or use the magnifier in camera view. Option-click zooms out. Click the percentage to fit. Drag to orbit in 3D, hold Shift to pan."))
   Text(ui("Clique na cor da camada para trocá-la. Ative os rastros em Exibição. Lacunas e cortes interrompem o rastro.","Click a layer swatch to change its color. Enable trails in Display. Missing observations and cuts break the trail."))
   Text(ui("Quatro cantos gera um JSX para uma camada 2D no After Effects. Use a mesma resolução e o vídeo no início da composição. Normais usa a profundidade local. Interprete o RGB como dados, sem conversão de cor.","Corner Pin writes a JSX for a 2D layer in After Effects. Match resolution and place the video at comp start. Normals uses local depth. Interpret RGB as data without color conversion."))
   Text(ui("⌘S salva o projeto. Arquivo → Abrir cópia automática recupera a última cópia local. Guarde o vídeo junto do projeto.","⌘S saves the project. File → Open autosave restores the latest local copy. Keep the video with the project."))
   Button(ui("Fechar","Close")){dismiss()}.keyboardShortcut(.cancelAction)
  }.padding(22).frame(width:480).font(.system(size:13))
 }
}
private struct MapTools:View{
 @ObservedObject var s:Studio
 var body:some View{
  VStack(alignment:.leading,spacing:7){
   Text(ui("Superfície e luz","Surface and light")).font(.headline)
   if s.tool==4{
    Text(ui("No primeiro quadro, clique nos cantos a partir do superior esquerdo, em sentido horário.","On the first frame, click clockwise from top left.")).font(.caption)
    HStack{
     Button(ui("Início","First frame")){s.seek(0)}
     Button(ui("Desmarcar","Clear")){s.corners=[]}.disabled(s.corners.isEmpty)
     Text("\(s.corners.count)/4")
    }
    Button(ui("Rastrear e salvar JSX…","Track and save JSX…")){s.mapExport(false)}.disabled(s.corners.count != 4)
   }else{
    Button(ui("Marcar quatro cantos","Mark four corners")){s.tool=4;s.seek(0)}
   }
   Button(ui("Gerar normais • ProRes 4444…","Create normals • ProRes 4444…")){s.mapExport(true)}
   Text(ui("Usa profundidade local e FFmpeg. Saída com taxa de quadros constante.","Uses local depth and FFmpeg. Constant frame rate output.")).font(.caption).foregroundStyle(.secondary)
  }.disabled(!s.canUseProject)
 }
}
extension Studio {
 func mapExport(_ normals:Bool){
  guard canUseProject,normals || corners.count==4 else{return}
  pause()
  let ext=normals ? "mov":"jsx",name=normals ? "Normals":"Corner Pin"
  let panel=NSSavePanel()
  panel.nameFieldStringValue=file.deletingPathExtension().lastPathComponent+" - "+name+"."+ext
  panel.allowedContentTypes=[UTType(filenameExtension:ext) ?? .data]
  guard panel.runModal() == .OK,let url=panel.url else{return}
  guard !FileManager.default.fileExists(atPath:url.path) else{status=ui("Escolha um nome novo.","Choose a new name.");return}
  let task=Process(),pipe=Pipe()
  var env=workerEnvironment()
  env["PATH"]="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
  task.environment=env
  task.executableURL=root.appendingPathComponent(normals ? ".venv-sam31/bin/python":".venv/bin/python")
  let script=root.appendingPathComponent(normals ? "app/mac_normals.py":"app/mac_corners.py")
  var args=["-B",script.path,file.path,url.path,String(start),String(seconds)]
  if !normals{for p in corners{args.append(String(Double(p.x)));args.append(String(Double(p.y)))}}
  task.arguments=args;task.standardError=pipe;task.qualityOfService = .utility
  busy=true;cancelling=false;job=task;status=name+"…"
  do{try task.run()}catch{busy=false;job=nil;status=error.localizedDescription;return}
  let limit=DispatchWorkItem{if task.isRunning{task.terminate()}}
  DispatchQueue.global().asyncAfter(deadline:.now()+max(300,Double(frames)*15),execute:limit)
  DispatchQueue.global(qos:.utility).async{[weak self] in
   let log=pipe.fileHandleForReading.readDataToEndOfFile()
   task.waitUntilExit();limit.cancel()
   DispatchQueue.main.async{
    guard let s=self,s.job === task else{return}
    s.busy=false;s.job=nil
    let err=String(decoding:log.suffix(512),as:UTF8.self)
    s.status=task.terminationStatus==0 ? ui("Salvo em ","Saved to ")+url.path:(s.cancelling ? ui("Cancelado","Cancelled"):(err.isEmpty ? ui("Exportação interrompida","Export stopped"):err))
    s.cancelling=false
   }
  }
 }
 func backupWarning(){
  guard !backupFailed else{return}
  backupFailed=true;status=ui("Cópia automática indisponível. Use ⌘S.","Autosave unavailable. Use ⌘S.")
 }
 func scheduleRecovery(){
  backupPending?.cancel()
  if backupActive{backupDirty=true;return}
  guard canUseProject,!home,!playing,!seeking,output != nil || projectURL != nil || !corners.isEmpty || !rects.isEmpty || !dots.isEmpty else{return}
  let work=DispatchWorkItem{[weak self] in
   guard let s=self,s.canUseProject,!s.home,!s.playing,!s.seeking,!s.backupActive else{return}
   do{
    let bytes=try s.projectBytes()
    // Scrubbing alone must never copy an entire mesh or splat archive.
    var signature=try JSONSerialization.jsonObject(with:bytes) as? [String:Any] ?? [:]
    var doc=signature["document"] as? [String:Any] ?? [:]
    var session=doc["session"] as? [String:Any] ?? [:]
    session["frame"]=nil;doc["session"]=session;signature["document"]=doc
    let key=try JSONSerialization.data(withJSONObject:signature,options:.sortedKeys)
    guard key != s.lastBackup else{return}
    let path=Studio.recovery
    try FileManager.default.createDirectory(at:path.deletingLastPathComponent(),withIntermediateDirectories:true)
    let files=signature["files"] as? [String:String] ?? [:]
    var members=files.values.map{URL(fileURLWithPath:$0)}
    if let out=s.output,let name=s.data?.areas["Corpo"]?.mhr?.arquivo {
     guard name.hasSuffix(".npz"),(name as NSString).lastPathComponent==name else{throw ProjectError.invalid}
     members.append(out.deletingLastPathComponent().appendingPathComponent(name))
    }
    let sizes=try members.map{item -> Int in
     let meta=try item.resourceValues(forKeys:[.fileSizeKey,.isRegularFileKey,.isSymbolicLinkKey])
     guard meta.isRegularFile==true,meta.isSymbolicLink != true,let bytes=meta.fileSize else{throw ProjectError.invalid}
     return bytes
    }
    let free=try path.deletingLastPathComponent().resourceValues(forKeys:[.volumeAvailableCapacityKey]).volumeAvailableCapacity
    guard ProjectSpace.accepts(free:free,lengths:sizes,document:bytes.count) else{throw CocoaError(.fileWriteOutOfSpace)}
    s.backupActive=true;s.backupDirty=false
    DispatchQueue.global(qos:.utility).async{
     let result=Result{try s.writeBytes(bytes,path)}
     DispatchQueue.main.async{
      s.backupActive=false
      switch result{
      case .success:s.lastBackup=key;s.backupFailed=false
       if s.backupDirty{s.scheduleRecovery()}
      case .failure:s.backupWarning()
      }
     }
    }
   }catch{s.backupWarning()}
  }
  backupPending=work;DispatchQueue.main.asyncAfter(deadline:.now()+5,execute:work)
 }
}
