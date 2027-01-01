"""Exercise the native clock and seek queue with a controllable player, without opening a window."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_swift_preview_clock():
    swift = shutil.which("swift")
    if not swift:
        pytest.skip("Needs Swift")
    source = (Path(__file__).parents[1] / "app/Studio.swift").read_text()

    def extract(start, end):
        a = source.index(start)
        return source[a:source.index(end, a)]

    script = """
struct CMTime: Equatable {
 let seconds:Double
 init(seconds:Double, preferredTimescale:Int){self.seconds=seconds}
 static let zero=CMTime(seconds:0,preferredTimescale:1)
}
final class AVPlayerItem {}
struct DispatchQueue {
 static let main=DispatchQueue()
 func async(_ action:()->Void){action()}
}
func ui(_ a:String,_ b:String)->String{a}
final class Player {
 var currentItem:AVPlayerItem?=AVPlayerItem()
 var head=CMTime.zero, seeks=[CMTime](), completions=[(Bool)->Void]()
 var running=false
 func currentTime()->CMTime{head}
 func pause(){running=false}
 func play(){running=true}
 func seek(to:CMTime,toleranceBefore:CMTime,toleranceAfter:CMTime,completionHandler:@escaping (Bool)->Void){
  seeks.append(to);completions.append(completionHandler)
 }
 func finish(_ ok:Bool=true){let t=seeks.removeFirst();if ok{head=t};completions.removeFirst()(ok)}
}
struct SceneData {
""" + extract(" struct Timing:Decodable", " let studio:SessionRecipe?") + """
 let quadros:Int, fps:Double, primeiro_quadro:Int
}
final class TestCache {
 var hits=[Double:Int]()
 func stop(){}
 func warm(_ s:Preview){}
 func image(_ t:CMTime)->Int?{hits[t.seconds]}
}
final class Preview {
 var looping=false,cached:Int?
 let cache=TestCache()
 var data:SceneData?, frame=0, frames=300, fps=30.0, start=0.0, total=10.0, seconds=10.0
 var still:Int?,trimming=false,playing=false,status=""
 let player=Player()
 struct Presented {let index:Int}
 var presented:Presented?
 func present(_ time:CMTime,expected:Int?=nil){}
""" + extract(" @Published private(set) var seeking", " init(restoring:").replace("@Published ", "") + extract(
        " func pause(){\n  player.pause()", " func reset(){pause()") + """
}
for rate in [24000.0/1001,24,25,30000.0/1001,30,50,60000.0/1001,60,120] {
 let d=SceneData(tempo:nil,quadros:18000,fps:rate,primeiro_quadro:212)
 for i in 0..<d.quadros {
  precondition(d.index(at:d.time(i))==i)
  precondition(d.index(at:d.time(i)+0.99/rate)==i)
 }
}
let times=[9.0,9.02,9.08,9.09,9.14]
let d=SceneData(tempo:.init(segundos:times),quadros:5,fps:25,primeiro_quadro:225)
for i in 1..<times.count {
 precondition(d.index(at:times[i]-0.00001)==i-1)
 precondition(d.index(at:times[i])==i)
}
// Export the same instant as scrubbing, even if the media clock rounds down.
let studio=Preview()
func stillTime(_ studio:Preview) -> Double {
""" + extract("    let at=CMTime(seconds:studio.", "    guard let cg=try? generator.copyCGImage") + """
 return at.seconds
}
for rate in [24.0,30000.0/1001,30.0,60.0,120.0] {
 studio.fps=rate
 studio.total=Double(studio.frames)/rate
 for k in 0..<studio.frames {
  studio.frame=k
  let time=stillTime(studio)
  precondition(time>Double(k)/rate && time<Double(k+1)/rate)
  precondition(studio.previewIndex((time*60000).rounded(.down)/60000)==k)
 }
}
studio.data=d;studio.frames=times.count;studio.total=9.15;studio.fps=25.0
for k in times.indices {
 studio.frame=k
 let end=k+1<times.count ? times[k+1] : studio.total
 precondition(times[k]<stillTime(studio) && stillTime(studio)<end)
 precondition(studio.previewIndex(stillTime(studio))==k)
}
let s=Preview()
s.seek(1);s.seek(150);s.seek(30);s.seek(5)
precondition(s.player.seeks.count==1 && s.frame==5 && s.renderFrame==nil)
s.player.finish()
precondition(s.renderFrame==1 && s.player.seeks.count==1)
s.toggle();precondition(!s.player.running)
s.player.finish()
precondition(s.renderFrame==5 && s.player.running)
s.pause();s.seek(20);s.player.finish(false)
precondition(s.frame==5 && !s.playing && !s.seeking)
s.seek(40);s.player.currentItem=AVPlayerItem();s.seek(8)
s.player.finish(false);precondition(s.seeking)
s.player.finish();precondition(!s.seeking && s.renderFrame==8)
s.data=d;s.start=9;s.frames=5;s.fps=25
for i in [4,2,0,3,1] {
 s.seek(i);s.player.finish()
 precondition(s.previewIndex(s.player.head.seconds)==i)
}
s.cache.hits[s.previewTime(3)]=3
s.seek(3);precondition(s.renderFrame==3 && s.cached==3)
s.seek(1);precondition(s.cached==nil && s.renderFrame==nil)
s.player.finish();s.player.finish();precondition(s.renderFrame==1)
s.seconds=0.18;s.toggle()
s.presented=Preview.Presented(index:2)
s.advancePreview(9.141);precondition(s.renderFrame==2)
s.presented=nil;precondition(s.renderFrame==nil)
s.advancePreview(9.141);precondition(s.frame==4 && s.playing)
s.advancePreview(9.179);precondition(s.frame==4 && s.playing)
s.advancePreview(9.18);precondition(!s.playing && s.frame==4)
s.player.finish();s.looping=true;s.toggle();s.player.finish()
s.advancePreview(9.18);s.advancePreview(9.19)
precondition(s.frame==0 && s.playing && s.seeking && s.player.seeks.count==1)
s.player.finish();precondition(s.player.running && s.frame==0)
s.advancePreview(10,ended:true);s.player.finish(false)
precondition(!s.playing && !s.player.running && !s.seeking)
s.frames=1;s.toggle();s.player.finish();s.advancePreview(10,ended:true)
precondition(!s.playing)
"""
    subprocess.run([swift, "-"], input=script, text=True, check=True, timeout=30)


def test_native_overlay_order():
    """Changing the insertion order or hiding a layer must preserve the remaining stack."""
    swift = shutil.which("swift")
    if not swift:
        pytest.skip("Needs Swift")
    source = (Path(__file__).parents[1] / "app/Studio.swift").read_text()
    start = source.index("struct Stage:View {")
    draw = source[start:source.index("  func spot(_ t:Target)", start)]
    ordering = next(x for x in draw.splitlines() if "let orderedIDs=" in x)
    assert draw.count(" in orderedIDs") == 3
    assert " in d.areas{" not in draw and " in d.areas where " not in draw
    assert draw.index("badges.append(") < draw.index("panelContext.stroke(wire")
    assert draw.index("panelContext.stroke(wire") < draw.index("for badge in badges{")
    assert draw.index("for badge in badges{") < draw.index("ctx.draw(badge.text")
    script = """
struct D { let areas:[String:Int] }
func ids(_ keys:[String],_ hidden:Set<String>)->[String] {
 let d=D(areas:Dictionary(uniqueKeysWithValues:keys.enumerated().map{($0.element,$0.offset)}))
""" + ordering + """
 return orderedIDs.filter{!hidden.contains($0)}
}
let keys=["Cão","Coral","Superficie_1","Convexo","Mão_direita","Esfera","Ponto_1"]
for k in keys.indices {
 let run=Array(keys[k...])+Array(keys[..<k])
 precondition(ids(run,[])==keys.sorted())
 for target in run {
  precondition(ids(run,[target])==ids(run.filter{$0 != target},[]))
 }
}
precondition(ids([],[]).isEmpty && ids(keys,Set(keys)).isEmpty)
"""
    subprocess.run([swift, "-"], input=script, text=True, check=True, timeout=30)
