#!/usr/bin/env python3
"""
Bowling Lane Usage Monitor -- bowling-centre lane analytics

Person tracking in approach/seating zones at a bowling
centre: bowlers on the approach, group size in view,
per-zone busy time and utilisation, APPROACH CROWDED
and LANE GROUP LARGE flags, a live board and a
timestamped event log, from one fixed camera. Lane
usage analytics -- visible people only; scores, pins
and shot quality are not judged.

What it does:
    * Detection -- YOLOv8n via OpenCV DNN (yolov8n.onnx
      shipped in this package, no torch/ultralytics at
      run time), every 3rd frame, COCO person class,
      confidence threshold --conf (default 0.25).
      Whole-frame detection (people are large in
      frame; tiled detection split the bowler into
      partial boxes in testing, so it is off -- TILE).
    * Zones -- APPROACH (the lane approach in the left/
      centre foreground), SEATING (right background)
      and BALL RETURN (left background) polygons in the
      1280x720 working frame, fitted to the demo
      footage opening view. Redraw ZONES for your own
      centre/camera. A tracked person belongs to the
      zone containing their box centre.
    * Per-zone count, peak, busy time and utilisation;
      total people in view and peak.
    * APPROACH CROWDED when >= --crowded-count people
      (default 2 -- only the bowler should be on the
      approach) are in APPROACH sustained
      --flag-seconds (3 s). LANE GROUP LARGE when total
      people >= --capacity (default 6) for the same
      period. A brief flicker (<= 1.5 s) does not reset
      a streak.
    * Live board, timestamped event log, end summary.

Honest limits:
    * Visible people only: someone behind a pillar, out
      of frame, or seated low behind the return can be
      missed. Counts are track segments, not distinct
      people; a fragmented track starts a new segment.
    * Zone assignment is by box centre in image space.
      If the camera moves or pans, fixed zones no longer
      sit on the approach/seating -- the demo clip itself
      pans to the empty lanes after the shot, and those
      seconds honestly read as nobody in any zone.
      Scores and pins are never read.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (rendered bowling centre,
                same zones, fed through the SAME tracking/
                zone logic via colour-blob detection on
                the rendered pixels; never reads ground
                truth. Internal logic check only.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python bowling_lane_usage_monitor.py --source pick
    python bowling_lane_usage_monitor.py
    python bowling_lane_usage_monitor.py --source 0
    python bowling_lane_usage_monitor.py --source clip.mp4 --loop --out demo.mp4
    python bowling_lane_usage_monitor.py --simulate --duration 31 --out sim.mp4

Notes: no arguments (or --source pick) opens a file
picker. Press Q to quit.

Author: Abdul Hanan
"""
TITLE = "Bowling Lane Usage Monitor"
CLASSES = {0: "person"}
TILE = False  # whole-frame: subjects are large; tiling split them into partial boxes in testing
DEFAULT_CROWDED = 2
DEFAULT_CAPACITY = 6
ZONES = [
    ("APPROACH", [(180,330),(820,330),(820,720),(180,720)], (220,390)),
    ("SEATING", [(820,200),(1280,200),(1280,720),(820,720)], (860,260)),
    ("BALL RETURN", [(0,200),(180,200),(180,720),(0,720)], (10,260)),
]

def headline(mon):
    return (f"PEOPLE {mon.now_total.get('person',0)}   "
            f"PEAK {mon.peak_total.get('person',0)}")

def evaluate_flags(mon, t):
    approach = mon.zones[0].now.get("person", 0)
    mon._flag("APPROACH CROWDED", approach >= mon.args.crowded_count,
              mon.args.flag_seconds, t, f"{approach} people on the approach")
    total = mon.now_total.get("person", 0)
    mon._flag("LANE GROUP LARGE", total >= mon.args.capacity,
              mon.args.flag_seconds, t, f"{total} people in view")

def _figure(img,x,y,h=170):
    cv2.ellipse(img,(int(x),int(y)),(30,h//2),0,0,360,(255,0,255),-1)
    cv2.circle(img,(int(x),int(y-h//2-18)),19,(255,0,255),-1)

def render_sim(t):
    """Rendered bowling centre, same zones, judged from
    pixels only. 2 on the approach, 3 in seating, 1 at the
    return (6 total), so both flags should fire."""
    import numpy as np, cv2, math
    img=np.full((720,1280,3),(90,60,110),np.uint8)
    cv2.rectangle(img,(0,430),(1280,720),(190,170,140),-1)
    for (_n,poly,_pos),col in zip(ZONES,ZONE_COLOURS):
        cv2.polylines(img,[np.array(poly,np.int32)],True,col,4)
    spots=[(350,540),(600,540),(900,500),(1050,540),(1180,500),(90,520)]
    for k,(x,y) in enumerate(spots):
        _figure(img,x+8*math.sin(t*0.8+k*1.3),y+4*math.cos(t*0.6+k))
    cv2.putText(img,"SIMULATION - internal logic check only",(30,50),
                cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)
    return img

import argparse, math, os, sys
import cv2
import numpy as np

WORK_W, WORK_H = 1280, 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
CANVAS_W, CANVAS_H = VIDEO_W, VIDEO_H + STRIP_H
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolov8n.onnx")
ZONE_COLOURS = [(0,220,120),(0,200,255),(255,160,0)]
TRACK_COLOURS = [(255,0,255),(0,255,255),(0,255,0),(255,128,0),(128,0,255),(0,128,255),(255,255,0),(255,0,128)]

def zone_of(point):
    for i,(_n,poly,_p) in enumerate(ZONES):
        if cv2.pointPolygonTest(np.array(poly,np.float32),(float(point[0]),float(point[1])),False)>=0:
            return i
    return None

class YoloDetector:
    """YOLOv8n via OpenCV DNN (whole-frame; optional 2x2 tiling via TILE)."""
    def __init__(self, conf=0.25):
        self.net = cv2.dnn.readNetFromONNX(MODEL); self.conf = conf
    def _frame(self, frame):
        blob = cv2.dnn.blobFromImage(frame,1/255.0,(640,640),(0,0,0),swapRB=True)
        self.net.setInput(blob); out = self.net.forward()[0]
        dets=[]
        for cls_id,label in CLASSES.items():
            scores = out[4+cls_id]; idx=np.where(scores>self.conf)[0]
            boxes,confs=[],[]
            for j in idx:
                cx,cy = out[0,j]/640*WORK_W, out[1,j]/640*WORK_H
                w,h = out[2,j]/640*WORK_W, out[3,j]/640*WORK_H
                boxes.append([cx-w/2,cy-h/2,w,h]); confs.append(float(scores[j]))
            if boxes:
                keep=cv2.dnn.NMSBoxes(boxes,confs,self.conf,0.45)
                for k in np.array(keep).flatten():
                    dets.append((tuple(boxes[k]),confs[k],label))
        return dets
    def detect(self, frame):
        if not TILE:
            return self._frame(frame)
        dets=[]; tw,th=768,432; scale=tw/WORK_W
        for ty in (0,WORK_H-th):
            for tx in (0,WORK_W-tw):
                tile=cv2.resize(frame[ty:ty+th,tx:tx+tw],(WORK_W,WORK_H))
                for (x,y,w,h),conf,label in self._frame(tile):
                    dets.append(((tx+x*scale,ty+y*scale,w*scale,h*scale),conf,label))
        dets.sort(key=lambda d:-d[1]); uniq=[]
        for det in dets:
            x,y,w,h=det[0]; cx,cy=x+w/2,y+h/2; dup=False
            for u in uniq:
                if u[2]!=det[2]: continue
                ux,uy,uw,uh=u[0]
                ix=max(0.0,min(x+w,ux+uw)-max(x,ux)); iy=max(0.0,min(y+h,uy+uh)-max(y,uy))
                inter=ix*iy; union=w*h+uw*uh-inter
                centre_inside=(ux-0.1*uw<=cx<=ux+1.1*uw and uy-0.1*uh<=cy<=uy+1.1*uh)
                x_overlap=ix/max(1.0,min(w,uw)); y_gap=max(0.0,max(y,uy)-min(y+h,uy+uh))
                split_box=x_overlap>0.5 and y_gap<0.5*min(h,uh)
                if (union>0 and inter/union>0.30) or centre_inside or split_box or (cx-(ux+uw/2))**2+(cy-(uy+uh/2))**2<=625:
                    dup=True; break
            if not dup: uniq.append(det)
        return uniq

def blob_detections(frame):
    """Simulation colour-blob source judged from rendered pixels only:
    magenta = person, cyan = dog (when dogs are a tracked class)."""
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV); dets=[]
    specs=[((140,120,80),(160,255,255),"person")]
    if "dog" in CLASSES.values():
        specs.append(((85,120,80),(95,255,255),"dog"))
    for lo,hi,label in specs:
        mask=cv2.inRange(hsv,lo,hi)
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
        cnts,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c)>500:
                x,y,w,h=cv2.boundingRect(c)
                dets.append(((float(x),float(y),float(w),float(h)),1.0,label))
    return dets

class Track:
    _next=1
    def __init__(self,box,label,t):
        self.id=Track._next; Track._next+=1
        self.box=box; self.label=label; self.centre=self._centre(box)
        self.vel=(0.0,0.0); self.first=self.last=t; self.missed=0
        self.zone=zone_of(self.centre)
    @staticmethod
    def _centre(box):
        x,y,w,h=box; return (x+w/2,y+h/2)
    def update(self,box,t,dt):
        c=self._centre(box)
        if dt>0:
            vx=(c[0]-self.centre[0])/dt; vy=(c[1]-self.centre[1])/dt
            self.vel=(0.7*self.vel[0]+0.3*vx,0.7*self.vel[1]+0.3*vy)
        self.box,self.centre=box,c; self.last,self.missed=t,0; self.zone=zone_of(c)

class ZoneState:
    def __init__(self,name):
        self.name=name; self.now={}; self.peak={}; self.busy_seconds=0.0; self.subject_seconds=0.0

class Monitor:
    def __init__(self,args):
        self.args=args; self.zones=[ZoneState(n) for n,_p,_pos in ZONES]
        self.tracks=[]; self.events=[]; self.rounds=self.detections=0
        self.tracks_total=0; self.elapsed=0.0; self._last_t=None
        self.now_total={}; self.peak_total={}
        self.flags={}
    def reset_inflight(self,t):
        self.events.append((t,"tracks reset at loop wrap (zone totals kept)"))
        self.tracks=[]
        for z in self.zones: z.now={}
    def _flag(self,name,condition,sustain,t,detail):
        st=self.flags.setdefault(name,[None,False,0,False,None])
        if condition:
            if st[0] is None: st[0],st[1]=t,False
            st[4]=t; held=t-st[0]; st[3]=held>=sustain
            if st[3] and not st[1]:
                st[1]=True; st[2]+=1
                self.events.append((t,f"{name}: {detail} (sustained {held:.1f} s)"))
        elif st[0] is not None and st[4] is not None and t-st[4]<=1.5:
            st[3]=False
        else:
            st[0],st[1],st[3],st[4]=None,False,False,None
    def update(self,dets,t):
        self.rounds+=1
        dt=0.0 if self._last_t is None else t-self._last_t
        self._last_t=t; self.elapsed=max(self.elapsed,t); self.detections+=len(dets)
        pairs=[]
        for tr in self.tracks:
            gap=min(t-tr.last,1.0)
            px=tr.centre[0]+tr.vel[0]*gap; py=tr.centre[1]+tr.vel[1]*gap
            for det in dets:
                if det[2]!=tr.label: continue
                c=Track._centre(det[0]); d=math.hypot(c[0]-px,c[1]-py)
                if d<220.0: pairs.append((d,tr,det))
        pairs.sort(key=lambda p:p[0]); matched_t,matched_d=set(),set()
        for _d,tr,det in pairs:
            if id(tr) in matched_t or id(det) in matched_d: continue
            matched_t.add(id(tr)); matched_d.add(id(det)); tr.update(det[0],t,dt)
        for tr in self.tracks:
            if id(tr) not in matched_t: tr.missed+=1
        for det in dets:
            if id(det) not in matched_d:
                self.tracks.append(Track(det[0],det[2],t)); self.tracks_total+=1
        self.tracks=[tr for tr in self.tracks if tr.missed<=15]
        counts=[dict() for _ in self.zones]; totals={}
        for tr in self.tracks:
            if tr.missed: continue
            totals[tr.label]=totals.get(tr.label,0)+1
            if tr.zone is not None:
                counts[tr.zone][tr.label]=counts[tr.zone].get(tr.label,0)+1
        self.now_total=totals
        for k,v in totals.items(): self.peak_total[k]=max(self.peak_total.get(k,0),v)
        for zone,count in zip(self.zones,counts):
            zone.now=count
            for k,v in count.items(): zone.peak[k]=max(zone.peak.get(k,0),v)
            n=sum(count.values())
            if n>0: zone.busy_seconds+=dt; zone.subject_seconds+=n*dt
        evaluate_flags(self,t)
    def utilisation(self,zone):
        return 0.0 if self.elapsed<=0 else 100.0*zone.busy_seconds/self.elapsed
    def active_flags(self):
        return [n for n,st in self.flags.items() if st[3]]

def draw_canvas(frame,mon,t):
    canvas=np.full((CANVAS_H,CANVAS_W,3),(28,28,28),np.uint8)
    small=cv2.resize(frame,(VIDEO_W,VIDEO_H)); sx,sy=VIDEO_W/WORK_W,VIDEO_H/WORK_H
    overlay=small.copy()
    for (_n,poly,_pos),col in zip(ZONES,ZONE_COLOURS):
        pts=np.array([(int(x*sx),int(y*sy)) for x,y in poly],np.int32)
        cv2.fillPoly(overlay,[pts],col)
    small=cv2.addWeighted(overlay,0.10,small,0.90,0)
    for (name,poly,pos),col,zone in zip(ZONES,ZONE_COLOURS,mon.zones):
        pts=np.array([(int(x*sx),int(y*sy)) for x,y in poly],np.int32)
        cv2.polylines(small,[pts],True,col,2)
        detail=" ".join(f"{k}:{v}" for k,v in sorted(zone.now.items())) or "0"
        label=f"{name} {detail}"
        lx,ly=int(pos[0]*sx),int(pos[1]*sy)
        lx=max(4,min(lx,VIDEO_W-20-len(label)*11)); ly=max(28,min(ly,VIDEO_H-6))
        cv2.rectangle(small,(lx-6,ly-24),(lx+14+len(label)*11,ly+4),(20,20,20),-1)
        cv2.putText(small,label,(lx,ly-4),cv2.FONT_HERSHEY_SIMPLEX,0.55,col,2)
    for tr in mon.tracks:
        if tr.missed>3: continue
        x,y,w,h=tr.box; col=TRACK_COLOURS[(tr.id-1)%len(TRACK_COLOURS)]
        q1=(int(x*sx),int(y*sy)); q2=(int((x+w)*sx),int((y+h)*sy))
        cv2.rectangle(small,q1,q2,col,2)
        label=f"#{tr.id} {tr.label}"; ly=max(24,q1[1])
        cv2.rectangle(small,(q1[0],ly-24),(q1[0]+14+len(label)*11,ly),(20,20,20),-1)
        cv2.putText(small,label,(q1[0]+6,ly-7),cv2.FONT_HERSHEY_SIMPLEX,0.55,col,2)
    canvas[:VIDEO_H,:VIDEO_W]=small; by=VIDEO_H
    active=mon.active_flags()
    if active:
        status="  |  ".join(active); head_col=(40,40,180)
    else:
        status=headline(mon); head_col=(70,110,60)
    cv2.rectangle(canvas,(0,by),(CANVAS_W,by+52),head_col,-1)
    cv2.putText(canvas,status[:58],(18,by+38),cv2.FONT_HERSHEY_SIMPLEX,0.85,(255,255,255),2)
    cv2.putText(canvas,f"t = {t:5.1f} s",(CANVAS_W-150,by+38),cv2.FONT_HERSHEY_SIMPLEX,0.75,(255,255,255),2)
    rows=[]
    for zone in mon.zones:
        peak=" ".join(f"{k}:{v}" for k,v in sorted(zone.peak.items())) or "0"
        rows.append(f"{zone.name} peak {peak} busy {zone.busy_seconds:.0f}s util {mon.utilisation(zone):.0f}%")
    rows.append(f"track segments {mon.tracks_total}  detections {mon.detections}  rounds {mon.rounds}")
    rows.append("flags: "+(", ".join(f"{n} x{st[2]}" for n,st in mon.flags.items() if st[2]) or "none yet"))
    for i,row in enumerate(rows[:5]):
        cv2.putText(canvas,row,(18,by+80+i*24),cv2.FONT_HERSHEY_SIMPLEX,0.55,(220,220,220),2)
    return canvas

def pick_file():
    import tkinter as tk
    from tkinter import filedialog
    root=tk.Tk(); root.withdraw()
    path=filedialog.askopenfilename(title="Choose a video",filetypes=[("Video","*.mp4 *.avi *.mov *.mkv"),("All","*.*")])
    root.destroy(); return path or None

def main():
    ap=argparse.ArgumentParser(description=TITLE)
    ap.add_argument("--source",default=None,help="video path, webcam index, or 'pick'")
    ap.add_argument("--simulate",action="store_true")
    ap.add_argument("--duration",type=float,default=30.0)
    ap.add_argument("--loop",action="store_true")
    ap.add_argument("--out",default="output.mp4")
    ap.add_argument("--crowded-count",type=int,default=DEFAULT_CROWDED)
    ap.add_argument("--capacity",type=int,default=DEFAULT_CAPACITY)
    ap.add_argument("--flag-seconds",type=float,default=3.0)
    ap.add_argument("--conf",type=float,default=0.25)
    ap.add_argument("--no-display",action="store_true")
    args=ap.parse_args()
    mon=Monitor(args); cap=detector=None
    if not args.simulate:
        src=args.source
        if src is None or src=="pick":
            src=pick_file()
            if not src: print("No file chosen."); return 1
        cap=cv2.VideoCapture(int(src) if str(src).isdigit() else src)
        if not cap.isOpened(): print(f"Cannot open source: {src}"); return 1
        detector=YoloDetector(conf=args.conf)
    writer=cv2.VideoWriter(args.out,cv2.VideoWriter_fourcc(*"mp4v"),FPS,(CANVAS_W,CANVAS_H))
    total_frames=int(args.duration*FPS); loops=0; i=-1
    for i in range(total_frames):
        t=i/FPS
        if args.simulate:
            frame=render_sim(t)
        else:
            ok,frame=cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES,0); loops+=1
                    mon.events.append((t,f"video loop {loops} (source restarted; tracks reset)"))
                    mon.reset_inflight(t); ok,frame=cap.read()
                if not ok: break
            frame=cv2.resize(frame,(WORK_W,WORK_H))
        if i%3==0:
            dets=blob_detections(frame) if args.simulate else detector.detect(frame)
            mon.update(dets,t)
        canvas=draw_canvas(frame,mon,t); writer.write(canvas)
        if not args.no_display:
            cv2.imshow(TITLE,canvas)
            if cv2.waitKey(1)&0xFF in (ord("q"),ord("Q")): break
    writer.release()
    if cap: cap.release()
    if not args.no_display: cv2.destroyAllWindows()
    base=os.path.splitext(args.out)[0]
    with open(base+"_events.log","w") as f:
        for t,msg in mon.events: f.write(f"[{t:7.2f}s] {msg}\n")
    lines=[f"frames written: {i+1}",f"detection rounds: {mon.rounds}",f"video loops: {loops}",
           f"detections: {mon.detections}",f"track segments: {mon.tracks_total}"]
    for k in sorted(set(list(mon.peak_total)+list(mon.now_total))):
        lines.append(f"peak {k}: {mon.peak_total.get(k,0)}")
        lines.append(f"{k} at end: {mon.now_total.get(k,0)}")
    for zone in mon.zones:
        peak=" ".join(f"{k}:{v}" for k,v in sorted(zone.peak.items())) or "0"
        lines.append(f"{zone.name}: peak {peak}, busy {zone.busy_seconds:.1f}s, utilisation {mon.utilisation(zone):.1f}%, subject-seconds {zone.subject_seconds:.1f}")
    for name,st in mon.flags.items(): lines.append(f"flag {name}: {st[2]}")
    summary="\n".join(lines)+"\n"
    with open(base+"_summary.txt","w") as f: f.write(summary)
    print(summary); print(f"events: {len(mon.events)} -> {base}_events.log")
    return 0

if __name__=="__main__":
    sys.exit(main())
