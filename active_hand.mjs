// Select the hand used for signing from up to two MediaPipe detections.
// The rule uses geometry/motion only, independent of jamo probabilities or labels.
// Coordinates use the image diagonal as a unit to be aspect-ratio invariant.
const TRACK_GAP_MS = 500;
const MAX_PALM_DISTANCE = .25;
const MOTION_DECAY_MS = 700;
const MOTION_WEIGHT_S = .35;
const SWITCH_MARGIN = 1.15;
const PALM = [0, 5, 9, 13, 17];

function distance(a,b) { return Math.hypot(a[0]-b[0], a[1]-b[1]); }
function shape(landmarks,width,height) {
  const diagonal = Math.hypot(width,height) || 1;
  const pts=landmarks.map(p=>[p.x*width/diagonal,p.y*height/diagonal]);
  const center=[0,1].map(k=>PALM.reduce((sum,i)=>sum+pts[i][k],0)/PALM.length);
  const size=Math.max(...PALM.slice(1).map(i=>distance(pts[0],pts[i])),distance(pts[5],pts[17]));
  return {pts,center,size};
}

export function makeActiveHandSelector() {
  let tracks=[], nextId=0, selectedId=null;
  return {
    select(hands,width,height,now) {
      const current=hands.map((landmarks,index)=>({index,...shape(landmarks,width,height)}));
      tracks=tracks.filter(t=>now-t.time<=TRACK_GAP_MS);
      // Match by palm position rather than the order returned by the detector
      // or the detector's potentially noisy Left/Right classification.
      const pairs=current.flatMap((candidate,i)=>tracks.map((track,j)=>({
        i,j,cost:distance(candidate.center,track.center)
      }))).filter(pair=>pair.cost<=MAX_PALM_DISTANCE).sort((a,b)=>a.cost-b.cost);
      const matched=new Map(), used=new Set();
      for(const pair of pairs) {
        if(!matched.has(pair.i)&&!used.has(pair.j)) {
          matched.set(pair.i,tracks[pair.j]); used.add(pair.j);
        }
      }
      for(const [i,c] of current.entries()) {
        const old=matched.get(i);
        c.id=old?.id??nextId++;
        c.time=now;
        c.activity=0;
        if(old&&now>old.time) {
          const dt=now-old.time;
          const speed=c.pts.reduce((sum,p,k)=>sum+distance(p,old.pts[k]),0)/c.pts.length/(dt/1000);
          const retain=Math.exp(-dt/MOTION_DECAY_MS);
          c.activity=retain*old.activity+(1-retain)*speed;
        }
        c.score=c.size+MOTION_WEIGHT_S*c.activity;
      }
      tracks=[...current,...tracks.filter((_,j)=>!used.has(j))];
      if(!current.length) return {index:-1,switched:false,trackId:null};
      const best=current.reduce((a,b)=>b.score>a.score?b:a);
      const previous=current.find(c=>c.id===selectedId);
      const selected=previous&&best.score<=previous.score*SWITCH_MARGIN?previous:best;
      const switched=selectedId!==null&&selected.id!==selectedId;
      selectedId=selected.id;
      return {index:selected.index,switched,trackId:selected.id};
    },
    reset(){tracks=[];nextId=0;selectedId=null;}
  };
}
