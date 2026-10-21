// A temporary, explicitly causal view of one archived BO decision.
function createBOReplayState(data, changed, schedule, cancel) {
  let selected=null, mode='before', timer=null;
  const clear=()=>{if(timer!==null){cancel(timer);timer=null;}};
  function current(){
    const frame=selected===null?data.final:data.frames[mode][selected-1];
    return {query:selected,mode,frame,isFinal:selected===null,
      trained:frame?frame.trained:(selected===null?data.total:mode==='before'?selected-1:selected)};
  }
  function restore(){clear();selected=null;changed(current());}
  function preview(query){
    if(!Number.isInteger(query)||query<1||query>data.total)throw new Error('Unknown original search point');
    clear();selected=query;changed(current());
    timer=schedule(()=>{timer=null;selected=null;changed(current());},data.preview_ms);
  }
  function setMode(value){
    if(value!=='before'&&value!=='after')throw new Error('Unknown posterior timing');
    mode=value;
    if(selected!==null)preview(selected);else changed(current());
  }
  return {current,preview,restore,setMode};
}

// Move labels, never observations. Leader lines preserve exact point locations.
function boQueryLabel(query,initial) {
  return query<=initial?'初'+query:'#'+String(query-initial).padStart(2,'0');
}

function layoutBOQueryLabels(points,width,height,measure,reserved=[]) {
  const occupied=reserved.slice(),labels=[];
  const overlap=(a,b)=>Math.max(0,Math.min(a.right,b.right)-Math.max(a.left,b.left))*
    Math.max(0,Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top));
  for(const point of points){
    const text=point.text??('#'+String(point.query).padStart(2,'0')),w=measure(text)+8,h=18;
    let best=null;
    for(let radius=17;radius<=197;radius+=15)for(let k=0;k<16;k++){
      const angle=-Math.PI/4+k*Math.PI/8;
      const x=Math.max(w/2+3,Math.min(width-w/2-3,point.x+radius*Math.cos(angle)));
      const y=Math.max(h/2+3,Math.min(height-h/2-3,point.y+radius*Math.sin(angle)));
      const box={left:x-w/2,right:x+w/2,top:y-h/2,bottom:y+h/2};
      const collisions=occupied.reduce((n,b)=>n+overlap(box,b),0)+points.reduce((n,p)=>
        n+overlap(box,{left:p.x-7,right:p.x+7,top:p.y-7,bottom:p.y+7}),0);
      const score=collisions*1e6+(x-point.x)**2+(y-point.y)**2;
      if(!best||score<best.score)best={...box,x,y,text,query:point.query,score};
    }
    occupied.push(best);labels.push(best);
  }
  return labels;
}
