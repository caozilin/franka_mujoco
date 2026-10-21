const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');

function setup(){
  const scope={};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../visualizations/bo_replay_state.js'),'utf8'),scope);
  const total=26,initial=10;
  const data={total,initial,preview_ms:4000,final:{trained:total},frames:{
    before:Array.from({length:total},(_,i)=>i>=initial?{trained:i}:null),
    after:Array.from({length:total},(_,i)=>i+1>=initial?{trained:i+1}:null)}};
  let id=0,latest=null;
  const timers=new Map();
  const state=scope.createBOReplayState(data,s=>latest=s,(fn,ms)=>{timers.set(++id,{fn,ms});return id;},id=>timers.delete(id));
  return {state,timers,get latest(){return latest}};
}

test('click shows causal prefix then restores final surface after four seconds',()=>{
  const s=setup();assert.equal(s.state.current().trained,26);
  s.state.preview(18);assert.equal(s.latest.trained,17);assert.equal(s.latest.query,18);
  const timer=[...s.timers.values()][0];assert.equal(timer.ms,4000);
  timer.fn();assert.equal(s.latest.isFinal,true);assert.equal(s.latest.trained,26);
});

test('initialization has no invented decision GP; after #10 may use ten real feedbacks',()=>{
  const s=setup();s.state.preview(10);assert.equal(s.latest.frame,null);
  s.state.setMode('after');assert.equal(s.latest.trained,10);
  s.state.preview(3);assert.equal(s.latest.frame,null);
});

test('selection or timing change cancels previous timer; explicit restore clears it',()=>{
  const s=setup();s.state.preview(11);s.state.preview(19);
  assert.equal(s.timers.size,1);assert.equal(s.latest.trained,18);
  s.state.setMode('after');assert.equal(s.timers.size,1);assert.equal(s.latest.trained,19);
  s.state.restore();assert.equal(s.timers.size,0);assert.equal(s.latest.query,null);
  assert.throws(()=>s.state.preview(0));assert.throws(()=>s.state.setMode('future'));
});

test('all 26 query labels stay readable even when projected points coincide',()=>{
  const scope={Math};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../visualizations/bo_replay_state.js'),'utf8'),scope);
  for(const width of [360,736]){
    const points=Array.from({length:26},(_,i)=>({query:i+1,x:width/2,y:200}));
    const original=JSON.stringify(points);
    const labels=scope.layoutBOQueryLabels(points,width,400,t=>t.length*7);
    assert.equal(labels.length,26);assert.equal(JSON.stringify(points),original);
    assert.equal(labels[0].text,'#01');assert.equal(labels[25].text,'#26');
    for(let i=0;i<labels.length;i++){
      const a=labels[i];assert.ok(a.left>=0&&a.right<=width&&a.top>=0&&a.bottom<=400);
      for(let j=0;j<i;j++){
        const b=labels[j];
        assert.ok(a.right<=b.left||b.right<=a.left||a.bottom<=b.top||b.bottom<=a.top);
      }
    }
  }
});

test('initialization is excluded from BO choice numbering without changing history indices',()=>{
  const scope={Math};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../visualizations/bo_replay_state.js'),'utf8'),scope);
  assert.equal(scope.boQueryLabel(1,10),'初1');
  assert.equal(scope.boQueryLabel(10,10),'初10');
  assert.equal(scope.boQueryLabel(11,10),'#01');
  assert.equal(scope.boQueryLabel(26,10),'#16');
  const labels=scope.layoutBOQueryLabels([{query:11,text:scope.boQueryLabel(11,10),x:100,y:100}],360,400,t=>t.length*7);
  assert.equal(labels[0].query,11);assert.equal(labels[0].text,'#01');
  const s=setup();s.state.preview(11);assert.equal(s.latest.trained,10);
});

test('clearance threshold segments are interpolated at 5mm, not invented failed velocities',()=>{
  const scope={};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../visualizations/bo_prediction_maps.js'),'utf8'),scope);
  const frame={axes:[[0,30],[0,30]],clearance_mean_mm:[0,0,10,10]};
  const lines=scope.boThresholdSegments(frame,'clearance_mean_mm',5);
  assert.equal(lines.length,1);
  assert.equal(lines[0][0][0],15);assert.equal(lines[0][1][0],15);
  frame.clearance_mean_mm=[60,60,60,60];
  assert.equal(scope.boThresholdSegments(frame,'clearance_mean_mm',5).length,0);
  frame.clearance_mean_mm=[null,60,60,60];
  assert.equal(scope.boThresholdSegments(frame,'clearance_mean_mm',5).length,0);
  assert.equal(scope.boMapCells(frame,'clearance_mean_mm',false).length,0);
  frame.ground_truth=true;frame.solver_probability=[0,1,0,1];
  const cells=scope.boMapCells(frame,'solver_probability',true);
  assert.equal(cells.length,4);assert.ok(cells.every(c=>c.value===0||c.value===1));
});
