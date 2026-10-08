const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');
const script=fs.readFileSync(path.join(__dirname,'../tasktol/teleop/templates/coupled_orbit_controls.js'),'utf8');
const metricScript=fs.readFileSync(path.join(__dirname,'../tasktol/teleop/templates/coupled_metric_surfaces.js'),'utf8');

test('metric multi-select overlays percentages; single-select keeps units; zero nominal is explicit',()=>{
  const scope={Math};vm.runInNewContext(metricScript,scope);
  const item={metrics:[
    {label:'速度',unit:'rad/s',nominal:10,points:[{z:-1,relative:-10}],best:{z:-1,relative:-10}},
    {label:'加速度',unit:'rad/s²',nominal:100,points:[{z:5,relative:5}],best:{z:5,relative:5}},
    {label:'mY',unit:'',nominal:0,points:[{z:1000,relative:null}],best:null},
    {label:'σmin',unit:'',nominal:1,points:[{z:0.5,relative:50}],best:{z:0.5,relative:50}},
  ]};
  const build=scope.coupledMetricLayers;
  const one=build(item,[true,false,false,false]);
  assert.equal(one.relative,false);assert.equal(one.layers[0].points[0].z,-1);
  assert.equal(one.label,'Δ速度 (rad/s)');
  const many=build(item,[true,true,false,true]);
  assert.equal(many.relative,true);assert.equal(many.layers.length,3);
  assert.deepEqual(Array.from(many.layers,m=>m.points[0].z),[-10,5,50]);
  assert.equal(many.layers[2].best.z,50);assert.equal(many.label,'相对名义指标变化 (%)');
  const zero=build(item,[true,false,true,false]);
  assert.equal(zero.layers.length,1);assert.equal(zero.unavailable[0],'mY');
  assert.ok(zero.bounds[1]<1000);
  const empty=build(item,[false,false,false,false]);
  assert.equal(empty.layers.length,0);assert.equal(empty.label,'请选择指标');
});

test('saved choices follow identities when jerk is replaced by sigma_min',()=>{
  const scope={};vm.runInNewContext(metricScript,scope);
  const item={metrics:['velocity','acceleration','manipulability','sigma_min'].map(key=>({key}))};
  const restored=scope.coupledMetricSelection(item,{metrics:[true,false,true,true]});
  assert.deepEqual(Array.from(restored),[true,false,true,false]);
  const current=scope.coupledMetricSelection(item,{metrics:[false,false,true,true],metricKeys:item.metrics.map(m=>m.key)});
  assert.deepEqual(Array.from(current),[false,false,true,true]);
});

function setup(pointer=true,scale=1){
  const frames=new Map(),events={},view={yaw:-0.85,pitch:0.64,zoom:1,panX:0,panY:0};
  let id=0,draws=0,saves=0,captured=null;
  const canvas={classList:{add(){},remove(){}},getBoundingClientRect(){return {width:736*scale,height:560*scale}},
    setPointerCapture(value){captured=value},hasPointerCapture(value){return captured===value},
    releasePointerCapture(){captured=null},addEventListener(type,handler){this[type]=handler}};
  const scope={window:{PointerEvent:pointer?function(){}:undefined,addEventListener(type,handler){events[type]=handler}},
    requestAnimationFrame(fn){frames.set(++id,fn);return id},cancelAnimationFrame(id){frames.delete(id)},Date,Math,Number};
  vm.runInNewContext(script,scope);
  const controls=scope.bindCoupledOrbitControls(canvas,view,()=>draws++,()=>{},()=>saves++,()=>({width:736,height:560}));
  const event=(x,y,extra={})=>({clientX:x,clientY:y,button:0,pointerId:1,preventDefault(){},...extra});
  return {canvas,view,controls,event,events,frames,get draws(){return draws},get saves(){return saves}};
}

test('single event family; slower anchored horizontal orbit and natural vertical direction',()=>{
  const s=setup();assert.equal(s.canvas.onmousedown,undefined);
  s.canvas.onpointerdown(s.event(100,100));
  s.canvas.onpointermove(s.event(150,100));s.canvas.onpointermove(s.event(200,100));
  assert.ok(Math.abs(s.view.yaw-(-0.85+100*Math.PI/560))<1e-12);
  assert.equal(s.frames.size,1);assert.equal(s.draws,0);
  s.canvas.onpointermove(s.event(200,130));assert.ok(s.view.pitch>0.64);
  s.canvas.onpointerup(s.event(200,130));assert.equal(s.controls.isDragging(),false);
  assert.equal(s.saves,1);assert.equal(s.frames.size,0);
});

test('cannot flip upside down; scale-correct drag; other pointer ignored; pan does not rotate',()=>{
  const s=setup(true,0.5);
  s.canvas.onpointerdown(s.event(100,100));s.canvas.onpointermove(s.event(150,100));
  assert.ok(Math.abs(s.view.yaw-(-0.85+100*Math.PI/560))<1e-12);
  const yaw=s.view.yaw;s.canvas.onpointermove(s.event(999,999,{pointerId:2}));assert.equal(s.view.yaw,yaw);
  s.canvas.onpointermove(s.event(150,-10000));assert.equal(s.view.pitch,-Math.PI/2+0.08);
  s.canvas.onpointermove(s.event(150,10000));assert.equal(s.view.pitch,Math.PI/2-0.08);
  s.canvas.onpointercancel(s.event(150,10000));assert.equal(s.controls.isDragging(),false);
  s.canvas.onpointerdown(s.event(100,100,{shiftKey:true}));s.canvas.onpointermove(s.event(125,110));
  assert.equal(s.view.yaw,yaw);assert.equal(s.view.panX,50);assert.equal(s.view.panY,20);
  s.canvas.onpointerup(s.event(125,110));
  for(let i=0;i<100;i++)s.canvas.wheel({deltaY:-10000,preventDefault(){}});
  assert.equal(s.view.zoom,4);
});

test('left is clockwise from above; elevation passes through horizontal in both directions',()=>{
  const s=setup();
  s.canvas.onpointerdown(s.event(100,200));
  s.canvas.onpointermove(s.event(50,50));
  assert.ok(s.view.yaw<-0.85);assert.ok(s.view.pitch<0);
  s.canvas.onpointermove(s.event(150,350));
  assert.ok(s.view.yaw>-0.85);assert.ok(s.view.pitch>0.64);
});

test('actual chart projection looks from above and the near side follows all four drag directions',()=>{
  const markup=fs.readFileSync(path.join(__dirname,'../tasktol/teleop/templates/coupled_pre_grid.html'),'utf8');
  const source=markup.match(/const project=p=>\{[\s\S]*?\n    \};/)[0];
  const s=setup();s.view.yaw=0;
  const scope={view:s.view,bounds:{x:[-0.8,0.8],y:[-0.8,0.8],z:[-0.575,0.575]},width:736,height:560,Math};
  const project=vm.runInNewContext(source+'\nproject;',scope);
  const near={x:0,y:-0.4,z:0};
  const initial=project(near);
  assert.ok(project({x:0,y:0,z:0.4}).depth<project({x:0,y:0,z:-0.4}).depth);
  s.canvas.onpointerdown(s.event(100,100));
  s.canvas.onpointermove(s.event(140,100));assert.ok(project(near).x>initial.x);
  s.canvas.onpointermove(s.event(60,100));assert.ok(project(near).x<initial.x);
  s.canvas.onpointermove(s.event(100,140));assert.ok(project(near).y>initial.y);
  s.canvas.onpointermove(s.event(100,60));assert.ok(project(near).y<initial.y);
});

test('mouse-only fallback binds window capture, not a second pointer event family',()=>{
  const s=setup(false);assert.equal(s.canvas.onpointerdown,undefined);
  s.canvas.onmousedown(s.event(100,100,{pointerId:undefined}));
  s.events.mousemove(s.event(200,100,{pointerId:undefined}));
  assert.ok(Math.abs(s.view.yaw-(-0.85+100*Math.PI/560))<1e-12);
  s.events.mouseup(s.event(200,100,{pointerId:undefined}));assert.equal(s.controls.isDragging(),false);
});
