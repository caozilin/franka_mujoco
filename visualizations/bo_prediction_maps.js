// Two scalar predictions at the same causal GP state and conditional slice.
function boThresholdSegments(frame,field,threshold){
  const xs=frame.axes[0],ys=frame.axes[1],z=frame[field],ny=ys.length,result=[];
  for(let i=0;i<xs.length-1;i++)for(let j=0;j<ys.length-1;j++){
    const corners=[[xs[i],ys[j],z[i*ny+j]],[xs[i+1],ys[j],z[(i+1)*ny+j]],
      [xs[i+1],ys[j+1],z[(i+1)*ny+j+1]],[xs[i],ys[j+1],z[i*ny+j+1]]],crossings=[];
    if(corners.some(p=>p[2]===null||!Number.isFinite(p[2])))continue;
    for(let k=0;k<4;k++){
      const a=corners[k],b=corners[(k+1)%4];
      if((a[2]<threshold)!==(b[2]<threshold)){
        const t=(threshold-a[2])/(b[2]-a[2]);crossings.push([a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])]);
      }
    }
    for(let k=0;k+1<crossings.length;k+=2)result.push([crossings[k],crossings[k+1]]);
  }
  return result;
}

function boMapCells(frame,field,probability){
  const xs=frame.axes[0],ys=frame.axes[1],ny=ys.length,cells=[];
  if(frame.ground_truth&&probability){
    for(let i=0;i<xs.length;i++)for(let j=0;j<ys.length;j++)cells.push({
      x:i?(xs[i-1]+xs[i])/2:xs[0],x1:i+1<xs.length?(xs[i]+xs[i+1])/2:xs[i],
      y:j?(ys[j-1]+ys[j])/2:ys[0],y1:j+1<ys.length?(ys[j]+ys[j+1])/2:ys[j],value:frame[field][i*ny+j]});
  }else{
    for(let i=0;i<xs.length-1;i++)for(let j=0;j<ny-1;j++){
      const values=[frame[field][i*ny+j],frame[field][(i+1)*ny+j],frame[field][i*ny+j+1],frame[field][(i+1)*ny+j+1]];
      if(values.some(v=>v===null||!Number.isFinite(v)))continue;
      cells.push({x:xs[i],y:ys[j],x1:xs[i+1],y1:ys[j+1],value:values.reduce((a,b)=>a+b,0)/4});
    }
  }
  return cells;
}

function drawBOPredictionMap(svg,data,state,kind,color,selectPoint,showTip,hideTip){
  const d3=window.d3,frame=state.frame,probability=kind==='solver';
  const field=probability?'solver_probability':'clearance_mean_mm';
  const width=Math.max(300,svg.parentElement.clientWidth),height=330;
  const left=64,right=width-40,top=22,bottom=height-65;
  svg.setAttribute('viewBox',`0 0 ${width} ${height}`);
  svg.dataset.trained=String(state.trained);svg.dataset.previewQuery=state.query===null?'final':state.query;
  const s=d3.select(svg);s.selectAll('*').remove();
  s.append('title').text(probability?'完整运动学求解成功概率预测':'完整轨迹最小桌面净空预测，单位mm');
  const x=d3.scaleLinear().domain([0,data.main_maximum?.[0]??30]).range([left,right]);
  const y=d3.scaleLinear().domain([0,data.main_maximum?.[1]??30]).range([bottom,top]);
  const axisText=(value,px,py,anchor='middle')=>s.append('text').attr('x',px).attr('y',py)
    .attr('text-anchor',anchor).attr('fill',color('--foreground')).attr('font-size',12).text(value);
  s.append('rect').attr('data-chart-frame','').attr('x',left).attr('y',top).attr('width',right-left)
    .attr('height',bottom-top).attr('fill','none').attr('stroke',color('--border'));
  if(frame?.[field]){
    const all=[data.final,...data.frames.before,...data.frames.after].filter(f=>f?.[field]);
    const domain=probability?[0,1]:d3.extent(all.flatMap(f=>f[field]));
    if(domain[0]===domain[1])domain[1]=domain[0]+1;
    const tone=probability?'--viz-series-2':'--viz-series-3';
    const palette=d3.scaleLinear().domain(domain).range([
      d3.interpolateRgb(color('--background'),color(tone))(.08),color(tone)]).clamp(true);
    const cells=boMapCells(frame,field,probability);
    s.append('g').selectAll('rect').data(cells).join('rect').attr('x',d=>x(d.x)).attr('y',d=>y(d.y1))
      .attr('width',d=>x(d.x1)-x(d.x)+.2).attr('height',d=>y(d.y)-y(d.y1)+.2).attr('fill',d=>palette(d.value));
    const barX=left,barY=height-20,barW=right-left;
    s.append('g').selectAll('rect').data(d3.range(60)).join('rect').attr('x',i=>barX+i*barW/60)
      .attr('y',barY).attr('width',barW/60+.2).attr('height',7).attr('fill',i=>palette(domain[0]+i/59*(domain[1]-domain[0])));
    axisText(probability?(frame.ground_truth?'失败 0':'0%'):domain[0].toFixed(1)+' mm',left,barY-4,'start');
    axisText(probability?(frame.ground_truth?'可解 1':'100%'):domain[1].toFixed(1)+' mm',right,barY-4,'end');
    if(!probability){
      const segments=boThresholdSegments(frame,field,5);
      s.append('g').selectAll('path').data(segments).join('path')
        .attr('d',d=>`M${x(d[0][0])},${y(d[0][1])}L${x(d[1][0])},${y(d[1][1])}`)
        .attr('fill','none').attr('stroke',color('--foreground')).attr('stroke-dasharray','4 3');
      const min=d3.min(frame[field]),max=d3.max(frame[field]);
      axisText(segments.length?'虚线：5 mm':min>=5?'当前均值全域≥5 mm':max<5?'当前均值全域<5 mm':'5 mm边界',right,14,'end');
    }
    svg.dataset.hasPrediction='true';
  }else{
    axisText('本轮尚无GP预测',(left+right)/2,(top+bottom)/2);
    svg.dataset.hasPrediction='false';
  }
  const ax=s.append('g').attr('transform',`translate(0,${bottom})`).call(d3.axisBottom(x).ticks(width<380?3:4));
  const ay=s.append('g').attr('transform',`translate(${left},0)`).call(d3.axisLeft(y).ticks(4));
  for(const a of [ax,ay]){a.selectAll('text').attr('fill',color('--foreground')).attr('font-size',12);a.selectAll('path,line').attr('stroke',color('--border'));}
  axisText(data.labels[data.main[0]]+' 上限 (°)',(left+right)/2,bottom+36).attr('class','axis-title').attr('data-axis','x');
  axisText(data.labels[data.main[1]]+' (°)',10,14,'start').attr('class','axis-title').attr('data-axis','y');
  // All true solver labels are known, including incomplete trajectories. Only
  // complete trajectories have a valid clearance observation.
  const observations=data.observations.filter(o=>probability||o.clearance_mm!==null);
  const marks=s.append('g').selectAll('g').data(observations).join('g')
    .attr('transform',o=>`translate(${x(o.pre[data.main[0]])},${y(o.pre[data.main[1]])})`);
  marks.append('path').attr('d',o=>(probability?o.complete:o.clearance_mm>=5)?'M-4,0a4,4 0 1,0 8,0a4,4 0 1,0 -8,0':'M-4,-4L4,4M4,-4L-4,4')
    .attr('fill','none').attr('stroke',color('--foreground')).attr('stroke-width',o=>o.query===state.query?2.5:1.4)
    .attr('opacity',o=>o.query<=state.trained?1:.38);
  const chosen=observations.find(o=>o.query===state.query);
  if(chosen)axisText(boQueryLabel(chosen.query,data.initial),x(chosen.pre[data.main[0]])+8,
    Math.max(top+12,y(chosen.pre[data.main[1]])-10),'start');
  marks.append('circle').attr('data-chart-hit','').attr('r',16).attr('fill','transparent')
    .attr('aria-label',o=>`${boQueryLabel(o.query,data.initial)}，${o.complete?'完整求解':'求解失败'}`)
    .on('pointermove',(event,o)=>showTip(event,`${boQueryLabel(o.query,data.initial)} · 实测：${probability?(o.complete?'完整求解成功':'求解失败'):o.clearance_mm.toFixed(4)+' mm'}\n${data.labels[data.main[0]]}=${o.pre[data.main[0]].toFixed(3)}°，${data.labels[data.main[1]]}=${o.pre[data.main[1]].toFixed(3)}°\n四维观测的二维投影`))
    .on('pointerleave',hideTip).on('click',(event,o)=>selectPoint(o.query));
  svg.dataset.actualObservations=String(observations.length);
}
