const el=id=>document.getElementById(id);
const canvas=el('chart'),ctx=canvas.getContext('2d');
const params={}, keys=new Set(), orders=[-.25,0,.25,.5,.75,1];
const orderNames=['倒车','停车','前进 ¼','前进 ½','前进 ¾','全速'];
const span=50000;
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
for(const [key,name,value,min,max] of [
 ['hp','主机马力 hp',165000,10000,400000],['speed','额定航速 kn',31,5,60],['t90','加速至九成 s',65,5,240],
 ['shift','中舵至满舵 s',17.3,1,60],['radius','满舵半径 m',940,100,3000]]){
 const label=document.createElement('label'), field=document.createElement('input');
 Object.assign(field,{type:'number',min,max,step:'any',value});
 params[key]=value;label.textContent=name;label.append(field);el('settings').append(label);
 field.onchange=()=>{params[key]=clamp(Number(field.value)||value,min,max);field.value=params[key]};
}
for(const [id,m] of Object.entries(helmMaps))el('maps').add(new Option(m.name,id));
el('maps').value=Object.keys(helmMaps).find(id=>helmMaps[id].name.includes('Rio'))||el('maps').value;
let land,mask,ship,trail,playing=false,gear=1,locked=0,last=0,trailTime=0,status='',simClock=0;
let selected=false,drag=null,goal=null,placing=false,auto=false;
function blocked(x,y){
 const px=Math.floor(x/span*1024),py=Math.floor(y/span*1024);
 return px<0||py<0||px>=1024||py>=1024||mask[(py*1024+px)*4+3]>0;
}
function collision(x,y,h){
 const along=[-250,-125,0,125,250],side=[-150,-75,0,75,150];
 return along.some(a=>side.some(s=>blocked(
  x+a*Math.cos(h)-s*Math.sin(h),
  y+a*Math.sin(h)+s*Math.cos(h))));
}
function reset(){
 selectShip(false);
 const map=helmMaps[el('maps').value];land=new Path2D();
 for(const poly of map.islands){poly.forEach(([x,y],i)=>i?land.lineTo(x*span,y*span):land.moveTo(x*span,y*span));land.closePath()}
 const layer=document.createElement('canvas');layer.width=layer.height=1024;
 const paint=layer.getContext('2d');paint.scale(1024/span,1024/span);paint.fill(land);mask=paint.getImageData(0,0,1024,1024).data;
 let spawn;
 for(const y of [40000,35000,44000,30000,25000,15000,5000]){
  for(let x=2500;x<48000;x+=1000)if([0,250,500,1000,1500].every(d=>!collision(x+d,y,0))){spawn={x,y};break}
  if(spawn)break;
 }
 if(!spawn)throw Error('没有可用水域起点');
 ship={...spawn,h:0,v:0,r:0,w:0};trail=[spawn];gear=1;locked=0;trailTime=0;status='';simClock=0;
spawnPoint={x:spawn.x,y:spawn.y};navGrid=null;navPath=null;navGoal=null;
goal=null;placing=false;auto=false;resetAutoMemory();el('autoDrive').setAttribute('aria-pressed','false');
 el('info').textContent=map.name+' · 客户端固定岸线 '+map.build;
 pause();draw()
}
function pause(){playing=false;keys.clear();el('play').textContent='开始 / 继续'}
function toggle(){
 if(playing){pause();return}
 selectShip(false);
 auto=!!goal;
 el('autoDrive').setAttribute('aria-pressed',String(auto));
 playing=true;last=performance.now();el('play').textContent='暂停';canvas.focus()
}
function ensurePlaying(){if(!playing)toggle();else canvas.focus()}
function lockRudder(direction){
 keys.clear();locked=direction?clamp(locked+direction*.5,-1,1):0;
}
orderNames.forEach((name,index)=>{
 const button=document.createElement('button');button.textContent=['倒车','停车','¼','½','¾','全速'][index];button.title=name;button.setAttribute('aria-label',name);
 button.onclick=()=>{gear=index;ensurePlaying();draw()};el('gears').append(button);
});
for(const button of document.querySelectorAll('[data-lock]')){
 button.onclick=()=>{ensurePlaying();lockRudder(Number(button.dataset.lock));draw()};
}
for(const button of document.querySelectorAll('[data-hold]')){
 const key=button.dataset.hold;
 button.onpointerdown=e=>{
  if(e.button!==0)return;
  e.preventDefault();ensurePlaying();button.setPointerCapture(e.pointerId);
  locked=0;keys.add(key);draw();
 };
 button.onlostpointercapture=button.onpointercancel=button.onpointerup=()=>{keys.delete(key);draw()};
}
function syncTheme(){
 if(parent===window)return;
 const source=parent.getComputedStyle(parent.document.documentElement);
 for(const name of ['bg','ink','surface','surface-2','line','line-2','muted','accent']){
  const value=source.getPropertyValue('--'+name);if(value.trim())document.documentElement.style.setProperty('--'+name,value);
 }
 const marker=parent.document.getElementById('mapPlayer');
 if(marker){
  const css=parent.getComputedStyle(marker),shape=el('vessel').style;
  shape.clipPath=css.clipPath;shape.backgroundColor=css.color;shape.width=css.width;shape.height=css.height;
 }
}
syncTheme();
if(parent!==window)new MutationObserver(syncTheme).observe(parent.document.documentElement,{attributes:true,attributeFilter:['data-theme']});
function clearanceScore(x,y,h){
 let score=0;
 for(const d of [600,1200,2000,3000,4000]){
  for(const half of [0,-150,150]){
   const px=x+d*Math.cos(h)-half*Math.sin(h);
   const py=y+d*Math.sin(h)+half*Math.cos(h);
   if(!collision(px,py,h))score+=1;
  }
 }
 return score;
}
function bearingError(target){
 let error=(target-ship.h+Math.PI)%(2*Math.PI);
 if(error<0)error+=2*Math.PI;
 return error-Math.PI;
}
let avoidSide=0,autoLastGoal=null,autoLastDist=0,autoLastAt=0,autoNoProgress=0;
function resetAutoMemory(){
 autoLastGoal=null;autoLastDist=0;autoLastAt=0;autoNoProgress=0;
}
function autoStep(){
 if(!goal)return;
 const goalDist=Math.hypot(goal.x-ship.x,goal.y-ship.y);
 if(goalDist<300){
  gear=1;auto=false;locked=0;status='已到达终点';
  el('autoDrive').setAttribute('aria-pressed','false');
  return;
 }
 const waypoint=pathWaypoint()||goal;
 if(autoLastGoal!==goal){autoLastGoal=goal;autoLastDist=goalDist;autoLastAt=simClock;autoNoProgress=0}
 else if(simClock-autoLastAt>=10){
  if(goalDist>autoLastDist-3)autoNoProgress+=10;else autoNoProgress=0;
  autoLastDist=goalDist;autoLastAt=simClock;
  if(autoNoProgress>=20){
   // The current path is not closing range: plan again from here.
   navGoal=null;navPath=null;autoNoProgress=0;
  }
 }
 const desired=Math.atan2(waypoint.y-ship.y,waypoint.x-ship.x);
 let best=null,bestScore=-1;
 for(const deg of [0,5,-5,10,-10,15,-15,20,-20,26,-26,32,-32,40,-40,50,-50,65,-65,80,-80,100,-100,120,-120]){
  const heading=desired+deg*Math.PI/180;
  let score=clearanceScore(ship.x,ship.y,heading);
  if(avoidSide&&deg&&Math.sign(deg)!==avoidSide&&score<15)score-=.5;
  if(score>bestScore){bestScore=score;best=heading}
 }
 avoidSide=bestScore>=15?0:Math.sign(bearingError(best));
 locked=clamp(bearingError(best)*2.2-ship.w*10,-1,1);
 const error=Math.abs(bearingError(best));
 gear=bestScore<8?1:bestScore<15?2
  :(error>=30?2:error>=15?3:error>=6?4:5);
 if(goalDist<800&&gear>3)gear=3;
 if(goalDist<500&&gear>2)gear=2;
}
const NAV=128;
let navGrid=null,navReachable=null,navPath=null,navGoal=null,spawnPoint=null;
function navCell(x,y){return [clamp(Math.floor(x/span*NAV),0,NAV-1),clamp(Math.floor(y/span*NAV),0,NAV-1)]}
function buildNavGrid(){
 navGrid=new Uint8Array(NAV*NAV);
 for(let y=0;y<NAV;y++)for(let x=0;x<NAV;x++){
  navGrid[y*NAV+x]=collision((x+.5)*span/NAV,(y+.5)*span/NAV,0)?1:0;
 }
 navReachable=new Uint8Array(NAV*NAV);
 const origin=(typeof training!=='undefined'&&training)?spawnPoint:(ship||spawnPoint);
 if(!origin)return;
 const [sx,sy]=navCell(origin.x,origin.y);
 const queue=[sy*NAV+sx];
 if(navGrid[queue[0]])return;
 navReachable[queue[0]]=1;
 for(let head=0;head<queue.length;head++){
  const id=queue[head],x=id%NAV,y=(id/NAV)|0;
  for(const [dx,dy] of [[1,0],[-1,0],[0,1],[0,-1]]){
   const nx=x+dx,ny=y+dy;
   if(nx<0||ny<0||nx>=NAV||ny>=NAV)continue;
   const nid=ny*NAV+nx;
   if(navGrid[nid]||navReachable[nid])continue;
   navReachable[nid]=1;queue.push(nid);
  }
 }
}
function reachableWater(x,y){
 if(!navGrid)buildNavGrid();
 if(!navReachable)return !blocked(x,y);
 const [cx,cy]=navCell(x,y);
 return !!navReachable[cy*NAV+cx];
}
function nearestFree(cx,cy){
 for(let r=0;r<=8;r++)for(let dy=-r;dy<=r;dy++)for(let dx=-r;dx<=r;dx++){
  if(Math.max(Math.abs(dx),Math.abs(dy))!==r)continue;
  const x=cx+dx,y=cy+dy;
  if(x>=0&&y>=0&&x<NAV&&y<NAV&&!navGrid[y*NAV+x])return [x,y];
 }
 return null;
}
function segmentClear(a,b){
 const d=Math.hypot(b.x-a.x,b.y-a.y),h=Math.atan2(b.y-a.y,b.x-a.x);
 for(let t=0;t<=d;t+=250){
  for(const side of [-150,0,150]){
   const x=a.x+t*Math.cos(h)-side*Math.sin(h);
   const y=a.y+t*Math.sin(h)+side*Math.cos(h);
   if(collision(x,y,h))return false;
  }
 }
 return true;
}
function simplifyPath(start,points){
 const out=[];let anchor=start,i=0;
 while(i<points.length){
  let picked=points.length-1;
  for(let j=points.length-1;j>i;j--)if(segmentClear(anchor,points[j])){picked=j;break}
  out.push(points[picked]);anchor=points[picked];i=picked+1;
 }
 return out;
}
function findPath(start,goal){
 if(!navGrid)buildNavGrid();
 const [sx,sy]=navCell(start.x,start.y),[gx,gy]=navCell(goal.x,goal.y);
 const s=nearestFree(sx,sy),t=nearestFree(gx,gy);
 if(!s||!t)return null;
 const N=NAV*NAV,startId=s[1]*NAV+s[0],goalId=t[1]*NAV+t[0];
 const gScore=new Float32Array(N).fill(Infinity),came=new Int32Array(N).fill(-1),closed=new Uint8Array(N);
 const heap=[];const push=(id,f)=>{heap.push([f,id]);let i=heap.length-1;while(i){const p=(i-1)>>1;if(heap[p][0]<=heap[i][0])break;[heap[p],heap[i]]=[heap[i],heap[p]];i=p}};
 const pop=()=>{const top=heap[0],last=heap.pop();if(heap.length){heap[0]=last;let i=0;for(;;){const l=i*2+1,r=l+1;let m=i;if(l<heap.length&&heap[l][0]<heap[m][0])m=l;if(r<heap.length&&heap[r][0]<heap[m][0])m=r;if(m===i)break;[heap[m],heap[i]]=[heap[i],heap[m]];i=m}}return top};
 const heuristic=id=>{const x=id%NAV,y=(id/NAV)|0;return Math.hypot(x-t[0],y-t[1])};
 gScore[startId]=0;push(startId,heuristic(startId));
 while(heap.length){
  const [,id]=pop();
  if(closed[id])continue;
  if(id===goalId)break;
  closed[id]=1;
  const x=id%NAV,y=(id/NAV)|0;
  for(let dy=-1;dy<=1;dy++)for(let dx=-1;dx<=1;dx++){
   if(!dx&&!dy)continue;
   const nx=x+dx,ny=y+dy;
   if(nx<0||ny<0||nx>=NAV||ny>=NAV)continue;
   const nid=ny*NAV+nx;
   if(navGrid[nid]||closed[nid])continue;
   if(dx&&dy&&(navGrid[y*NAV+nx]||navGrid[ny*NAV+x]))continue;
   const tentative=gScore[id]+(dx&&dy?Math.SQRT2:1);
   if(tentative<gScore[nid]){gScore[nid]=tentative;came[nid]=id;push(nid,tentative+heuristic(nid))}
  }
 }
 if(came[goalId]===-1&&startId!==goalId)return null;
 const cells=[];let cur=goalId;
 while(true){cells.push([cur%NAV,(cur/NAV)|0]);if(cur===startId)break;cur=came[cur];if(cur===-1)return null}
 cells.reverse();
 return simplifyPath({x:start.x,y:start.y},cells.map(([x,y])=>({x:(x+.5)*span/NAV,y:(y+.5)*span/NAV})));
}
function pathWaypoint(){
 if(!goal)return null;
 if(navGoal!==goal){navGoal=goal;navPath=findPath(ship,goal)}
 if(navPath&&navPath.length){
  while(navPath.length&&Math.hypot(navPath[0].x-ship.x,navPath[0].y-ship.y)<600)navPath.shift();
  if(navPath.length)return navPath[0];
 }
 return goal;
}
function refreshRate(){el('rateOut').textContent=Number(el('rate').value)+'×'}
refreshRate();el('rate').oninput=refreshRate;
function advance(dt){
 if(auto)autoStep();
 const u=keys.has('a')||keys.has('d')?Number(keys.has('d'))-Number(keys.has('a')):locked;
 ship.r+=clamp(u-ship.r,-dt/params.shift,dt/params.shift);
 const target=orders[gear]*params.speed*.514444*(1-.24*Math.abs(ship.r));
 const gain=target===0?1:params.hp/165000;
 ship.v+=(target-ship.v)*(1-Math.exp(-Math.LN10*gain*dt/params.t90));
 const yawResponseSeconds=u===0 && ship.r===0 ? 1 : 4;
 ship.w+=(ship.r*ship.v/params.radius-ship.w)*(1-Math.exp(-dt/yawResponseSeconds));
 const h=ship.h+ship.w*dt,x=ship.x+ship.v*Math.cos(h)*dt,y=ship.y+ship.v*Math.sin(h)*dt;
 if(collision(x,y,h)){ship.v=ship.w=0;gear=1;status='触岸，请换向退出';pause();return}
 Object.assign(ship,{x,y,h});if(Math.abs(ship.v)>1)status='';
 simClock+=dt;
 trailTime+=dt;if(trailTime>=2){trail.push({x,y});if(trail.length>2400)trail.shift();trailTime=0}
}
function camera(){
 const view=span/Number(el('zoom').value);
 return {view,left:clamp(ship.x-view/2,0,span-view),top:clamp(ship.y-view/2,0,span-view)};
}
function bearing(){return ((ship.h*180/Math.PI+90)%360+360)%360}
function selectShip(value){
 selected=value;drag=null;el('poseEditor').hidden=!value;
 if(value){pause();el('bearing').value=Math.round(bearing())%360}
 fitControls();
}
function setBearing(degrees){
 const h=(degrees-90)*Math.PI/180;
 if(collision(ship.x,ship.y,h))status='该航向触岸';
 else{ship.h=h;ship.w=0;status=''}
 el('bearing').value=Number(bearing().toFixed(2))%360;draw();
}
el('bearingForm').onsubmit=e=>{
 e.preventDefault();if(selected)setBearing(el('bearing').valueAsNumber);
};
canvas.onpointerdown=e=>{
 if(e.button!==0||!e.isPrimary)return;
 const marker=el('vessel').getBoundingClientRect();
 const hit=Math.hypot(e.clientX-marker.left-marker.width/2,e.clientY-marker.top-marker.height/2)<=Math.max(36,marker.width,marker.height);
 if(!hit){
  const rect=canvas.getBoundingClientRect(),cam=camera();
  const x=cam.left+(e.clientX-rect.left)*cam.view/rect.width;
  const y=cam.top+(e.clientY-rect.top)*cam.view/rect.height;
  if(!goalAllowed(x,y))status='终点必须远离山体且与本舰连通（封闭水域不可达）';
  else{
   goal={x,y};navGoal=null;resetAutoMemory();
   status=auto?'已更新终点':'终点已放置，点“自动前往”开始';
  }
  draw();return;
 }
 selectShip(true);
 drag={id:e.pointerId,x:e.clientX,y:e.clientY,originX:ship.x,originY:ship.y,camera:camera()};
 canvas.setPointerCapture(e.pointerId);canvas.focus();
 draw();
};
function dragAllowed(x,y,h){
 if(collision(x,y,h))return false;
 for(const d of [60,120]){
  for(const angle of [0,Math.PI/2,Math.PI,Math.PI*1.5]){
   if(blocked(x+d*Math.cos(angle),y+d*Math.sin(angle)))return false;
  }
 }
 return true;
}
canvas.onpointermove=e=>{
 if(!drag||drag.id!==e.pointerId)return;
 const rect=canvas.getBoundingClientRect();
 const x=drag.originX+(e.clientX-drag.x)*drag.camera.view/rect.width;
 const y=drag.originY+(e.clientY-drag.y)*drag.camera.view/rect.height;
 if(!dragAllowed(x,y,ship.h)){status='船不能放到山上'}
 else if(x!==ship.x||y!==ship.y){ship.x=x;ship.y=y;trail=[{x,y}];trailTime=0;navGrid=null;navReachable=null;navPath=null;navGoal=null;status=''}
 draw();
};
canvas.onlostpointercapture=()=>{drag=null;draw()};
canvas.addEventListener('wheel',e=>{
 if(!selected||!e.deltaY)return;
 e.preventDefault();setBearing(bearing()+Math.sign(e.deltaY)*(e.shiftKey?1:5));
},{passive:false});
function draw(){
 const {view,left,top}=drag?.camera??camera(),factor=900/view;
 ctx.setTransform(factor,0,0,factor,-left*factor,-top*factor);
 ctx.fillStyle='#f4f6f7';ctx.fillRect(left,top,view,view);
 ctx.lineWidth=1/factor;ctx.strokeStyle='#c9ced1';ctx.beginPath();
 for(let n=0;n<=span;n+=5000){ctx.moveTo(n,0);ctx.lineTo(n,span);ctx.moveTo(0,n);ctx.lineTo(span,n)}ctx.stroke();
 ctx.fillStyle='#b9bfc1';ctx.fill(land);ctx.strokeStyle='#6f777b';ctx.stroke(land);
 if(goal){
  ctx.save();ctx.setLineDash([10/factor,8/factor]);ctx.strokeStyle='#c9772b';ctx.lineWidth=2.5/factor;
  ctx.beginPath();ctx.moveTo(ship.x,ship.y);ctx.lineTo(goal.x,goal.y);ctx.stroke();ctx.setLineDash([]);
  ctx.beginPath();ctx.arc(goal.x,goal.y,110,0,Math.PI*2);ctx.stroke();
  ctx.beginPath();ctx.moveTo(goal.x-160,goal.y);ctx.lineTo(goal.x+160,goal.y);
  ctx.moveTo(goal.x,goal.y-160);ctx.lineTo(goal.x,goal.y+160);ctx.stroke();ctx.restore();
 }
 el('goalInfo').textContent=goal?((Math.hypot(goal.x-ship.x,goal.y-ship.y)/1000).toFixed(1)+' km 至终点'):'未放置终点';
 ctx.beginPath();trail.forEach(({x,y},i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.lineTo(ship.x,ship.y);ctx.strokeStyle='#398b88';ctx.lineWidth=2/factor;ctx.stroke();
 if(selected){ctx.beginPath();ctx.arc(ship.x,ship.y,20*view/canvas.getBoundingClientRect().width,0,Math.PI*2);ctx.strokeStyle='#308380';ctx.stroke()}
 const vessel=el('vessel');vessel.style.left=(ship.x-left)/view*100+'%';vessel.style.top=(ship.y-top)/view*100+'%';
 vessel.style.transform='translate(-50%,-50%) rotate('+(ship.h*180/Math.PI+90)+'deg)';
 Array.from(el('gears').children).forEach((button,i)=>button.setAttribute('aria-pressed',String(i===gear)));
 for(const button of document.querySelectorAll('[data-hold]'))button.setAttribute('aria-pressed',String(keys.has(button.dataset.hold)));
 const targetMark=el('rudderTarget');
 targetMark.style.left=(50+clamp(locked,-1,1)*50)+'%';
 targetMark.hidden=!locked;
 const percent=ship.r*100,pos=50+percent/2;
 const meter=el('rudder');meter.setAttribute('aria-valuenow',Math.round(percent));
 const fill=meter.querySelector('i'),actual=meter.querySelector('b');
 fill.style.left=Math.min(50,pos)+'%';
 fill.style.width=Math.abs(percent/2)+'%';
 actual.style.left=pos+'%';
 el('reading').textContent=Math.abs(percent)<.005?'中舵':(percent<0?'左 ':'右 ')+Math.abs(percent).toFixed(2)+'%';
 el('telemetry').textContent=[(ship.v/.514444).toFixed(1)+' kn','航向 '+Math.round(((ship.h*180/Math.PI+90)%360+360)%360)+'°',status].filter(Boolean).join(' · ');
 el('simTime').textContent=Math.floor(simClock/60)+':'+String(Math.floor(simClock%60)).padStart(2,'0');
}
function frame(now){let dt=playing?Math.min(.12,(now-last)/1000)*Number(el('rate').value):0;last=now;
 while(playing&&dt>0){const tick=Math.min(.1,dt);advance(tick);dt-=tick}if(playing||status)draw();requestAnimationFrame(frame)}
window.addEventListener('keydown',e=>{
 if(['INPUT','SELECT','BUTTON'].includes(e.target.tagName))return;
 const k=e.key.toLowerCase();if(!['w','s','a','d','q','e',' '].includes(k))return;e.preventDefault();
 if(k!==' '&&auto){auto=false;el('autoDrive').setAttribute('aria-pressed','false');status='已切回手动'}
 if(k===' '&&!e.repeat){toggle();return}if(!playing)return;
 if('ad'.includes(k)){locked=0;keys.add(k)}else if(!e.repeat){
 if(k==='w'||k==='s')gear=clamp(gear+(k==='w'?1:-1),0,5);
 if(k==='q'||k==='e')lockRudder(k==='q'?-1:1)}
});
window.addEventListener('keyup',e=>keys.delete(e.key.toLowerCase()));
window.addEventListener('blur',()=>{if(!training)pause()});document.addEventListener('visibilitychange',()=>{if(document.hidden&&!training)pause()});
el('maps').onchange=reset;el('zoom').onchange=()=>{draw();canvas.focus()};el('rate').onchange=()=>canvas.focus();el('reset').onclick=reset;el('play').onclick=toggle;
el('autoDrive').onclick=()=>{
 if(!goal){status='请先点击海图放置终点';draw();return}
 auto=!auto;el('autoDrive').setAttribute('aria-pressed',String(auto));
 if(auto){status='自动驾驶中';ensurePlaying()}else{locked=0;status='已切回手动'}
 draw();canvas.focus();
};
el('mapCycle').onclick=()=>{
 const ids=Object.keys(helmMaps),index=ids.indexOf(el('maps').value);
 el('maps').value=ids[(index+1)%ids.length];
 reset();
};
let training=false,trainAbort=false,trainStats=null,trainIndex=0,trainTotal=0,trainSaved=null,trainLog=[];
function newTrainStats(){return{success:0,collision:0,stuck:0,timeout:0,nopath:0,successTime:0}}
function goalAllowed(x,y){
 if(collision(x,y,0)||!reachableWater(x,y))return false;
 for(let k=0;k<8;k++){
  const angle=k*Math.PI/4;
  if(blocked(x+250*Math.cos(angle),y+250*Math.sin(angle)))return false;
 }
 return true;
}
function randomTrainingGoal(){
 for(let k=0;k<200;k++){
  const x=(.05+Math.random()*.9)*span,y=(.05+Math.random()*.9)*span;
  if(!goalAllowed(x,y))continue;
  const away=Math.hypot(x-spawnPoint.x,y-spawnPoint.y);
  if(away<4000||away>16000)continue;
  return {x,y};
 }
 return null;
}
function runTrainingEpisode(){
 ship={...spawnPoint,h:0,v:0,r:0,w:0};trail=[{x:ship.x,y:ship.y}];trailTime=0;simClock=0;
 gear=5;locked=0;avoidSide=0;auto=true;status='';playing=false;navGoal=null;navPath=null;resetAutoMemory();
 let picked=null;
 for(let k=0;k<3&&!picked;k++){
  const candidate=randomTrainingGoal();
  if(!candidate)continue;
  const path=findPath(ship,candidate);
  if(path&&path.length){picked=candidate;navPath=path}
 }
 if(!picked){trainStats.nopath++;return}
 goal=picked;navGoal=picked;
 const record={goal:{x:Math.round(picked.x),y:Math.round(picked.y)},result:null,route:[]};
 let lastDistance=Math.hypot(goal.x-ship.x,goal.y-ship.y),slowSeconds=0;
 for(let step=0;step<12000;step++){
  if(step%5===0)autoStep();
  advance(0.2);
  if(step%25===0)record.route.push([
   Math.round(ship.x),Math.round(ship.y),
   Number(ship.h.toFixed(3)),Number(ship.r.toFixed(2)),gear
  ]);
  if(status.includes('触岸')){
   const blockedDirs=[];
   for(let k=0;k<16;k++){
    const angle=k*Math.PI/8;
    if(blocked(ship.x+450*Math.cos(angle),ship.y+450*Math.sin(angle)))blockedDirs.push(k*22.5);
   }
   record.result='collision';
   record.collision={x:Math.round(ship.x),y:Math.round(ship.y),
    headingDeg:Math.round(((ship.h*180/Math.PI+90)%360+360)%360),
    speedKn:Number((ship.v/.514444).toFixed(1)),rudder:Number(ship.r.toFixed(2)),
    blockedDirs,goalDistKm:Number((Math.hypot(goal.x-ship.x,goal.y-ship.y)/1000).toFixed(1)),
    seconds:Number((step*.2).toFixed(0)),lastCommands:record.route.slice(-6)};
   trainStats.collision++;trainLog.push(record);return}
  if(!auto){record.result='success';record.seconds=step*.2;trainStats.success++;trainStats.successTime+=step*.2;trainLog.push(record);return}
  if(step%25===0){
   const distance=Math.hypot(goal.x-ship.x,goal.y-ship.y);
   if(distance>lastDistance-1&&(ship.v/.514444)<0.5&&gear>=3)slowSeconds+=5;
   else slowSeconds=0;
   lastDistance=distance;
   if(slowSeconds>=20){record.result='stuck';trainStats.stuck++;trainLog.push(record);return}
  }
 }
 record.result='timeout';trainStats.timeout++;trainLog.push(record);
 if(trainLog.length>4000)trainLog.shift();
}
function reportTraining(){
 const s=trainStats||newTrainStats(),done=Math.max(1,trainIndex);
 const progress=el('trainProgress');
 progress.max=trainTotal;progress.value=trainIndex;
 const lastCollision=[...trainLog].reverse().find(item=>item.result==='collision');
 el('trainStatus').textContent=
  `${trainIndex}/${trainTotal} 轮 · 成功 ${s.success} (${(s.success/done*100).toFixed(1)}%)`
  +` · 触岸 ${s.collision} · 卡住 ${s.stuck} · 超时 ${s.timeout} · 无路 ${s.nopath}`
  +` · 平均 ${(s.successTime/Math.max(1,s.success)).toFixed(0)} s`
  +(lastCollision?`\n最近触岸：航向 ${lastCollision.collision.headingDeg}°、`
    +`${lastCollision.collision.speedKn} kn、舵 ${lastCollision.collision.rudder}、`
    +`岸线方向 [${lastCollision.collision.blockedDirs.join(',')}]°、`
    +`距终点 ${lastCollision.collision.goalDistKm} km`:'');
}
function restoreAfterTraining(){
 training=false;
 if(trainSaved){
  Object.assign(ship,trainSaved.ship);goal=trainSaved.goal;auto=trainSaved.auto;
  simClock=trainSaved.simClock;trail=trainSaved.trail;navGoal=null;navPath=null;playing=false;
  el('play').textContent='开始 / 继续';
  el('autoDrive').setAttribute('aria-pressed',String(auto));
  draw();
 }
}
function trainChunk(){
 if(!training)return;
 if(trainAbort){restoreAfterTraining();return}
 const started=performance.now();
 while(trainIndex<trainTotal&&performance.now()-started<12){
  runTrainingEpisode();trainIndex++;
 }
 reportTraining();draw();
 if(trainIndex<trainTotal)setTimeout(trainChunk,0);
 else restoreAfterTraining();
}
function startTraining(){
 if(training)return;
 trainTotal=clamp(parseInt(el('trainRounds').value,10)||1000,10,5000);
 pause();auto=false;el('autoDrive').setAttribute('aria-pressed','false');
 trainSaved={ship:{...ship},goal,auto,simClock,trail:trail.map(point=>({...point}))};
 buildNavGrid();spawnPoint=spawnPoint||{x:ship.x,y:ship.y};
 trainStats=newTrainStats();trainIndex=0;trainAbort=false;training=true;
 trainChunk();
}
el('trainStart').onclick=startTraining;
el('trainStop').onclick=()=>{trainAbort=true};
el('trainClear').onclick=()=>{if(!training){trainStats=null;trainLog=[];el('trainStatus').textContent='未开始';el('trainProgress').value=0}};
el('trainExport').onclick=()=>{
 if(!trainStats)return;
 const payload={map:el('maps').value,mapName:(helmMaps[el('maps').value]||{}).name||'',
  generatedAt:new Date().toISOString(),rounds:trainIndex,stats:{...trainStats},
  collisions:trainLog.filter(item=>item.result==='collision').slice(-300),
  episodes:trainLog.slice(-2000)};
 const blob=new Blob([JSON.stringify(payload)],{type:'application/json'});
 const url=URL.createObjectURL(blob),link=document.createElement('a');
 link.href=url;link.download='wows_trial_training_'+Date.now()+'.json';
 link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
for(const button of document.querySelectorAll('[data-rounds]'))button.onclick=()=>{el('trainRounds').value=button.dataset.rounds};
function fitControls(){
 const panel=document.querySelector('aside'),box=el('controls'),css=getComputedStyle(panel);
 const available=panel.clientHeight-parseFloat(css.paddingTop)-parseFloat(css.paddingBottom);
 box.style.zoom='1';
 const scale=Math.min(1,available/Math.max(1,box.offsetHeight));
 box.style.zoom=String(scale);
}
function showSetup(open){
 el('drivePane').hidden=open;el('setupPane').hidden=!open;
 el('driveTab').setAttribute('aria-pressed',String(!open));el('setupTab').setAttribute('aria-pressed',String(open));fitControls();
}
el('driveTab').onclick=()=>showSetup(false);el('setupTab').onclick=()=>showSetup(true);
new ResizeObserver(fitControls).observe(document.querySelector('aside'));
reset();fitControls();requestAnimationFrame(frame);

