const el=id=>document.getElementById(id);
const canvas=el('chart'),ctx=canvas.getContext('2d');
const params={}, keys=new Set(), orders=[-.25,0,.25,.5,.75,1];
const orderNames=['倒车','停车','前进 ¼','前进 ½','前进 ¾','全速'];
const span=50000;
let secondaryRange=10000;
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
for(const [key,name,value,min,max] of [
 ['hp','主机马力 hp',165000,10000,400000],['speed','额定航速 kn',31,5,60],['t90','加速至九成 s',65,5,240],
 ['shift','中舵至满舵 s',17.3,1,60],['radius','满舵半径 m',940,100,3000],
 ['turnLossPct','满舵掉速 %',24,0,80],
 ['secondaryKm','副炮范围 km',10,1,15]]){
 const label=document.createElement('label'), field=document.createElement('input');
 Object.assign(field,{type:'number',min,max,step:'any',value});
 params[key]=value;label.textContent=name;label.append(field);el('settings').append(label);
 field.onchange=()=>{
  params[key]=clamp(Number.isFinite(field.valueAsNumber)?field.valueAsNumber:value,min,max);field.value=params[key];
  if(key==='secondaryKm')secondaryRange=params.secondaryKm*1000;
  resetAutoMemory();
  if(activeEnemy)activeEnemy.nextOrder=null;
  draw();
 };
}
for(const [id,m] of Object.entries(helmMaps))el('maps').add(new Option(m.name,id));
el('maps').value=Object.keys(helmMaps).find(id=>helmMaps[id].name.includes('Rio'))||el('maps').value;
let land,mask,ship,trail,playing=false,gear=1,locked=0,last=0,trailTime=0,status='',simClock=0;
let selected=false,drag=null,goal=null,userGoal=null,placing=false,auto=false,autoPausedByClear=false;
let manualOverride=false;
const groundings=[];
let recoveryUntil=0,recoveryMinUntil=0,recoveryAttempts=0,lastGroundingAt=-999,lastGroundingPos=null,escapeUntil=0,escapeHeading=0;
const enemies=[];
let placingEnemies=false,activeEnemy=null,removedEnemies=0;
const KILL_DURATIONS=[30,60,90,120];
function randomKillDuration(){return KILL_DURATIONS[Math.floor(Math.random()*KILL_DURATIONS.length)]}
function placeMode(on){
 placingEnemies=on;el('placeEnemy').setAttribute('aria-pressed',String(on));
 canvas.style.cursor=on?'crosshair':'';
}
function clearEnemies(){
 if(activeEnemy){
  if(userGoal){goal=userGoal;navGoal=null;navPath=null;status='敌舰已清除，继续前往终点'}
  else{goal=null;navGoal=null;navPath=null;auto=false;gear=1;locked=0;el('autoDrive').setAttribute('aria-pressed','false')}
 }
 enemies.length=0;activeEnemy=null;removedEnemies=0;placeMode(false);
}
function enemyAddedRefresh(){
 if(userGoal)return; // goal first; contacts are handled after arrival
 activeEnemy=null;goal=null;navGoal=null;navPath=null;resetAutoMemory();
 if(auto){
  ensurePlaying();
  status='已补充敌舰，重新索敌';
 }else if(autoPausedByClear){
  autoPausedByClear=false;auto=true;
  el('autoDrive').setAttribute('aria-pressed','true');
  ensurePlaying();status='补充敌舰，恢复自动驾驶';
 }
}
el('placeEnemy').onclick=()=>{placeMode(!placingEnemies);canvas.focus();draw()};
el('clearEnemies').onclick=()=>{clearEnemies();draw()};
el('randomEnemies').onclick=()=>{deployRandomEnemies(20);draw()};
function deployRandomEnemies(count=20){
 placeMode(false);
 enemies.length=0;removedEnemies=0;
 const placed=[];
 for(let k=0;k<count;k++){
  for(let attempt=0;attempt<200;attempt++){
   const x=(.04+Math.random()*.92)*span,y=(.04+Math.random()*.92)*span;
   if(Math.hypot(x-spawnPoint.x,y-spawnPoint.y)<=secondaryRange)continue;
   if(blocked(x,y)||!reachableWater(x,y))continue;
   placed.push({x,y,h:Math.random()*Math.PI*2,seconds:0,duration:randomKillDuration(),
    id:removedEnemies+enemies.length+placed.length+1});
   break;
  }
 }
 enemies.push(...placed);
 if(userGoal){activeEnemy=null;goal=userGoal;navGoal=null;navPath=null}
 else enemyAddedRefresh();
 status=placed.length?'已随机部署 '+placed.length+' 艘敌舰'+(userGoal?'（先前往终点）':auto?'，已重新索敌':''):'未找到可部署水域';
}
function distanceTo(e){return Math.hypot(ship.x-e.x,ship.y-e.y)}
function approachEnemy(){
 // Pick a reachable point inside the range circle, leaving room for the hull.
 if(!activeEnemy){
  goal=null;navGoal=null;navPath=null;
  for(const e of [...enemies].sort((a,b)=>distanceTo(a)-distanceTo(b))){
   if(distanceTo(e)<=secondaryRange){activeEnemy=e;break}
   const heading=Math.atan2(ship.y-e.y,ship.x-e.x);
   const approachRadius=Math.max(1000,secondaryRange*.9);
   let best=null;
   for(const offset of [0,30,-30,60,-60,90,-90,135,-135,180]){
    const angle=heading+offset*Math.PI/180;
    const point={x:e.x+approachRadius*Math.cos(angle),y:e.y+approachRadius*Math.sin(angle)};
    if(Math.hypot(point.x-ship.x,point.y-ship.y)<600)continue;
    if(point.x<0||point.y<0||point.x>=span||point.y>=span||!goalAllowed(point.x,point.y))continue;
    const path=findPath(ship,point);
    if(!path?.length)continue;
    let length=0,previous=ship,legHeading=ship.h;
    for(const waypoint of [...path,point]){
     const dx=waypoint.x-previous.x,dy=waypoint.y-previous.y;
     if(Math.hypot(dx,dy)<1)continue;
     const direction=Math.atan2(dy,dx);
     length+=Math.hypot(dx,dy)+params.radius*Math.abs(Math.atan2(Math.sin(direction-legHeading),Math.cos(direction-legHeading)));
     legHeading=direction;previous=waypoint;
    }
    if(!best||length<best.length)best={point,path,length};
   }
   if(best){activeEnemy=e;goal=best.point;navGoal=goal;navPath=best.path;break}
  }
  if(!activeEnemy){gear=1;locked=0;auto=false;status='未找到进入副炮范围的航路';el('autoDrive').setAttribute('aria-pressed','false');return true}
 }
 if(distanceTo(activeEnemy)<=secondaryRange){
  const radial=Math.atan2(ship.y-activeEnemy.y,ship.x-activeEnemy.x);
  const distance=distanceTo(activeEnemy);
  const correction=Math.atan2(distance-secondaryRange*.85,1800);
  const tangent=side=>radial+side*(Math.PI/2+correction);
  if(!activeEnemy.side)activeEnemy.side=Math.abs(bearingError(tangent(1)))<=Math.abs(bearingError(tangent(-1)))?1:-1;
  if(legacyClearanceScore(ship.x,ship.y,tangent(activeEnemy.side))<9 &&
     legacyClearanceScore(ship.x,ship.y,tangent(-activeEnemy.side))>=12)activeEnemy.side*=-1;
  gear=3;
  if(activeEnemy.nextOrder==null||simClock>=activeEnemy.nextOrder){
   const wanted=tangent(activeEnemy.side);
   const nominal=clamp(bearingError(wanted)*2.2-ship.w*10,-1,1);
   let best=-Infinity;
   for(const u of [nominal,0,-.5,.5,-1,1]){
    let pose=ship,score=0;
    for(let t=0;t<60;t+=2){
     pose=integrateHull(pose,u,gear,2);
     if(collision(pose.x,pose.y,pose.h)){score-=1000-t;break}
     const range=Math.hypot(pose.x-activeEnemy.x,pose.y-activeEnemy.y);
     score+=Math.cos(wanted-pose.h)-Math.max(0,range-secondaryRange)/100;
    }
    if(score>best){best=score;locked=u}
   }
   activeEnemy.nextOrder=simClock+2;
  }
  motionGoal=null;
  return true;
 }
 if(!goal){activeEnemy=null;return true}
 return false;
}
function tickEnemies(dt){
 for(let i=enemies.length-1;i>=0;i--){
  const e=enemies[i];
  e.seconds=distanceTo(e)<=secondaryRange?e.seconds+dt:0;
  if(e.seconds<e.duration-1e-8)continue;
  enemies.splice(i,1);removedEnemies++;
  if(e===activeEnemy){activeEnemy=null;goal=null;navGoal=null;navPath=null}
 }
 if(!enemies.length&&auto){
  if(userGoal){goal=userGoal;navGoal=null;navPath=null;activeEnemy=null;status='模拟敌舰已全部清除，继续前往终点'}
  else{auto=false;autoPausedByClear=true;gear=1;locked=0;status='模拟敌舰已全部清除';el('autoDrive').setAttribute('aria-pressed','false')}
 }
}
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
 manualOverride=false;
 clearEnemies();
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
 ship={...spawn,h:0,v:0,straightV:0,r:0,w:0};trail=[spawn];gear=1;locked=0;trailTime=0;status='';simClock=0;
spawnPoint={x:spawn.x,y:spawn.y};navGrid=null;navPath=null;navGoal=null;
goal=null;userGoal=null;enemies.length=0;placing=false;auto=false;autoPausedByClear=false;resetAutoMemory();recoveryUntil=recoveryMinUntil=escapeUntil=0;recoveryAttempts=0;lastGroundingPos=null;el('autoDrive').setAttribute('aria-pressed','false');
 el('info').textContent=map.name+' · 客户端固定岸线 '+map.build;
 pause();draw()
}
function pause(){playing=false;keys.clear();el('play').textContent='开始 / 继续'}
function toggle(){
 if(playing){pause();return}
 selectShip(false);
 auto=!manualOverride&&(!!goal||enemies.length>0);
 el('autoDrive').setAttribute('aria-pressed',String(auto));
 playing=true;last=performance.now();el('play').textContent='暂停';canvas.focus()
}
function ensurePlaying(){if(!playing)toggle();else canvas.focus()}
function takeManualControl(){
 manualOverride=true;
 if(auto){
  auto=false;locked=0;recoveryUntil=escapeUntil=0;
  resetAutoMemory();navGoal=null;navPath=null;
  if(activeEnemy)activeEnemy.nextOrder=null;
  el('autoDrive').setAttribute('aria-pressed','false');
  status='已切回手动';
 }
 autoPausedByClear=false;
}
function startManual(){
 ensurePlaying();
 takeManualControl();
}
function lockRudder(direction){
 keys.clear();locked=direction?clamp(locked+direction*.5,-1,1):0;
}
orderNames.forEach((name,index)=>{
 const button=document.createElement('button');button.textContent=['倒车','停车','¼','½','¾','全速'][index];button.title=name;button.setAttribute('aria-label',name);
 button.onclick=()=>{startManual();gear=index;draw()};el('gears').append(button);
});
for(const button of document.querySelectorAll('[data-lock]')){
 button.onclick=()=>{startManual();lockRudder(Number(button.dataset.lock));draw()};
}
for(const button of document.querySelectorAll('[data-hold]')){
 const key=button.dataset.hold;
 button.onpointerdown=e=>{
  if(e.button!==0)return;
  e.preventDefault();startManual();button.setPointerCapture(e.pointerId);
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
function corridorClearance(x,y,h,distances=[500,900,1400,2000,2700,3500,4200]){
 let clearance=distances[distances.length-1];
 for(const d of distances){
  for(const half of [0,-150,150]){
   const px=x+d*Math.cos(h)-half*Math.sin(h);
   const py=y+d*Math.sin(h)+half*Math.cos(h);
   if(collision(px,py,h)&&d<clearance)clearance=d;
  }
 }
 return clearance;
}
function legacyClearanceScore(x,y,h){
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
const LEGACY_AVOIDANCE=new URLSearchParams(location.search).get('legacy')==='1';
let avoidSide=0,autoLastGoal=null,autoLastDist=0,autoLastAt=0,autoNoProgress=0;
function resetAutoMemory(){
 motionGoal=null;autoLastGoal=null;autoLastDist=0;autoLastAt=0;autoNoProgress=0;
}
// Search feasible helm orders from the current pose. Forecast and actual motion
// use the same hull integration; the route is discarded when the pose drifts.
let motionGoal=null,motionOrders=[],motionStarted=0;
function integrateHull(p,u,notch,dt){
 const r=p.r+clamp(u-p.r,-dt/params.shift,dt/params.shift);
 const straightTarget=orders[notch]*params.speed*.514444;
 const target=straightTarget*(1-params.turnLossPct/100*Math.abs(r));
 const gain=straightTarget===0?1:params.hp/165000;
 const responseFraction=1-Math.exp(-Math.LN10*gain*dt/params.t90);
 const v=p.v+(target-p.v)*responseFraction;
 // Replay the same gear history without steering to isolate turn loss.
 const previous=p.straightV??p.v;
 const straightV=previous+(straightTarget-previous)*responseFraction;
 const response=u===0&&r===0?1:4;
 const w=p.w+(r*v/params.radius-p.w)*(1-Math.exp(-dt/response));
 const h=p.h+w*dt;
 return {x:p.x+v*Math.cos(h)*dt,y:p.y+v*Math.sin(h)*dt,h,v,straightV,r,w};
}
function turnLossKn(){
 return Math.max(0,Math.abs(ship.straightV)-Math.abs(ship.v))/.514444;
}
function remainingWaterDistance(target){
 if(!navGrid)buildNavGrid();
 const [gx,gy]=navCell(target.x,target.y);
 const steps=new Int16Array(NAV*NAV).fill(-1),queue=[gy*NAV+gx];
 steps[queue[0]]=0;
 for(let i=0;i<queue.length;i++){
  const id=queue[i],x=id%NAV,y=Math.floor(id/NAV);
  for(const [dx,dy] of [[1,0],[-1,0],[0,1],[0,-1]]){
   const nx=x+dx,ny=y+dy,next=ny*NAV+nx;
   if(nx<0||ny<0||nx>=NAV||ny>=NAV||steps[next]>=0||navGrid[next])continue;
   steps[next]=steps[id]+1;queue.push(next);
  }
 }
 return p=>{
  const [x,y]=navCell(p.x,p.y),cells=steps[y*NAV+x];
  return cells<0?Math.hypot(p.x-target.x,p.y-target.y):cells*span/NAV;
 };
}
function planMotion(margin=70){
 const waterDistance=remainingWaterDistance(goal);
 const frontier=[],visited=new Set();
 function push(node){
  let i=frontier.length;frontier.push(node);
  while(i){const parent=(i-1)>>1;if(frontier[parent].score<=node.score)break;
   frontier[i]=frontier[parent];i=parent}frontier[i]=node;
 }
 function pop(){
  const first=frontier[0],tail=frontier.pop();if(!frontier.length)return first;
  let i=0;while(i*2+1<frontier.length){let j=i*2+1;
   if(j+1<frontier.length&&frontier[j+1].score<frontier[j].score)j++;
   if(frontier[j].score>=tail.score)break;frontier[i]=frontier[j];i=j}
  frontier[i]=tail;return first;
 }
 const distance=p=>Math.hypot(p.x-goal.x,p.y-goal.y);
 push({pose:ship,score:0,cost:0});
 for(let n=0;frontier.length&&n<2200;n++){
  const node=pop(),p=node.pose;
  const key=[Math.round(p.x/320),Math.round(p.y/320),Math.round(p.h*8/Math.PI)&15,Math.sign(p.v)].join(',');
  if(visited.has(key))continue;visited.add(key);
  // Forward-only: backing up to line up a turn was what produced repeated
  // reverse manoeuvres in autopilot; the helm must plan ahead instead.
  for(const u of [0,-1,1,-.5,.5]){
   let q=p;
   const notch=5,duration=65;
   for(let t=2;t<=duration;t+=2){
    for(let sub=0;sub<4;sub++)q=integrateHull(q,u,notch,.5);
    // Leave room for integration error between the two-second forecast
    // and the finer physics steps used on screen.
    if(collision(q.x,q.y,q.h)||collision(q.x+margin*Math.sin(q.h),q.y-margin*Math.cos(q.h),q.h)
      ||collision(q.x-margin*Math.sin(q.h),q.y+margin*Math.cos(q.h),q.h))break;
    const remaining=distance(q);
    if(remaining<195){
     const route=[{u,notch,duration:t,end:q}];
     for(let at=node;at.parent;at=at.parent)route.push(at.order);
     return route.reverse();
    }
    if(t+2>duration){
     const cost=node.cost+t,angle=Math.atan2(goal.y-q.y,goal.x-q.x);
     const error=Math.abs(Math.atan2(Math.sin(angle-q.h),Math.cos(angle-q.h)));
     const [cx,cy]=navCell(q.x,q.y),clear=navClear?navClear[cy*NAV+cx]:99;
     const wallPenalty=clear>=2?0:5;
     push({pose:q,parent:node,order:{u,notch,duration:t,end:q},cost,
      score:cost+wallPenalty+1.8*(.2*remaining+.8*waterDistance(q)+error*params.radius*.55)/(params.speed*.514444)});
    }
   }
  }
 }
 return [];
}
function followMotion(){
 if(motionGoal!==goal){
  motionGoal=goal;motionOrders=planMotion();if(!motionOrders.length)motionOrders=planMotion(0);motionStarted=simClock;
 }
 let leg=motionOrders[0];
 if(leg&&simClock-motionStarted>=leg.duration-1e-7){
  motionOrders.shift();motionStarted=simClock;
  if(Math.hypot(ship.x-leg.end.x,ship.y-leg.end.y)>70||!motionOrders.length){
   motionGoal=null;return false;
  }
  leg=motionOrders[0];
 }
 if(!leg)return false;
 locked=leg.u;gear=leg.notch;return true;
}
function autoStep(){
 // A user-placed goal owns the route first; enemies are handled after it.
 if(!training&&!userGoal&&enemies.length&&approachEnemy())return;
 if(!goal)return;
 const goalDist=Math.hypot(goal.x-ship.x,goal.y-ship.y);
 if(goalDist<300){
  if(!training&&!userGoal&&enemies.length){
   // Reached the staging point but the contact is still outside secondary
   // range (small ranges). Drop the point and let approachEnemy re-plan
   // instead of reporting "arrived" and stopping the whole autopilot.
   goal=null;navGoal=null;navPath=null;activeEnemy=null;resetAutoMemory();
   status='到达接敌点，重新选择敌舰';
   return;
  }
  gear=1;auto=false;locked=0;
  if(!training&&userGoal&&enemies.length){
   userGoal=null;goal=null;navGoal=null;navPath=null;activeEnemy=null;resetAutoMemory();
   auto=true;status='终点已到达，开始清除敌舰';
   el('autoDrive').setAttribute('aria-pressed','true');
  }else{
   status='已到达终点';
   el('autoDrive').setAttribute('aria-pressed','false');
  }
  return;
 }
 if(followMotion())return;
 const waypoint=pathWaypoint()||goal;
 if(autoLastGoal!==goal){autoLastGoal=goal;autoLastDist=goalDist;autoLastAt=simClock;autoNoProgress=0}
 else if(simClock-autoLastAt>=10){
  if(goalDist>autoLastDist-3)autoNoProgress+=10;else autoNoProgress=0;
  autoLastDist=goalDist;autoLastAt=simClock;
  if(autoNoProgress>=(training?60:20)){
   // The current path is not closing range: plan again from here.
   navGoal=null;navPath=null;autoNoProgress=0;
  }
 }
 const desired=Math.atan2(waypoint.y-ship.y,waypoint.x-ship.x);
 if(LEGACY_AVOIDANCE){
  let best=null,bestScore=-1;
  for(const deg of [0,5,-5,10,-10,15,-15,20,-20,26,-26,32,-32,40,-40,50,-50,65,-65,80,-80,100,-100,120,-120]){
   const heading=desired+deg*Math.PI/180;
   let score=legacyClearanceScore(ship.x,ship.y,heading);
   if(avoidSide&&deg&&Math.sign(deg)!==avoidSide&&score<15)score-=.5;
   if(score>bestScore){bestScore=score;best=heading}
   if(bestScore===15)break;
  }
  avoidSide=bestScore>=15?0:Math.sign(bearingError(best));
  locked=clamp(bearingError(best)*2.2-ship.w*10,-1,1);
  const error=Math.abs(bearingError(best))*180/Math.PI;
  gear=bestScore<8?1:bestScore<15?2:(error>=30?2:error>=15?3:error>=6?4:5);
 } else {
  let best=null,bestClear=-1,bestDeg=0;
  for(const deg of [0,8,-8,16,-16,24,-24,34,-34,45,-45,58,-58,72,-72,90,-90,110,-110,135,-135]){
   const heading=desired+deg*Math.PI/180;
   let clearance=corridorClearance(ship.x,ship.y,heading);
   if(avoidSide&&deg&&Math.sign(deg)!==avoidSide&&clearance<3500)clearance-=220;
   if(clearance>bestClear||(clearance===bestClear&&Math.abs(deg)<Math.abs(bestDeg))){
    bestClear=clearance;best=heading;bestDeg=deg;
   }
  }
  avoidSide=bestClear>=3500?0:(bestDeg>0?1:bestDeg<0?-1:avoidSide);
  locked=clamp(bearingError(best)*2.2-ship.w*10,-1,1);
  const error=Math.abs(bearingError(best))*180/Math.PI;
  gear=bestClear<1100?2:bestClear<1900?3
   :(error>=30?3:error>=15?4:5);
 }
 if(goalDist<800&&gear>3)gear=3;
 if(goalDist<500&&gear>2)gear=2;
}
const NAV=256;
let navGrid=null,navReachable=null,navPath=null,navGoal=null,navClear=null,spawnPoint=null;
function navCell(x,y){return [clamp(Math.floor(x/span*NAV),0,NAV-1),clamp(Math.floor(y/span*NAV),0,NAV-1)]}
function buildNavGrid(){
 navGrid=new Uint8Array(NAV*NAV);
 for(let y=0;y<NAV;y++)for(let x=0;x<NAV;x++){
  navGrid[y*NAV+x]=collision((x+.5)*span/NAV,(y+.5)*span/NAV,0)?1:0;
 }
 // The collision footprint is already 500x300 m and corner cutting is barred
 // below; a full-cell dilation on the finer 256 grid closed hull-width
 // straits that are actually passable, so it is left out.
 navReachable=new Uint8Array(NAV*NAV);
 // Distance (in cells) from every walkable cell to the nearest blocked cell
 // or map edge. A* multiplies its step cost by this clearance so it prefers
 // open water instead of equal-length shortcuts through narrow island gaps.
 navClear=new Int16Array(NAV*NAV).fill(-1);
 const clearQueue=[];
 for(let y=0;y<NAV;y++)for(let x=0;x<NAV;x++){
  const id=y*NAV+x;
  if(navGrid[id]||x===0||y===0||x===NAV-1||y===NAV-1){navClear[id]=0;clearQueue.push(id)}
 }
 for(let head=0;head<clearQueue.length;head++){
  const id=clearQueue[head],x=id%NAV,y=(id/NAV)|0;
  for(const [dx,dy] of [[1,0],[-1,0],[0,1],[0,-1]]){
   const nx=x+dx,ny=y+dy;
   if(nx<0||ny<0||nx>=NAV||ny>=NAV)continue;
   const nid=ny*NAV+nx;
   if(navClear[nid]>=0)continue;
   navClear[nid]=navClear[id]+1;clearQueue.push(nid);
  }
 }
 navReachable=new Uint8Array(NAV*NAV);
 const origin=(typeof training!=='undefined'&&training)?spawnPoint:(ship||spawnPoint);
 if(!origin)return;
 let [sx,sy]=navCell(origin.x,origin.y);
 if(navGrid[sy*NAV+sx]){
  // Dilation can cover the spawn cell in narrow water; start reachability
  // from the nearest free cell instead of declaring every goal unreachable.
  let found=null;
  for(let r=1;r<=6&&!found;r++)for(let dy=-r;dy<=r&&!found;dy++)for(let dx=-r;dx<=r;dx++){
   if(Math.max(Math.abs(dx),Math.abs(dy))!==r)continue;
   const nx=sx+dx,ny=sy+dy;
   if(nx>=0&&ny>=0&&nx<NAV&&ny<NAV&&!navGrid[ny*NAV+nx]){found=[nx,ny];break}
  }
  if(!found)return;
  [sx,sy]=found;
 }
 const queue=[sy*NAV+sx];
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
  let picked=i;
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
   const clear=navClear?navClear[nid]:99;
   const penalty=clear>=3?1:clear>=2?1.15:1.8;
   const tentative=gScore[id]+(dx&&dy?Math.SQRT2:1)*penalty;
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
  while(navPath.length>1&&Math.hypot(navPath[0].x-ship.x,navPath[0].y-ship.y)<600&&segmentClear(ship,navPath[1]))navPath.shift();
  if(navPath.length===1&&Math.hypot(navPath[0].x-ship.x,navPath[0].y-ship.y)<600)return goal;
  if(navPath.length)return navPath[0];
 }
 return goal;
}
function refreshRate(){el('rateOut').textContent=Number(el('rate').value)+'×'}
refreshRate();el('rate').oninput=refreshRate;
function groundingRecord(){
 const blockedDirs=[];
 for(let k=0;k<16;k++){
  const angle=k*Math.PI/8;
  if(blocked(ship.x+450*Math.cos(angle),ship.y+450*Math.sin(angle)))blockedDirs.push(k*22.5);
 }
 let nearestShoreM=null;
 for(let d=100;d<=2000&&nearestShoreM===null;d+=100){
  for(let k=0;k<16;k++){
   const angle=k*Math.PI/8;
   if(blocked(ship.x+d*Math.cos(angle),ship.y+d*Math.sin(angle))){nearestShoreM=d;break}
  }
 }
 return {
  at:+simClock.toFixed(1),wall:new Date().toISOString(),map:el('maps').value,
  pos:[+(ship.x/span).toFixed(3),+(ship.y/span).toFixed(3)],
  headingDeg:Math.round(((ship.h*180/Math.PI+90)%360+360)%360),
  speedKn:+(ship.v/.514444).toFixed(1),gear,rudder:+ship.r.toFixed(2),
  blockedDirs,nearestShoreM,
  goalType:userGoal?'user':goal?'enemy-approach':'none',
  goal:goal?[+(goal.x/span).toFixed(3),+(goal.y/span).toFixed(3)]:null,
  activeEnemy:activeEnemy?activeEnemy.id:null,
  enemyKm:activeEnemy?+(Math.hypot(ship.x-activeEnemy.x,ship.y-activeEnemy.y)/1000).toFixed(2):null,
  trail:trail.slice(-10).map(p=>[+(p.x/span).toFixed(3),+(p.y/span).toFixed(3)]),
 };
}
function bestOpenClearance(){
 let best=0;
 for(let k=0;k<24;k++){
  const clearance=corridorClearance(ship.x,ship.y,k*Math.PI/12,[500,900,1400]);
  if(clearance>best)best=clearance;
 }
 return best;
}
function resumeDirectionClearance(){
 const target=goal||(activeEnemy?{x:activeEnemy.x,y:activeEnemy.y}:null);
 if(!target)return bestOpenClearance();
 const heading=Math.atan2(target.y-ship.y,target.x-ship.x);
 return corridorClearance(ship.x,ship.y,heading,[500,900,1400]);
}
function groundRecoverySeconds(){
 const shore=(groundings[groundings.length-1]||{}).nearestShoreM||400;
 // Back far enough to clear the bow AND have the full turning circle of
 // open water ahead, at the simulator's astern speed. Never shorter than 10 s.
 const astern=Math.abs(orders[0])*params.speed*.514444;
 const turn=params.radius||940;
 return clamp((shore+turn+300)/Math.max(1,astern),10,600);
}
function bestOpenHeading(){
 let best=ship.h,bestClear=-1;
 for(let k=0;k<24;k++){
  const heading=k*Math.PI/12;
  const clearance=corridorClearance(ship.x,ship.y,heading,[600,1200,1800]);
  if(clearance>bestClear){bestClear=clearance;best=heading}
 }
 return best;
}
function finishGroundingRecovery(){
 recoveryUntil=0;recoveryMinUntil=0;gear=3;
 escapeUntil=simClock+10;escapeHeading=bestOpenHeading();
 navGoal=null;navPath=null;resetAutoMemory();
 status='倒船脱困完成，先驶离岸边再继续任务';
}
function advance(dt){
 const recovering=auto&&recoveryUntil>simClock;
 const escaping=auto&&!recovering&&simClock<escapeUntil;
 if(auto&&!recovering&&!escaping){
  autoStep();
  // Last-line shore guard: whatever branch produced the helm (enemy
  // circling, motion plan, waypoint steering), never keep ¾/full speed with
  // land inside the stopping distance.
  const clear=corridorClearance(ship.x,ship.y,ship.h,[500,900,1400]);
  if(clear<500)gear=Math.min(gear,2);
  else if(clear<900)gear=Math.min(gear,3);
 }
 if(recovering){gear=0;locked=0}
 else if(escaping){
  const error=((escapeHeading-ship.h+3*Math.PI)%(2*Math.PI))-Math.PI;
  locked=clamp(error*2.2,-1,1);
  gear=3;
 }
 const u=keys.has('a')||keys.has('d')?Number(keys.has('d'))-Number(keys.has('a')):locked;
 const next=integrateHull(ship,u,gear,dt);
 const {x,y,h}=next;
 if(collision(x,y,h)){
  groundings.push(groundingRecord());
  if(groundings.length>200)groundings.shift();
  ship.v=ship.straightV=ship.w=0;
  const nearSameSpot=lastGroundingPos
    &&Math.hypot(ship.x-lastGroundingPos.x,ship.y-lastGroundingPos.y)<=1500;
  if(!nearSameSpot)recoveryAttempts=0;
  lastGroundingPos={x:ship.x,y:ship.y};
  lastGroundingAt=simClock;
  if(recovering){
   // Backed into shoreline behind us: stop reversing and try a forward
   // escape instead of counting this as another failed attempt.
   finishGroundingRecovery();
   status='倒船遇到岸线，改为向前脱离';
   return;
  }
  if(auto&&!training&&recoveryAttempts<3){
   recoveryAttempts++;
   const seconds=groundRecoverySeconds();
   recoveryMinUntil=simClock+Math.min(10,seconds);
   recoveryUntil=simClock+seconds;
   gear=0;locked=0;escapeUntil=0;
   status='触岸，倒船脱困中（约 '+Math.round(seconds)+' 秒，记录 #'+groundings.length+'）';
   navGoal=null;navPath=null;motionGoal=null;motionOrders=[];
   return;
  }
  if(auto&&!training){
   auto=false;
   gear=1;
   status='触岸，同一位置连续 3 次倒船仍未脱困，已停止自动驾驶（记录 #'+groundings.length+'）';
   el('autoDrive').setAttribute('aria-pressed','false');
   pause();return;
  }
  gear=1;status='触岸，请换向退出';pause();return;
 }
 Object.assign(ship,next);if(Math.abs(ship.v)>1)status='';
 simClock+=dt;
 if(recovering){
  // Do not back blindly into the shoreline behind the stern.
  const sternClear=corridorClearance(ship.x,ship.y,ship.h+Math.PI,[300,700,1100]);
  if(sternClear<700){
   finishGroundingRecovery();
   status='船尾临近岸线，停止倒船，改为向前脱离';
  }else if(simClock>=recoveryMinUntil&&resumeDirectionClearance()>=900
     &&corridorClearance(ship.x,ship.y,ship.h,[800,1200,1600])>=1600){
   finishGroundingRecovery();
  }else if(simClock>=recoveryUntil){
   if(recoveryAttempts<3){
    recoveryAttempts++;
    const seconds=groundRecoverySeconds();
    recoveryMinUntil=simClock+Math.min(10,seconds);
    recoveryUntil=simClock+seconds;
    status='净空仍不足，继续倒船脱困（第 '+recoveryAttempts+' 次，约 '+Math.round(seconds)+' 秒）';
   }else{
    recoveryUntil=0;recoveryMinUntil=0;escapeUntil=0;gear=1;auto=false;
    status='触岸，多次倒船仍未脱困，已停止自动驾驶';
    el('autoDrive').setAttribute('aria-pressed','false');
    pause();
   }
  }
 }
 if(!training&&enemies.length)tickEnemies(dt);
 trailTime+=dt;if(trailTime>=2){trail.push({x,y});trailTime=0}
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
 else{ship.h=h;ship.w=0;resetAutoMemory();status=''}
 el('bearing').value=Number(bearing().toFixed(2))%360;draw();
}
el('bearingForm').onsubmit=e=>{
 e.preventDefault();if(selected)setBearing(el('bearing').valueAsNumber);
};
canvas.onpointerdown=e=>{
 if(e.button!==0||!e.isPrimary)return;
 const marker=el('vessel').getBoundingClientRect();
 if(placingEnemies&&!training){
  const rect=canvas.getBoundingClientRect(),cam=camera();
  const x=cam.left+(e.clientX-rect.left)*cam.view/rect.width,y=cam.top+(e.clientY-rect.top)*cam.view/rect.height;
  if(blocked(x,y))status='敌舰只能放在水域';
  else if(Math.hypot(x-spawnPoint.x,y-spawnPoint.y)<=secondaryRange)status='敌舰不能放在出生位置副炮范围内';
  else{enemies.push({x,y,seconds:0,duration:randomKillDuration(),id:removedEnemies+enemies.length+1});enemyAddedRefresh()}
  draw();return;
 }
 const hit=Math.hypot(e.clientX-marker.left-marker.width/2,e.clientY-marker.top-marker.height/2)<=Math.max(36,marker.width,marker.height);
 if(!hit){
  const rect=canvas.getBoundingClientRect(),cam=camera();
  const x=cam.left+(e.clientX-rect.left)*cam.view/rect.width;
  const y=cam.top+(e.clientY-rect.top)*cam.view/rect.height;
  if(!goalAllowed(x,y))status='终点必须远离山体且与本舰连通（封闭水域不可达）';
  else{
   manualOverride=false;
   goal={x,y};userGoal={x,y};activeEnemy=null;navGoal=null;navPath=null;resetAutoMemory();
   status=auto?'已更新终点，到达后再清除敌舰':'终点已放置，点“自动前往”开始';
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
 else if(x!==ship.x||y!==ship.y){ship.x=x;ship.y=y;trail=[{x,y}];trailTime=0;navGrid=null;navReachable=null;navPath=null;navGoal=null;resetAutoMemory();status=''}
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
 if(enemies.length&&!training){
  ctx.save();ctx.strokeStyle='#51918e';ctx.setLineDash([6/factor,5/factor]);ctx.beginPath();ctx.arc(ship.x,ship.y,secondaryRange,0,2*Math.PI);ctx.stroke();ctx.setLineDash([]);
  for(const e of enemies){
   ctx.fillStyle=e===activeEnemy?'#ae352c':'#ae5845';ctx.beginPath();ctx.arc(e.x,e.y,5/factor,0,2*Math.PI);ctx.fill();
   ctx.font=(13/factor)+'px sans-serif';ctx.fillText('#'+e.id+(' '+e.seconds.toFixed(0)+'/'+e.duration+'s'),e.x+7/factor,e.y);
  }
  ctx.restore();
 }
 el('enemyInfo').textContent=(placingEnemies?'点击水域连续布置 · ':'')+(enemies.length||removedEnemies?
  '剩余 '+enemies.length+' · 已清除 '+removedEnemies+(activeEnemy?' · #'+activeEnemy.id+' 距离 '+(distanceTo(activeEnemy)/1000).toFixed(1)+' km · 接触 '+activeEnemy.seconds.toFixed(0)+'/'+activeEnemy.duration+' s':''):'副炮范围 '+(secondaryRange/1000)+' km，半速绕行，每艘消灭时长随机 '+KILL_DURATIONS[0]+'–'+KILL_DURATIONS[KILL_DURATIONS.length-1]+' 秒')+(groundings.length?' · 触岸记录 '+groundings.length:'');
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
 el('telemetry').textContent=[(ship.v/.514444).toFixed(1)+' kn','航向 '+Math.round(((ship.h*180/Math.PI+90)%360+360)%360)+'°'].join(' · ');
 el('telemetry').title=status||'';
 const straightKn=Math.abs(ship.straightV)/.514444;
 const loss=turnLossKn();
 const lossPct=straightKn>=.1?loss/straightKn*100:0;
 el('turnLoss').textContent=loss.toFixed(1)+' kn · '+lossPct.toFixed(1)+'%';
 el('simTime').textContent=Math.floor(simClock/60)+':'+String(Math.floor(simClock%60)).padStart(2,'0');
}
function frame(now){let dt=playing?Math.min(.12,(now-last)/1000)*Number(el('rate').value):0;last=now;
 while(playing&&dt>0){const tick=Math.min(.1,dt);advance(tick);dt-=tick}if(playing||status)draw();requestAnimationFrame(frame)}
window.addEventListener('keydown',e=>{
 if(['INPUT','SELECT','BUTTON'].includes(e.target.tagName))return;
 const k=e.key.toLowerCase();if(!['w','s','a','d','q','e',' '].includes(k))return;e.preventDefault();
 if(k!==' '&&playing)takeManualControl();
 if(k===' '&&!e.repeat){toggle();return}if(!playing)return;
 if('ad'.includes(k)){locked=0;keys.add(k)}else if(!e.repeat){
 if(k==='w'||k==='s')gear=clamp(gear+(k==='w'?1:-1),0,5);
 if(k==='q'||k==='e')lockRudder(k==='q'?-1:1)}
});
window.addEventListener('keyup',e=>keys.delete(e.key.toLowerCase()));
window.addEventListener('blur',()=>{if(!training)pause()});document.addEventListener('visibilitychange',()=>{if(document.hidden&&!training)pause()});
el('maps').onchange=reset;el('zoom').onchange=()=>{draw();canvas.focus()};el('rate').onchange=()=>canvas.focus();el('reset').onclick=reset;el('play').onclick=toggle;
el('autoDrive').onclick=()=>{
 if(!goal&&!enemies.length){status='请先放置终点或模拟敌舰';draw();return}
 if(auto)takeManualControl();
 else{
  manualOverride=false;auto=true;autoPausedByClear=false;keys.clear();locked=0;
  el('autoDrive').setAttribute('aria-pressed','true');
  status='自动驾驶中';ensurePlaying();
 }
 draw();canvas.focus();
};
el('mapCycle').onclick=()=>{
 const ids=Object.keys(helmMaps),index=ids.indexOf(el('maps').value);
 el('maps').value=ids[(index+1)%ids.length];
 reset();
};
let training=false,trainAbort=false,trainStats=null,trainIndex=0,trainTotal=0,trainSaved=null,trainLog=[],trainDrawnAt=0;
function newTrainStats(){return{success:0,collision:0,stuck:0,timeout:0,nopath:0,successTime:0,reversals:0}}
function goalAllowed(x,y){
 if(collision(x,y,0)||!reachableWater(x,y))return false;
 for(let k=0;k<8;k++){
  const angle=k*Math.PI/4;
  if(blocked(x+250*Math.cos(angle),y+250*Math.sin(angle)))return false;
 }
 return true;
}
function createEnemies(count=20){
 const list=[];
 for(let k=0;k<count;k++){
  for(let attempt=0;attempt<200;attempt++){
   const x=(.06+Math.random()*.88)*span,y=(.06+Math.random()*.88)*span;
   const away=Math.hypot(x-spawnPoint.x,y-spawnPoint.y);
   if(away<=secondaryRange||away>22000||!reachableWater(x,y)||blocked(x,y))continue;
   list.push({x,y,h:Math.random()*Math.PI*2,seconds:0,duration:randomKillDuration()});
   break;
  }
 }
 return list;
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
 ship={...spawnPoint,h:0,v:0,straightV:0,r:0,w:0};trail=[{x:ship.x,y:ship.y}];trailTime=0;simClock=0;
 gear=5;locked=0;avoidSide=0;auto=true;status='';playing=false;navGoal=null;navPath=null;resetAutoMemory();
 let picked=null;
 const enemyTargets=createEnemies(20).map(item=>({x:item.x,y:item.y}));
 for(let k=0;k<4&&!picked;k++){
  const candidate=(enemyTargets.length?enemyTargets[Math.floor(Math.random()*enemyTargets.length)]:null)||randomTrainingGoal();
  if(!candidate)continue;
  const path=findPath(ship,candidate);
  if(path&&path.length){picked=candidate;navPath=path}
 }
 if(!picked){trainStats.nopath++;return}
 goal=picked;navGoal=picked;
 const record={goal:{x:Math.round(picked.x),y:Math.round(picked.y)},result:null,route:[],maxTurnLossKn:0,turnLossPct:params.turnLossPct};
 let lastDistance=Math.hypot(goal.x-ship.x,goal.y-ship.y),slowSeconds=0;
 for(let step=0;step<12000;step++){
  // advance() runs the steering controller once per physics step.
  advance(0.2);
  record.maxTurnLossKn=Math.max(record.maxTurnLossKn,turnLossKn());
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
   trainStats.collision++;trainStats.reversals++;trainLog.push(record);return}
  if(!auto){record.result='success';record.seconds=step*.2;trainStats.success++;trainStats.successTime+=step*.2;trainLog.push(record);return}
  if(step%25===0){
   const distance=Math.hypot(goal.x-ship.x,goal.y-ship.y);
   if(distance>lastDistance-1&&(ship.v/.514444)<0.5&&gear>=3)slowSeconds+=5;
   else slowSeconds=0;
   lastDistance=distance;
   if(slowSeconds>=20){record.result='stuck';trainStats.stuck++;trainStats.reversals++;trainLog.push(record);return}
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
  +` · 需倒车 ${s.reversals}`
  +(lastCollision?`\n最近触岸：航向 ${lastCollision.collision.headingDeg}°、`
    +`${lastCollision.collision.speedKn} kn、舵 ${lastCollision.collision.rudder}、`
    +`岸线方向 [${lastCollision.collision.blockedDirs.join(',')}]°、`
    +`距终点 ${lastCollision.collision.goalDistKm} km`:'');
}
function restoreAfterTraining(){
 training=false;
 if(trainSaved){
  Object.assign(ship,trainSaved.ship);goal=trainSaved.goal;userGoal=trainSaved.userGoal;auto=trainSaved.auto;
  gear=trainSaved.gear;locked=trainSaved.locked;status=trainSaved.status;trailTime=trainSaved.trailTime;
  resetAutoMemory();
  simClock=trainSaved.simClock;trail=trainSaved.trail;navGoal=null;navPath=null;playing=false;
  el('play').textContent='开始 / 继续';
  el('autoDrive').setAttribute('aria-pressed',String(auto));
  draw();fitControls();
 }
}
function trainChunk(){
 if(!training)return;
 if(trainAbort){restoreAfterTraining();return}
 const started=performance.now();
 while(trainIndex<trainTotal&&performance.now()-started<12){
  runTrainingEpisode();trainIndex++;
 }
 reportTraining();if(performance.now()-trainDrawnAt>400){trainDrawnAt=performance.now();draw();}
 if(trainIndex<trainTotal)setTimeout(trainChunk,0);
 else restoreAfterTraining();
}
function startTraining(){
 if(training)return;
 trainTotal=clamp(parseInt(el('trainRounds').value,10)||1000,10,5000);
 pause();
 trainSaved={ship:{...ship},goal,userGoal,auto,gear,locked,status,simClock,trailTime,trail};
 auto=false;el('autoDrive').setAttribute('aria-pressed','false');
 buildNavGrid();spawnPoint=spawnPoint||{x:ship.x,y:ship.y};
 trainStats=newTrainStats();trainIndex=0;trainAbort=false;training=true;
 trainChunk();
}
el('trainStart').onclick=startTraining;
el('trainStop').onclick=()=>{trainAbort=true};
el('trainClear').onclick=()=>{if(!training){trainStats=null;trainLog=[];el('trainStatus').textContent='未开始';el('trainProgress').value=0}};
el('trainExport').onclick=()=>{
 if(!trainStats&&!groundings.length)return;
 const payload={map:el('maps').value,mapName:(helmMaps[el('maps').value]||{}).name||'',
  generatedAt:new Date().toISOString(),rounds:trainIndex,stats:trainStats?{...trainStats}:null,
  collisions:trainLog.filter(item=>item.result==='collision').slice(-300),
  episodes:trainLog.slice(-2000),groundings:groundings.slice(-200)};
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

