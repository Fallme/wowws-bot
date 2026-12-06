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
let land,mask,ship,trail,playing=false,gear=1,locked=0,last=0,trailTime=0,status='';
let selected=false,drag=null,goal=null,placing=false,auto=false;
function blocked(x,y){
 const px=Math.floor(x/span*1024),py=Math.floor(y/span*1024);
 return px<0||py<0||px>=1024||py>=1024||mask[(py*1024+px)*4+3]>0;
}
function collision(x,y,h){
 return [-85,0,85].some(along=>[-18,0,18].some(side=>blocked(x+along*Math.cos(h)-side*Math.sin(h),y+along*Math.sin(h)+side*Math.cos(h))));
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
 ship={...spawn,h:0,v:0,r:0,w:0};trail=[spawn];gear=1;locked=0;trailTime=0;status='';
goal=null;placing=false;auto=false;el('placeGoal').setAttribute('aria-pressed','false');el('autoDrive').setAttribute('aria-pressed','false');
 el('info').textContent=map.islands.length+' 片识别岛岸 · '+(map.score<0?'轮廓待核验':map.score<.5?'轮廓可信度较低':'已作图像对照');
 pause();draw()
}
function pause(){playing=false;keys.clear();el('play').textContent='开始 / 继续'}
function toggle(){if(playing)pause();else{selectShip(false);playing=true;last=performance.now();el('play').textContent='暂停';canvas.focus()}}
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
 for(const d of [400,900,1500,2200,3000]){
  for(const half of [0,-55,55]){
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
let avoidSide=0;
function autoStep(){
 if(!goal)return;
 const dx=goal.x-ship.x,dy=goal.y-ship.y,dist=Math.hypot(dx,dy);
 if(dist<250){
  gear=1;auto=false;locked=0;status='已到达终点';
  el('autoDrive').setAttribute('aria-pressed','false');
  return;
 }
 const desired=Math.atan2(dy,dx);
 let best=null,bestScore=-1;
 for(const deg of [0,5,-5,10,-10,15,-15,20,-20,26,-26,32,-32,40,-40,50,-50,65,-65,80,-80,100,-100,120,-120]){
  const heading=desired+deg*Math.PI/180;
  let score=clearanceScore(ship.x,ship.y,heading);
  if(avoidSide&&deg&&Math.sign(deg)!==avoidSide&&score<15)score-=.5;
  if(score>bestScore){bestScore=score;best=heading}
 }
 avoidSide=bestScore>=15?0:Math.sign(bearingError(best));
 locked=clamp(bearingError(best)*2.5,-1,1);
 // Full ahead in open water; ease the telegraph only when the corridor is
 // already pinched so the ship can actually follow the chosen turn.
 gear=bestScore>=15?5:(bestScore>=10?3:2);
}
function advance(dt){
 if(auto)autoStep();
 const u=keys.has('a')||keys.has('d')?Number(keys.has('d'))-Number(keys.has('a')):locked;
 ship.r+=clamp(u-ship.r,-dt/params.shift,dt/params.shift);
 const target=orders[gear]*params.speed*.514444*(1-.24*Math.abs(ship.r));
 const gain=target===0?1:params.hp/165000;
 ship.v+=(target-ship.v)*(1-Math.exp(-Math.LN10*gain*dt/params.t90));
 ship.w+=(ship.r*ship.v/params.radius-ship.w)*(1-Math.exp(-dt/4));
 const h=ship.h+ship.w*dt,x=ship.x+ship.v*Math.cos(h)*dt,y=ship.y+ship.v*Math.sin(h)*dt;
 if(collision(x,y,h)){ship.v=ship.w=0;gear=1;status='触岸，请换向退出';pause();return}
 Object.assign(ship,{x,y,h});if(Math.abs(ship.v)>1)status='';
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
 const hit=Math.hypot(e.clientX-marker.left-marker.width/2,e.clientY-marker.top-marker.height/2)<=Math.max(16,marker.width/2,marker.height/2);
 if(!hit){
  const rect=canvas.getBoundingClientRect(),cam=camera();
  const x=cam.left+(e.clientX-rect.left)*cam.view/rect.width;
  const y=cam.top+(e.clientY-rect.top)*cam.view/rect.height;
  if(blocked(x,y))status='终点必须在可航水域';
  else{
   goal={x,y};
   status=auto?'已更新终点':'终点已放置，点“自动前往”开始';
  }
  draw();return;
 }
 selectShip(true);
 drag={id:e.pointerId,x:e.clientX,y:e.clientY,originX:ship.x,originY:ship.y,camera:camera()};
 canvas.setPointerCapture(e.pointerId);canvas.focus();
 draw();
};
canvas.onpointermove=e=>{
 if(!drag||drag.id!==e.pointerId)return;
 const rect=canvas.getBoundingClientRect();
 const x=drag.originX+(e.clientX-drag.x)*drag.camera.view/rect.width;
 const y=drag.originY+(e.clientY-drag.y)*drag.camera.view/rect.height;
 if(collision(x,y,ship.h)){status='请选择可航水域'}
 else if(x!==ship.x||y!==ship.y){ship.x=x;ship.y=y;trail=[{x,y}];trailTime=0;status=''}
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
 el('order').textContent=locked===0?'固定舵回中':(locked<0?'固定左舵 ':'固定右舵 ')+Math.abs(locked)*100+'%';
 const percent=Math.round(ship.r*100),pos=50+percent/2;
 const meter=el('rudder');meter.setAttribute('aria-valuenow',percent);
 meter.firstElementChild.style.left=Math.min(50,pos)+'%';
 meter.firstElementChild.style.width=Math.abs(percent/2)+'%';
 meter.lastElementChild.style.left=pos+'%';
 el('reading').textContent=percent?(percent<0?'左 ':'右 ')+Math.abs(percent)+'%':'中舵';
 el('telemetry').textContent=[(ship.v/.514444).toFixed(1)+' kn','航向 '+Math.round(((ship.h*180/Math.PI+90)%360+360)%360)+'°',status].filter(Boolean).join(' · ');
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
window.addEventListener('blur',pause);document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
el('maps').onchange=reset;el('zoom').onchange=()=>{draw();canvas.focus()};el('rate').onchange=()=>canvas.focus();el('reset').onclick=reset;el('play').onclick=toggle;
el('placeGoal').onclick=()=>{
 status='点击海图任意可航水域放置终点';
 draw();canvas.focus();
};
el('autoDrive').onclick=()=>{
 if(!goal){status='请先放置终点';draw();return}
 auto=!auto;el('autoDrive').setAttribute('aria-pressed',String(auto));
 if(auto){status='自动前往终点';ensurePlaying()}else{locked=0;status='已切回手动'}
 draw();canvas.focus();
};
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

