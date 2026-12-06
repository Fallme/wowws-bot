function normalizedPoint(value){return Array.isArray(value)&&value.length>=2&&value.every(Number.isFinite)?[Math.max(0,Math.min(1,Number(value[0]))),Math.max(0,Math.min(1,Number(value[1])))]:null;}
function normalizedVector(value){return Array.isArray(value)&&value.length>=2&&value.every(Number.isFinite)?[Number(value[0]),Number(value[1])]:null;}
function placeMapElement(element,point){if(!point){element.hidden=true;return;}element.hidden=false;element.style.left=`${point[0]*100}%`;element.style.top=`${point[1]*100}%`;}
function radarNode(className,text,point,radius=0){const node=document.createElement("span");node.className=className;node.textContent=text;node.style.left=`${point[0]*100}%`;node.style.top=`${point[1]*100}%`;if(radius){node.style.width=`${radius*200}%`;node.style.height=`${radius*200}%`;}return node;}
function radarIsland(shape){
  const points = (Array.isArray(shape?.points) ? shape.points : []).map(normalizedPoint).filter(Boolean);
  if(points.length < 3) return null;
  const land = document.createElementNS("http://www.w3.org/2000/svg","polygon");
  land.setAttribute("points",points.map(([x,y]) => `${(x*1000).toFixed(2)},${(y*1000).toFixed(2)}`).join(" "));
  return land;
}
function renderMinimapTelemetry(data){
  const $ = selector => document.querySelector(selector);
  const player=normalizedPoint(data.minimap_player),target=normalizedPoint(data.navigation_target),zone=normalizedPoint(data.capture_zone_center),enemy=normalizedPoint(data.nearest_enemy);
  placeMapElement($("#mapPlayer"),player);placeMapElement($("#mapGoal"),target);placeMapElement($("#mapEnemy"),enemy);placeMapElement($("#mapObjective"),zone);
  const heading=normalizedVector(data.minimap_heading);if(player&&heading){const degrees=Math.atan2(heading[1],heading[0])*180/Math.PI+90;$("#mapPlayer").style.setProperty("--heading-deg",`${degrees}deg`);}else $("#mapPlayer").style.setProperty("--heading-deg","0deg");
  const objective=$("#mapObjective"),radius=Math.max(0,Math.min(.25,Number(data.capture_zone_radius)||0));if(zone&&radius){objective.style.width=`${radius*200}%`;objective.style.height=`${radius*200}%`;}$("#mapObjectiveLabel").textContent=data.capture_zone_label||"点";
  const line=$("#routeLine");if(player&&target){const size=$("#routeVisual").clientWidth||210,dx=(target[0]-player[0])*size,dy=(target[1]-player[1])*size;line.hidden=false;line.style.left=`${player[0]*100}%`;line.style.top=`${player[1]*100}%`;line.style.width=`${Math.hypot(dx,dy)}px`;line.style.transform=`rotate(${Math.atan2(dy,dx)*180/Math.PI}deg)`;}else line.hidden=true;
  const zones=Array.isArray(data.capture_zones)?data.capture_zones:[];
  $("#mapZones").replaceChildren(...zones.flatMap(item=>{
    const point=normalizedPoint(item.position);
    if(!point)return [];
    const status=["friendly","hostile","neutral"].includes(item.state)?item.state:"unknown";
    const label=String(item.label||"点").slice(0,2), pending=item.confirmed===false;
    const n=radarNode(`radar-zone ${status}${pending?" provisional":""}`,label,point,Math.max(.025,Math.min(.25,Number(item.radius)||.05)));
    n.title=`${label} · ${pending?"待多帧确认，不用于驾驶":"已确认"}`;
    return [n];
  }));
  // Don't show a large capture ring on a mere fallback navigation target.
  if(zone && !zones.some(z=>z.confirmed!==false && normalizedPoint(z.position) &&
         Math.hypot(z.position[0]-zone[0],z.position[1]-zone[1])<.023)) objective.hidden=true;
  const islands=Array.isArray(data.minimap_islands)?data.minimap_islands:[], islandLayer=$("#mapIslands");
  const signature=JSON.stringify(islands.map(shape=>shape.points));
  if(islandLayer._geometry!==signature){
    islandLayer.replaceChildren(...islands.map(radarIsland).filter(Boolean));
    islandLayer._geometry=signature;
  }
  const trail=Array.isArray(data.minimap_trail)?data.minimap_trail:[],trailSvg=$("#mapTrail"),trailLine=$("#mapTrailLine");
  let penDown=false;
  const path=trail.map(value=>{
    const p=normalizedPoint(value);
    if(!p){penDown=false;return "";}
    const command=penDown?"L":"M";penDown=true;
    return `${command}${(p[0]*100).toFixed(2)},${(p[1]*100).toFixed(2)}`;
  }).join(" ");
  trailLine.setAttribute("d",path);
  trailSvg.hidden=!path.includes("L");
  const contacts=Array.isArray(data.minimap_contacts)?data.minimap_contacts:[],contactLayer=$("#mapContacts");contactLayer.replaceChildren(...contacts.map(item=>{const point=normalizedPoint(item.position);return point?radarNode("radar-contact",item.kind==="enemy"?"◆":"•",point):null;}).filter(Boolean));
  const inside=data.inside_capture_point&&data.capture_zone_label?` · 已进入${data.capture_zone_label}点`:"";$("#routePhase").title=`小地图敌舰 ${Number(data.minimap_enemy_count||0)} 艘${inside}`;
}

if(typeof module!=="undefined" && module.exports) module.exports={renderMinimapTelemetry};
