const $ = selector => document.querySelector(selector);
const state = {config:null,calibration:null,launcher:"steam",mode:"cooperative",ship:"pommern",shipTab:"presets",activePresetId:"",shipPage:null,userSelectedShip:false,limitType:"rounds",running:false,paused:false,terminating:false,resumeCandidate:null,runId:null,startedAt:0,completed:0,current:0,rewardsStatus:"pending",rewardsRound:0};
const customStorage={name:"wowws.customShipName",range:"wowws.customSecondaryRange",selected:"wowws.selectedShip",tab:"wowws.shipTab",preset:"wowws.customPresetId",launcher:"wowws.launcherClient"};
const labels={cooperative:"联合作战",asymmetric:"非对称作战"};
const statusLabels={idle:"待机",starting:"启动中",launching_game:"启动游戏",entering_game:"进入游戏",preparing:"准备战斗",battle:"战斗中",paused:"已暂停",collecting_rewards:"结算统计",recovering:"状态恢复",requeueing:"进入下一局",returning:"返回港口",completed:"计划完成",stopped:"已停止",failed:"运行异常"};
const movementLabels={idle:"等待任务",autopilot_route:"游戏自动航行",route_planning:"规划航线",opening:"驶向中央点",route_transit:"按航线推进",search:"驶向中央点",approach:"点内接敌",hold_range:"维持副炮距离",hold_capture:"点内留守",separate:"主动拉开",avoid_island:"绕岛修正",disengage:"脱离",evade:"规避鱼雷",navigation_blocked:"等待安全航路",manual_pause:"用户接管暂停"};
const routeLabels={unplanned:"未规划",departure:"离开出生点",transit:"驶向中央点",final_approach:"进入点位",station:"点内作战"};
const logViewState={follow:true,lastText:null,programmatic:false};

async function api(path,options={}){const response=await fetch(path,{headers:{"Content-Type":"application/json"},...options});const body=await response.json();if(!response.ok){const error=new Error(body.error||"请求失败");error.code=body.code||"";throw error;}return body;}

async function waitForElevatedPanel(timeoutMs=15000){const deadline=Date.now()+timeoutMs;while(Date.now()<deadline){await new Promise(resolve=>setTimeout(resolve,350));try{const config=await api("/api/config");if(config.control_elevated)return config;}catch(_error){/* old server is handing the port to its elevated replacement */}}throw new Error("管理员控制台启动超时，请允许 UAC 后重试");}

async function startRunRequest(payload){payload.ocr_device=$("#ocrDevice").value;try{return await api("/api/run/start",{method:"POST",body:JSON.stringify(payload)});}catch(error){if(error.code!=="elevation_required")throw error;toast("游戏使用管理员权限，正在切换控制台权限…");await api("/api/control/elevate",{method:"POST",body:"{}"});await waitForElevatedPanel();return api("/api/run/start",{method:"POST",body:JSON.stringify(payload)});}}
function number(value){return new Intl.NumberFormat("zh-CN").format(Number(value||0));}
function duration(seconds){const s=Math.max(0,Math.floor(Number(seconds)||0));return[Math.floor(s/3600),Math.floor(s%3600/60),s%60].map(v=>String(v).padStart(2,"0")).join(":");}
function fileSize(bytes){const value=Number(bytes||0);if(value<1024)return `${value} B`;if(value<1024*1024)return `${(value/1024).toFixed(1)} KB`;return `${(value/1024/1024).toFixed(1)} MB`;}
function toast(message,error=false){const el=$("#toast");el.textContent=message;el.className=`toast show${error?" error":""}`;clearTimeout(toast.timer);toast.timer=setTimeout(()=>el.className="toast",2600);}
function logIsAtBottom(element,tolerance=8){return element.scrollHeight-element.scrollTop-element.clientHeight<=tolerance;}
function initializeLogFollowing(){const output=$("#logOutput");output.addEventListener("scroll",()=>{if(logViewState.programmatic)return;logViewState.follow=logIsAtBottom(output);},{passive:true});logViewState.follow=logIsAtBottom(output);}
function collapsePauseCountdown(lines){const kind=(line)=>line.includes("强制暂停中：已暂停")?"forced":line.includes("暂停中：已暂停")?"temporary":"";const output=[];let index=-1;for(const line of lines){const k=kind(line);if(k&&index>=0&&kind(output[index])===k){output[index]=line;continue;}output.push(line);index=k?output.length-1:-1;}return output;}
function renderLiveLog(lines){const output=$("#logOutput"),text=collapsePauseCountdown(Array.isArray(lines)?lines:[]).join("\n")||"[SYSTEM] 暂无运行日志";if(text===logViewState.lastText)return;const previousTop=output.scrollTop,follow=logViewState.follow;logViewState.lastText=text;output.textContent=text;requestAnimationFrame(()=>{logViewState.programmatic=true;output.scrollTop=follow?output.scrollHeight:previousTop;requestAnimationFrame(()=>{logViewState.programmatic=false;logViewState.follow=follow||logIsAtBottom(output);});});}
function readSaved(key,fallback=""){if(key===customStorage.launcher&&state.config?.last_launcher_client)return state.config.last_launcher_client;try{return localStorage.getItem(key)||fallback;}catch{return fallback;}}
function escapeHtml(value){return String(value??"").replace(/[&<>"']/g,character=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[character]);}
function saveCustomShip(){const name=$("#customShipName").value,range=$("#customSecondaryRange").value;try{localStorage.setItem(customStorage.name,name);localStorage.setItem(customStorage.range,range);}catch{}clearTimeout(saveCustomShip.timer);saveCustomShip.timer=setTimeout(()=>api("/api/custom-ship",{method:"POST",body:JSON.stringify({custom_ship_name:name,custom_secondary_range:Number(range)})}).catch(()=>{}),300);}

async function saveCustomPreset(){try{const name=$("#customShipName").value.trim(),range=Number($("#customSecondaryRange").value);if(!name)throw new Error("请输入与港口完全一致的舰船名称");if(!Number.isFinite(range)||range<1||range>30)throw new Error("副炮射程必须在 1.0 到 30.0 km 之间");const result=await api("/api/custom-ship-presets",{method:"POST",body:JSON.stringify({custom_ship_name:name,custom_secondary_range:range,preset_id:state.activePresetId})});state.config.custom_ship_presets=result.presets||[];state.ship="custom";state.activePresetId=result.preset?.id||"";state.shipTab="presets";state.shipPage=null;state.userSelectedShip=true;saveCustomShip();try{localStorage.setItem(customStorage.selected,"custom");localStorage.setItem(customStorage.preset,state.activePresetId);localStorage.setItem(customStorage.tab,"presets");}catch{}renderConfig();toast(`已保存舰船预设：${name}`);}catch(error){toast(error.message,true);}}
async function deleteCustomPreset(presetId,presetName){if(!confirm(`删除舰船预设“${presetName}”？`))return;try{const result=await api("/api/custom-ship-presets/delete",{method:"POST",body:JSON.stringify({preset_id:presetId})});state.config.custom_ship_presets=result.presets||[];if(state.activePresetId===presetId){state.ship=Object.keys(state.config.ships)[0];state.activePresetId="";state.userSelectedShip=true;try{localStorage.setItem(customStorage.selected,state.ship);localStorage.removeItem(customStorage.preset);}catch{}}renderConfig();toast(`已删除舰船预设：${presetName}`);}catch(error){toast(error.message,true);}}

function renderConfig(){
  const launchers=state.config.launchers||{steam:{name:"Steam",available:false,detail:"启动时自动检索"},wgc:{name:"WG Game Center",available:false,detail:"启动时自动检索"}};
  $("#launcherGrid").innerHTML=Object.entries(launchers).map(([key,item])=>{const path=item.game_path||item.launcher_path||"",summary=key==="wgc"&&item.version?`${String(item.realm||"").toUpperCase()} · ${item.version} · 启动时自动同步`:(item.detail||path||"启动时自动检索");return `<button class="choice launcher-choice ${key===state.launcher?"selected":""}" data-launcher="${escapeHtml(key)}" title="${escapeHtml([item.detail,path].filter(Boolean).join(" · "))}"><strong>${escapeHtml(item.name||key)}</strong><small class="${item.available?"detected":"missing"}">${escapeHtml(key==="wgc"?summary:(path||summary))}</small></button>`;}).join("");
  $("#modeGrid").innerHTML=Object.entries(state.config.modes).map(([key,name])=>`<button class="choice ${key===state.mode?"selected":""}" data-mode="${key}"><strong>${labels[key]||name}</strong><small>${key==="cooperative"?"稳定循环":"高收益挑战"}</small></button>`).join("");
  const ships=Object.entries(state.config.ships),customPresets=Array.isArray(state.config.custom_ship_presets)?state.config.custom_ship_presets:[];$("#shipCount").textContent=`${ships.length+customPresets.length} 个预设`;
  const shipItems=[
    ...ships.map(([key,ship])=>`<button class="ship-choice ${key===state.ship?"selected":""}" data-ship="${escapeHtml(key)}"><span><b>${escapeHtml(ship.name)}</b><small>${escapeHtml(String(ship.nation||"").toUpperCase())} · ${escapeHtml(ship.type)}</small></span><em>${Number(ship.secondary_range).toFixed(1)} km 副炮</em></button>`),
    ...customPresets.map(preset=>`<div class="ship-preset-row"><button class="ship-choice custom ${state.ship==="custom"&&state.activePresetId===preset.id?"selected":""}" data-ship="custom" data-preset-id="${escapeHtml(preset.id)}"><span><b>${escapeHtml(preset.name)}</b><small>自定义预设 · 完整舰名 OCR</small></span><em>${Number(preset.secondary_range).toFixed(1)} km 副炮</em></button><button class="delete-preset-button" type="button" data-delete-preset="${escapeHtml(preset.id)}" data-preset-name="${escapeHtml(preset.name)}" aria-label="删除 ${escapeHtml(preset.name)}">×</button></div>`),
  ];
  const shipList=$("#shipList"),previousShipScroll=shipList.scrollTop;
  shipList.innerHTML=shipItems.join("");
  shipList.scrollTop=previousShipScroll;
  $("#shipPresetPanel").hidden=state.shipTab!=="presets";$("#customShipFields").hidden=state.shipTab!=="custom";
  document.querySelectorAll(".ship-selector-tab").forEach(button=>{const active=button.dataset.shipTab===state.shipTab;button.classList.toggle("active",active);button.setAttribute("aria-selected",String(active));button.disabled=state.running;button.onclick=()=>{if(state.running)return;state.shipTab=button.dataset.shipTab;if(state.shipTab==="custom"){state.ship="custom";state.activePresetId="";state.userSelectedShip=true;}else if(state.ship==="custom"&&!state.activePresetId){state.ship=Object.keys(state.config.ships)[0];}if(state.shipTab==="presets")state.shipPage=null;try{localStorage.setItem(customStorage.tab,state.shipTab);localStorage.setItem(customStorage.selected,state.ship);localStorage.setItem(customStorage.preset,state.activePresetId);}catch{}renderConfig();};});
  $("#launcherGrid").querySelectorAll("button").forEach(button=>{button.disabled=state.running;button.onclick=()=>{if(state.running)return;state.launcher=button.dataset.launcher;try{localStorage.setItem(customStorage.launcher,state.launcher);}catch{}renderConfig();};});
  $("#modeGrid").querySelectorAll("button").forEach(button=>{button.disabled=state.running;button.onclick=()=>{if(state.running)return;state.mode=button.dataset.mode;renderConfig();};});
  $("#shipList").querySelectorAll(".ship-choice").forEach(button=>{button.disabled=state.running;button.onclick=()=>{if(state.running)return;state.ship=button.dataset.ship;state.activePresetId=button.dataset.presetId||"";state.userSelectedShip=true;if(state.activePresetId){const preset=customPresets.find(item=>item.id===state.activePresetId);if(preset){$("#customShipName").value=preset.name;$("#customSecondaryRange").value=String(preset.secondary_range);saveCustomShip();}}try{localStorage.setItem(customStorage.selected,state.ship);localStorage.setItem(customStorage.preset,state.activePresetId);localStorage.setItem(customStorage.tab,"presets");}catch{}renderConfig();};});
  $("#shipList").querySelectorAll(".delete-preset-button").forEach(button=>button.onclick=event=>{event.stopPropagation();deleteCustomPreset(button.dataset.deletePreset,button.dataset.presetName);});
}
function renderCalibration(){const c=state.calibration||{valid:false,reason:"启动时自动检查"};const card=$("#calibrationCard");card.classList.toggle("ready",Boolean(c.valid));$("#calibrationTitle").textContent=c.valid?"系统就绪":"启动时自动检查";$("#calibrationMessage").textContent=c.valid?c.reason:"画面、港口和输入均由系统确认";$("#startBtn").disabled=state.terminating;}
function updateLimit(){const continuous=state.limitType==="continuous";const value=Math.max(1,Number($("#limitValue").value||1));$("#numberControl").classList.toggle("disabled",continuous);$("#limitValue").disabled=continuous;$("#minusBtn").disabled=continuous;$("#plusBtn").disabled=continuous;$("#limitUnit").textContent=state.limitType==="rounds"?"局":state.limitType==="duration"?"分钟":"";const quick=Boolean($("#quickBattle")?.checked);$("#limitHint").textContent=quick?(state.limitType==="rounds"?`快速完成 ${value} 局后停止；计局数，不统计收益或胜负`:"快速局计入计划进度，不统计收益或胜负"):continuous?"持续完整对局，直到手动安全停止":state.limitType==="rounds"?`完整结束 ${value} 局后返回港口并停止`:`达到 ${value} 分钟后完成当前局，再返回港口停止`;document.querySelectorAll(".limit-tab").forEach(button=>button.classList.toggle("active",button.dataset.limit===state.limitType));}
function windowMode(){try{const saved=localStorage.getItem("wows_window_mode");if(saved==="original"||saved==="max"||saved==="fixed1080")return saved;return (localStorage.getItem("wows_maximize_window")||"1")==="1"?"max":"original";}catch(error){return "max";}}
async function startRun(){try{const value=state.limitType==="continuous"?0:Number($("#limitValue").value);const payload={ship:state.ship,mode:state.mode,launcher_client:state.launcher,limit_type:state.limitType,limit_value:value,quick_battle:Boolean($("#quickBattle")?.checked),window_mode:windowMode(),maximize_window:windowMode()==="max",close_game_when_done:Boolean($("#closeGameWhenDone")?.checked),shutdown_when_done:Boolean($("#shutdownWhenDone")?.checked)};if(state.ship==="custom"){const presets=Array.isArray(state.config.custom_ship_presets)?state.config.custom_ship_presets:[],preset=state.activePresetId?presets.find(item=>item.id===state.activePresetId):null,name=preset?preset.name:$("#customShipName").value.trim(),range=Number(preset?preset.secondary_range:$("#customSecondaryRange").value);if(state.activePresetId&&!preset)throw new Error("所选舰船预设已失效，请重新选择");if(!name)throw new Error("请输入与港口完全一致的舰船名称");if(!Number.isFinite(range)||range<1||range>30)throw new Error("副炮射程必须在 1.0 到 30.0 km 之间");if(preset)payload.custom_ship_preset_id=preset.id;else saveCustomShip();payload.custom_ship_name=name;payload.custom_secondary_range=range;}const result=await startRunRequest(payload);state.runId=result.run_id;state.startedAt=Date.now()/1000;toast("自动战斗已启动");await pollStatus();await loadDashboard();}catch(error){toast(error.message,true);}}
async function stopRun(){try{const wasRunning=state.running,result=await api("/api/run/stop",{method:"POST",body:"{}"});if(!result.ok)throw new Error("当前没有可终止的任务");state.resumeCandidate=null;state.terminating=wasRunning;renderPrimaryAction();toast(wasRunning?"正在安全终止；结束后可开始新任务":"原任务已终止；现在可开始新任务");await pollStatus();await loadDashboard();}catch(error){toast(error.message,true);}}
async function exitProject(){
 const button=$("#exitProject");
 if(!confirm("将停止当前任务、退出控制台并释放端口 8899。确定终止项目吗？"))return;
 if(button){button.disabled=true;button.textContent="正在退出…";}
 try{await api("/api/control/exit",{method:"POST",body:"{}"});}catch(error){}
 if($("#progressMessage"))$("#progressMessage").textContent="控制台已退出，端口已释放；可以关闭此页面。";
 document.body.classList.add("app-exited");
 toast("控制台已退出，端口已释放；可以关闭此页面");
 setTimeout(()=>{try{window.close()}catch(error){}},300);
}
async function pauseAutomation(){try{const result=await api("/api/run/pause",{method:"POST",body:"{}"});if(!result.ok)throw new Error("当前没有运行中的任务");state.paused=true;toast("已暂停下发新指令，舰船保持原状态");await pollStatus();}catch(error){toast(error.message,true);}}
async function resumeAutomation(){try{const result=await api("/api/run/resume",{method:"POST",body:"{}"});if(!result.ok)throw new Error("当前没有运行中的任务");state.paused=false;toast("正在识别当前状态并继续原操作");await pollStatus();}catch(error){toast(error.message,true);}}
async function resumeFinishedRun(runId){try{const result=await api("/api/run/resume-finished",{method:"POST",body:JSON.stringify({run_id:runId})});state.runId=result.run_id;state.startedAt=Date.now()/1000;toast("正在从原任务进度接续");await pollStatus();await loadDashboard();}catch(error){toast(error.message,true);}}
async function loadScreenshotUsage(){try{const data=await api("/api/screenshots");$("#screenshotUsage").textContent=`${Number(data.count||0)} 张 · ${fileSize(data.bytes)}`;$("#clearScreenshotsBtn").disabled=state.running;}catch{$("#screenshotUsage").textContent="截图状态不可用";}}
async function clearScreenshots(){if(!confirm("清理项目内自动生成的诊断截图？训练素材和历史统计不会删除。"))return;try{const data=await api("/api/screenshots/clear",{method:"POST",body:"{}"});toast(`已清理 ${Number(data.removed||0)} 张截图，释放 ${fileSize(data.bytes)}`);await loadScreenshotUsage();}catch(error){toast(error.message,true);}}
async function primaryAction(){if(state.terminating)return;if(state.running)return state.paused?resumeAutomation():pauseAutomation();if(state.resumeCandidate)return resumeFinishedRun(state.resumeCandidate.run_id);return startRun();}
function renderPrimaryAction(){const button=$("#startBtn"),label=button.querySelector("span"),icon=button.querySelector("b"),needsResume=Boolean(!state.running&&state.resumeCandidate);label.textContent=state.terminating?"正在终止":state.running?(state.paused?"继续":"暂停"):needsResume?"继续":"开始自动战斗";icon.textContent=state.terminating?"■":state.running?(state.paused?"▶":"Ⅱ"):needsResume?"▶":"→";button.disabled=state.terminating;button.classList.toggle("paused",state.paused||needsResume);if($("#quickBattle"))$("#quickBattle").disabled=state.running;if($("#closeGameWhenDone"))$("#closeGameWhenDone").disabled=state.running;if($("#shutdownWhenDone"))$("#shutdownWhenDone").disabled=state.running;}

const observePreparation=createPreparationTracker();
function showPreparation(prep, offline=false){
  const chip=$("#systemChip"), report=$("#prepReport");
  if(!report){if(prep)$("#systemStatus").textContent=prep.quiet?"准备中 · 等待回报":`准备中 · ${prep.step}`;return;}
  if(!report){if(prep)$("#systemStatus").textContent=prep.quiet?"准备中 · 等待回报":`准备中 · ${prep.step}`;return;}
  chip.classList.toggle("preparing",Boolean(prep && !prep.quiet));
  chip.classList.toggle("no-report",Boolean(offline || prep?.quiet));
  report.hidden=!prep && !offline;
  report.classList.toggle("quiet",Boolean(offline || prep?.quiet));
  const detail=offline?"控制台连接中断，日志保留在最后一次回报":prep?.detail||"";
  if($("#prepDetail").textContent!==detail)$("#prepDetail").textContent=detail;
  $("#prepAge").textContent=prep?(prep.age<1?"刚收到回报":`${prep.age} 秒无新回报`):"";
  if(prep)$("#systemStatus").textContent=prep.quiet?"准备中 · 等待回报":`准备中 · ${prep.step}`;
}
async function pollStatus(){
  if(state.exited||pollStatus.busy)return;
  pollStatus.busy=true;
  const controller=new AbortController(), timeout=setTimeout(()=>controller.abort(),7000);
  try{
    const data=await api("/api/status",{signal:controller.signal}),wasRunning=state.running;state.running=data.running;state.paused=Boolean(data.paused_by_user||data.manual_intervention_latched||data.manual_intervention_active||data.movement_mode==="manual_pause");state.terminating=Boolean(data.terminating);state.resumeCandidate=data.resume_candidate||null;state.runId=data.run_id||state.runId;state.startedAt=data.started_at||state.startedAt;state.completed=Number(data.completed_rounds||0);state.current=Number(data.current_round||0);state.rewardsStatus=data.rewards_status||"pending";state.rewardsRound=Number(data.rewards_round||0);const reportedShip=data.ship;if(!state.userSelectedShip&&reportedShip&&(reportedShip==="custom"||state.config?.ships[reportedShip])&&reportedShip!==state.ship){state.ship=reportedShip;}if(wasRunning!==state.running)renderConfig();renderPrimaryAction();
    $("#systemStatus").textContent=statusLabels[data.state]||data.state||"待机";$("#systemChip").classList.toggle("live",data.running);$("#liveBadge").textContent=data.running?"LIVE":"OFFLINE";$("#liveBadge").classList.toggle("live",data.running);
    if(data.running&&!state.paused&&["preparing","recovering","battle"].includes(data.state)){
      const phaseLabels={loading:"加载中",preparing:"准备阶段 · 尚未开战",active:"正式战斗",unknown:"等待确认战斗阶段"};
      if(data.battle_phase)$("#systemStatus").textContent=phaseLabels[data.battle_phase]||statusLabels[data.state];
    }
    if(state.paused)$("#systemStatus").textContent="已暂停";
    if(state.terminating)$("#systemStatus").textContent="正在终止";
    showPreparation(observePreparation(data));
    if(data.calibration)state.calibration=data.calibration;renderCalibration();$("#stopBtn").disabled=(!data.running&&!state.resumeCandidate)||state.terminating;$("#progressMessage").textContent=state.resumeCandidate?`上一组已完成 ${state.resumeCandidate.completed_rounds} 局；点击继续接续，或先终止再开始新任务`:data.message||"等待任务启动";$("#runId").textContent=data.run_id?`#${data.run_id}`:"—";
    const ship=data.ship_display_name||state.config?.ships[data.ship]?.name||data.ship||"—";$("#activeSetup").textContent=`${ship} · ${labels[data.mode]||data.mode||"—"}`;
    const elapsed=data.elapsed_seconds!=null?Number(data.elapsed_seconds):(state.startedAt?Date.now()/1000-state.startedAt:0);$("#elapsedTime").textContent=duration(elapsed);
    const max=Number(data.max_rounds||0),durationLimit=Number(data.duration_minutes||0)*60;const progress=max?Math.min(100,state.completed/max*100):durationLimit?Math.min(100,elapsed/durationLimit*100):0;
    $("#roundDisplay").textContent=max?`${state.completed} / ${max} 局`:`${state.completed} 局完成`;$("#progressPercent").textContent=`${Math.round(progress)}%`;$("#progressBar").style.width=`${progress}%`;
    $("#movementMode").textContent=movementLabels[data.movement_mode]||data.movement_mode||"等待任务";$("#movementReason").textContent=data.movement_reason||"配置预设后即可开始";
    const routeProgress=Math.max(0,Math.min(100,Number(data.route_progress||0)*100));$("#routePhase").textContent=(routeLabels[data.route_phase]||data.route_phase||"未规划")+(data.inside_capture_point&&data.capture_zone_label?` · ${data.capture_zone_label}点内`:"");$("#routeProgress").textContent=`${Math.round(routeProgress)}%`;renderMinimapTelemetry(data);
    $("#captureDistance").textContent=data.capture_point_distance_km==null?"—":`${Number(data.capture_point_distance_km).toFixed(1)} km`;
    const source=data.distance_source==="ocr"?"OCR":data.distance_source==="minimap_grid"?"小地图":"";$("#targetDistance").textContent=data.target_distance_km==null?"—":`${Number(data.target_distance_km).toFixed(1)} km${source?` · ${source}`:""}`;
    const provider=data.ocr_provider==="CUDAExecutionProvider"?"GPU":data.ocr_provider==="CPUExecutionProvider"?"CPU":data.ocr_provider||"—";$("#visionStatus").textContent=`${provider} · ${data.frame_status||"—"}`;const ocrActive=data.running&&["GPU","CPU"].includes(provider);$("#ocrRuntimeStatus").textContent=`OCR ${ocrActive?provider:data.running?"启动中":"待机"}`;$("#ocrRuntimeStatus").classList.toggle("active",ocrActive);$("#ocrRuntimeStatus").classList.toggle("pending",Boolean(data.running&&!ocrActive));$("#feedbackStatus").textContent=data.movement_verified?"位移已确认":data.safety_state==="tripped"?"安全熔断":"等待反馈";$("#roundState").textContent=data.stop_after_current?"本局结束后停止":data.state==="battle"?`第 ${state.current} 局进行中`:statusLabels[data.state]||"未开始";
    $("#autopilotStatus").textContent=data.autopilot_enabled?(data.autopilot_confirmed?"已确认 · 原生航线":"等待左下角启用确认"):"未开启 · 小地图接管";
    const rudderLabels={autopilot:"原生自动舵",A:"A 左舵",D:"D 右舵",left:"左舵",right:"右舵",Q:"Q 左舵",E:"E 右舵"};$("#rudderStatus").textContent=rudderLabels[data.rudder_indicator]||"中舵";
    const island=data.island_distance==null?"山体安全":`前方山体 ${Number(data.island_distance).toFixed(2)}`,enemyCount=Number(data.minimap_enemy_count||0);$("#mapSituation").textContent=`敌舰 ${enemyCount} · ${island}`;
    const navLabels={native_autopilot:"原生自动航线",minimap_capture_zone:"点位远端",minimap_capture_zone_fallback:"点位远端接管",minimap_center:"地图中央",minimap_forward_push:"穿过中央向前推进",minimap_island_waypoint:"绕岛航点",minimap_route_blocked:"等待安全航路"};$("#navigationStatus").textContent=navLabels[data.navigation_source]||data.navigation_source||"等待小地图";
    const dead=data.health_percent!=null&&Number(data.health_percent)<=0;const hp=data.health_percent==null?"生命 —":dead?"死亡":`生命 ${Number(data.health_percent).toFixed(0)}%`;const hazards=dead?[]:[data.on_fire?"着火":"",data.flooding?"进水":""].filter(Boolean);$("#shipStatus").textContent=dead?"死亡":`${hp}${hazards.length?` · ${hazards.join("/")}`:" · 正常"}`;$("#speedStatus").textContent=data.speed_knots==null?"—":`${Number(data.speed_knots).toFixed(1)} kt`;
    const headingVector=normalizedVector(data.minimap_heading);$("#headingStatus").textContent=headingVector?`${Math.round((Math.atan2(headingVector[1],headingVector[0])*180/Math.PI+450)%360)}°`:"—";const otherReady=data.other_consumables_ready??data.heal_ready;$("#consumableStatus").textContent=`R ${data.damage_control_ready?"可用":"冷却"} · 其他 ${otherReady?"可用":"冷却"}`;
    renderLiveLog(data.log);
  }catch(error){showPreparation(null,true);$("#systemStatus").textContent="连接中断";$("#systemChip").classList.remove("live");$("#liveBadge").textContent="OFFLINE";$("#liveBadge").classList.remove("live");}
  finally{clearTimeout(timeout);pollStatus.busy=false;}
}
function renderTaskTotals(run){
  $("#creditsTotal").textContent=number(run?.credits);
  $("#shipXpTotal").textContent=number(run?.ship_xp);
  $("#freeXpTotal").textContent=number(run?.free_xp);
  $("#taskDuration").textContent=duration(run?.duration_seconds);
  const badge=$("#taskBadge");
  badge.textContent=run?(statusLabels[run.status]||run.status):"暂无任务";
  badge.className=`task-badge ${run?.status||"idle"}`;
  $("#taskNote").textContent=run
    ? Boolean(Number(run.quick_battle))
      ? `${state.config?.ships[run.ship]?.name||run.ship} · ${labels[run.mode]||run.mode}；快速战斗，局数正常记录，收益与胜负不统计。`
      : state.runId===run.id&&state.rewardsStatus==="unrecognized"
      ? `第 ${state.rewardsRound||state.completed} 局结算已确认，但数字未可靠识别；本次未写入错误资源，已保留诊断截图。`
      : `${state.config?.ships[run.ship]?.name||run.ship} · ${labels[run.mode]||run.mode}；本组完成后保留，开始新任务时归零。`
    : "开始任务后从零累计，完成后保留；下一次开始时自动重置。";
}
function renderTaskHistory(current,runs){
  const allRuns=Array.isArray(runs)?runs:[];
  const previous=state.running&&current?allRuns.filter(item=>item.id!==current.id):allRuns;
  const entries=previous.slice(0,4),status={completed:"完成",stopped:"已停止",failed:"异常",running:"进行中"};
  $("#historySummary").textContent=entries.length?`最近 ${entries.length} 组`:"暂无历史任务";
  $("#taskHistory").replaceChildren(...(entries.length?entries.map(item=>{
    const row=document.createElement("article"),ship=state.config?.ships[item.ship]?.name||item.ship||"未知舰船";
    const started=Number(item.started_at||0)?new Date(Number(item.started_at)*1000).toLocaleDateString("zh-CN",{month:"2-digit",day:"2-digit"}):"—";
    const rounds=Number(item.completed_rounds||0),wins=Number(item.victories||0),losses=Number(item.defeats||0),quick=Boolean(Number(item.quick_battle)),spent=duration(item.duration_seconds);
    const credits=number(item.credits),shipXp=number(item.ship_xp),freeXp=number(item.free_xp);
    row.className=`history-row task ${item.status||"unknown"}`;
    row.innerHTML=`<div><strong>${escapeHtml(ship)} · ${escapeHtml(labels[item.mode]||item.mode||"—")}</strong><small>${started} · ${rounds} 局 · 用时 ${spent}${quick?" · 快速战斗":` · 胜 ${wins} / 负 ${losses}`}</small>${quick?'<small class="history-quick-note">快速战斗 · 收益未统计</small>':`<small class="history-rewards" aria-label="本组收益：银币 ${credits}，舰船经验 ${shipXp}，全局经验 ${freeXp}"><span class="history-credit">银币 <i>${credits}</i></span><span class="history-ship-xp">舰船经验 <i>${shipXp}</i></span><span class="history-free-xp">全局经验 <i>${freeXp}</i></span></small>`}${item.status==="failed"&&item.last_error?`<small class="history-error">异常原因：${escapeHtml(item.last_error)}</small>`:""}</div><b>${status[item.status]||"已记录"}</b>`;
    return row;
  }):[Object.assign(document.createElement("p"),{className:"history-empty",textContent:"完成过的自动作战任务会显示在这里。"})]));
}
async function loadDashboard(){const data=await api("/api/dashboard");const runs=data.runs||[];const current=(state.runId&&runs.find(run=>run.id===state.runId))||runs[0]||null;renderTaskTotals(current);renderTaskHistory(current,runs);}
async function init(){state.config=await api("/api/config");state.calibration=state.config.calibration;const availableLaunchers=state.config.launchers||{},savedLauncher=readSaved(customStorage.launcher,"steam");state.launcher=Object.hasOwn(availableLaunchers,savedLauncher)?savedLauncher:"steam";const savedShip=readSaved(customStorage.selected),savedPresetId=readSaved(customStorage.preset),customPresets=Array.isArray(state.config.custom_ship_presets)?state.config.custom_ship_presets:[],savedPreset=customPresets.find(item=>item.id===savedPresetId);if(savedShip==="custom"||state.config.ships[savedShip])state.ship=savedShip;if(state.ship!=="custom"&&!state.config.ships[state.ship])state.ship=Object.keys(state.config.ships)[0];state.activePresetId=state.ship==="custom"&&savedPreset?savedPreset.id:"";state.shipTab=readSaved(customStorage.tab,state.ship==="custom"&&!savedPreset?"custom":"presets");if(!["presets","custom"].includes(state.shipTab))state.shipTab="presets";const savedCustom=savedPreset||state.config.custom_ship||{};$("#customShipName").value=savedPreset?savedPreset.name:readSaved(customStorage.name,savedCustom.name||"");$("#customSecondaryRange").value=savedPreset?String(savedPreset.secondary_range):readSaved(customStorage.range,String(savedCustom.secondary_range||10));$("#customShipName").oninput=saveCustomShip;$("#customSecondaryRange").oninput=saveCustomShip;initializeLogFollowing();renderConfig();renderCalibration();updateLimit();renderPrimaryAction();await pollStatus();await loadDashboard();await loadScreenshotUsage();$("#startBtn").onclick=(event)=>{if(!event.detail)return;primaryAction();};
$("#stopBtn").onclick=(event)=>{if(!event.detail)return;stopRun();};$("#exitProject").onclick=exitProject;$("#clearScreenshotsBtn").onclick=clearScreenshots;$("#saveCustomPresetBtn").onclick=saveCustomPreset;$("#limitValue").oninput=updateLimit;$("#quickBattle").onchange=updateLimit;$("#minusBtn").onclick=()=>{$("#limitValue").stepDown();updateLimit();};$("#plusBtn").onclick=()=>{$("#limitValue").stepUp();updateLimit();};document.querySelectorAll(".limit-tab").forEach(button=>button.onclick=()=>{state.limitType=button.dataset.limit;$("#limitValue").max=state.limitType==="rounds"?100:1440;updateLimit();});setInterval(pollStatus,1000);setInterval(loadDashboard,5000);setInterval(loadScreenshotUsage,10000);setInterval(()=>$("#clock").textContent=new Date().toLocaleTimeString("zh-CN",{hour12:false}),1000);}
const savedOcrDevice=readSaved("wows_ocr_device","nvidia");
$("#ocrDevice").value=["cpu","nvidia"].includes(savedOcrDevice)?savedOcrDevice:"nvidia";
function renderOcrDevice(){document.querySelectorAll("[data-ocr-device]").forEach(button=>button.setAttribute("aria-pressed",String(button.dataset.ocrDevice===$("#ocrDevice").value)));}
document.querySelectorAll("[data-ocr-device]").forEach(button=>button.onclick=()=>{$("#ocrDevice").value=button.dataset.ocrDevice;try{localStorage.setItem("wows_ocr_device",$("#ocrDevice").value);}catch{}renderOcrDevice();toast("OCR 设备已保存，下次启动任务生效");});
renderOcrDevice();
init().catch(error=>toast(error.message,true));

/* 左上角徽标：只有本机运行了多账号插件时才响应点击，其他安装点击无反应。 */
(function(){
  const brand=document.getElementById("brandMonogram");
  if(!brand)return;
  const endpoint="http://127.0.0.1:8901/api/health";
  const page="http://127.0.0.1:8901/";
  let available=false;
  function timeoutSignal(ms){
    if(typeof AbortSignal!=="undefined"&&typeof AbortSignal.timeout==="function")return AbortSignal.timeout(ms);
    const controller=new AbortController();
    setTimeout(()=>controller.abort(),ms);
    return controller.signal;
  }
  async function probe(){
    try{
      const response=await fetch(endpoint,{cache:"no-store",signal:timeoutSignal(900)});
      if(!response.ok)throw new Error("extension unavailable");
      const data=await response.json();
      if(!data||data.ok!==true)throw new Error("extension disabled");
      available=true;
      brand.style.cursor="pointer";
      brand.title="打开多账号插件（本地扩展）";
    }catch(error){
      available=false;
      brand.style.cursor="";
      brand.title="";
    }
  }
  function open(event){
    if(!available)return;
    if(event&&event.type==="keydown"&&event.key!=="Enter"&&event.key!==" ")return;
    if(event)event.preventDefault();
    window.open(page,"local-accounts");
  }
  brand.addEventListener("click",open);
  brand.addEventListener("keydown",open);
  probe();
  setInterval(probe,15000);
})();

/* 日志浮窗：桌面置顶窗口（浅金风格，可拖动/缩放/调透明度） */
(function(){
  const open=document.getElementById("floatLogBtn");
  if(!open)return;
  open.onclick=()=>{api("/api/log-overlay",{method:"POST",body:"{}"})
    .then(()=>toast("日志浮窗已打开：置顶、可拖动、可调透明度"))
    .catch(error=>toast(error.message||"打开日志浮窗失败",true));};
})();;;;;

/* AI 接管：默认只显示小按钮，点开只有观察/操作两个选择 */
(function(){
  const chip=document.getElementById("aiChip"),pop=document.getElementById("aiPopover");
  if(!chip||!pop)return;
  const panel=document.getElementById("aiPanel"),close=document.getElementById("aiClose");
  const observe=document.getElementById("aiObserve"),operate=document.getElementById("aiOperate");
  const apiUrl=document.getElementById("aiApiUrl"),apiKey=document.getElementById("aiApiKey");
  const models=document.getElementById("aiModels");
  const perception=document.getElementById("aiPerception");
  const installLocal=document.getElementById("aiInstallLocal");
  const localStatus=document.getElementById("aiLocalStatus");
  const localLog=document.getElementById("aiLocalLog");
  const exportDataset=document.getElementById("aiExportDataset");
  const datasetStatus=document.getElementById("aiDatasetStatus");
  let timer=null;
  function openPanel(open){
    pop.hidden=!open;chip.setAttribute("aria-expanded",String(open));
    if(open){refresh();timer=setInterval(refresh,2000);}
    else{clearInterval(timer);timer=null;}
  }
  async function refresh(){
    try{
      const data=await api("/api/ai/status"),ai=data.ai?.ai||data.ai||{},cfg=data.configured||{},op=data.operator||{};
      observe.checked=!!cfg.observe;operate.checked=!!cfg.operate;
      if(document.activeElement!==apiUrl)apiUrl.value=cfg.api_url||"";
      if(document.activeElement!==models)models.value=(cfg.models||[])[0]||"";
      perception.value=cfg.perception||"ocr";
      apiKey.placeholder=cfg.api_key_set?"已保存（留空不修改）":"输入 API Key";
      const local=data.local_model||{};
      localStatus.textContent="本地视觉模型："+
        (local.phase==="pull"?"下载中…":local.phase==="install"?"安装中…":
         local.running?"运行中":local.installed?"已安装":"未安装")+
        (local.detail?` · ${local.detail}`:"");
      if(local.log_tail){localLog.hidden=false;localLog.textContent=local.log_tail;}
      else{localLog.hidden=true;localLog.textContent="";}
      const ds=data.dataset||{};
      datasetStatus.textContent=`训练数据：${ds.turns||0} 轮 / ${ds.shots||0} 张图 / 数据集 ${ds.dataset||0} 条`;
      document.getElementById("aiConn").textContent=data.connected?"已连接":"未连接";
      document.getElementById("aiEndpoint").textContent=data.endpoint||"—";
      document.getElementById("aiHeartbeat").textContent=ai.heartbeat_age!=null?ai.heartbeat_age+" s":"—";
      document.getElementById("aiLastTool").textContent=ai.last_tool||"—";
      document.getElementById("aiFault").textContent=ai.fault||data.error||"";
      document.getElementById("aiNote").textContent=operate.checked
        ?"AI 操作中：状态与血量由模型看截图判断，不再使用 OCR；原驾驶逻辑已停用，随时可关闭。"
        :"默认关闭；开启「AI 操作」会自动启动内置 AI；接管后不再使用 OCR。";
      document.getElementById("aiOperator").textContent="内置 AI："+
        (op.running?`运行中 · ${op.model||"模型"}`:"未运行");
      const log=document.getElementById("aiOperatorLog");
      if(op.log_tail){log.hidden=false;log.textContent=op.log_tail;}
      else{log.hidden=true;log.textContent="";}
    }catch(error){document.getElementById("aiConn").textContent="未连接";}
  }
  async function setMode(body){
    try{
      const data=await api("/api/ai/mode",{method:"POST",body:JSON.stringify(body)});
      observe.checked=!!data.configured?.observe;operate.checked=!!data.configured?.operate;
      await refresh();
      toast(operate.checked?"AI 操作已开启：原驾驶逻辑停用":"AI 已关闭：原驾驶逻辑恢复");
    }catch(error){toast(error.message||"AI 模式切换失败",true);refresh();}
  }
  document.getElementById("aiCheck").onclick=async()=>{
    const out=document.getElementById("aiCheckResult"),btn=document.getElementById("aiCheck");
    out.textContent="检查中…";btn.disabled=true;
    try{
      const body={api_url:apiUrl.value.trim(),models:models.value,
                  perception:perception.value};
      if(apiKey.value.trim())body.api_key=apiKey.value.trim();
      await api("/api/ai/config",{method:"POST",body:JSON.stringify(body)});
      const data=await api("/api/ai/check",{method:"POST",body:"{}"});
      const activeModels=(data.configured_models&&data.configured_models.length)
        ?data.configured_models:((data.models||[]).slice(0,1));
      out.textContent=data.ok
        ?`连通正常 · ${data.latency_ms} ms · ${data.via==="chat"?"对话接口验证":"模型 "+activeModels.join(", ")}${data.note?" · "+data.note:""}`
        :`连接失败：${data.error||"未知错误"}`;
      if(data.ok&&!(models.value||"").trim()&&(data.models||[]).length)models.value=data.models[0];
      await refresh();
    }catch(error){out.textContent="连接失败："+(error.message||"未知错误");}
    finally{btn.disabled=false;}
  };
  perception.onchange=async()=>{
    try{
      await api("/api/ai/config",{method:"POST",body:JSON.stringify({
        api_url:apiUrl.value.trim(),models:models.value,
        perception:perception.value})});
      toast(perception.value==="vision"?"感知方式：视觉模型":"感知方式：OCR");
    }catch(error){toast(error.message||"保存感知方式失败",true);}
  };
  exportDataset.onclick=async()=>{
    exportDataset.disabled=true;exportDataset.textContent="导出中…";
    try{
      const data=await api("/api/ai/dataset/export",{method:"POST",body:"{}"});
      toast(data.ok?`已导出 ${data.count} 条训练样本（仅本机）`:`导出失败：${data.error||data.log||"未知错误"}`,!data.ok);
      await refresh();
    }catch(error){toast(error.message||"导出失败",true);}
    finally{exportDataset.disabled=false;exportDataset.textContent="导出训练数据（仅本机）";}
  };
  installLocal.onclick=async()=>{
    installLocal.disabled=true;installLocal.textContent="安装中…";
    try{
      await api("/api/ai/local-model/install",{method:"POST",body:"{}"});
      toast("已开始安装本地视觉模型（约 5GB），进度见下方");
      await refresh();
    }catch(error){toast(error.message||"启动安装失败",true);}
    finally{installLocal.disabled=false;installLocal.textContent="一键安装本地视觉模型（约 5GB）";}
  };
  document.getElementById("aiVisionTest").onclick=async()=>{
    const out=document.getElementById("aiVisionResult"),btn=document.getElementById("aiVisionTest");
    out.hidden=false;btn.disabled=true;
    out.textContent="测试中（视觉 + 决策，最长约 4 分钟）…";
    try{
      const data=await api("/api/ai/vision-test",{method:"POST",body:"{}"});
      const v=data.vision||{},d=data.decision||{};
      if(data.ok){
        out.textContent=`✓ 视觉测试通过 · ${data.model||""} · ${(v.latency_ms??0)+(d.latency_ms??0)} ms`;
      }else{
        const failed=[];
        if(!v.ok)failed.push("画面识别失败");
        if(!d.ok)failed.push("动作决策失败");
        out.textContent=`✗ 视觉测试未通过（${failed.join("、")||"未知原因"}）`;
      }
    }catch(error){out.textContent="✗ 测试失败："+(error.message||"未知错误");}
    finally{btn.disabled=false;}
  };
  chip.onclick=()=>openPanel(pop.hidden);
  close.onclick=()=>openPanel(false);
  document.addEventListener("click",event=>{
    if(!pop.hidden&&!panel.contains(event.target))openPanel(false);
  });
  observe.onchange=()=>{
    if(operate.checked&&!observe.checked){observe.checked=true;return;}
    setMode({observe:observe.checked,operate:operate.checked});
  };
  operate.onchange=()=>{
    if(operate.checked&&!confirm("开启 AI 操作后，原有自动驾驶/瞄准/开火逻辑将停用，全部由 AI 通过工具控制。确认开启？")){operate.checked=false;return;}
    setMode({observe:operate.checked?true:observe.checked,operate:operate.checked});
  };
})();


/* 窗口最大化选项（默认最大化；单一入口在「当前状态」标题栏）
   分段按钮读写 localStorage，开始任务时随 payload 传给主进程。 */
(function(){
  const buttons=Array.from(document.querySelectorAll("[data-window-mode]"));
  if(!buttons.length)return;
  const apply=(value)=>{
    buttons.forEach((button)=>button.setAttribute("aria-pressed",
      String(button.dataset.windowMode===value)));
    try{
      localStorage.setItem("wows_window_mode",value);
      localStorage.setItem("wows_maximize_window",value==="max"?"1":"0");
    }catch(error){}
  };
  apply(windowMode());
  buttons.forEach((button)=>{button.onclick=()=>apply(button.dataset.windowMode);});
})();
