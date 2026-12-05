/* One observation drives the masthead and the live log. Polls are not runner heartbeats. */
function createPreparationTracker() {
  const labels = {starting:"启动任务", launching_game:"启动客户端", entering_game:"等待港口",
    preparing:"准备战斗", requeueing:"准备下一局"};
  let runId, lastTail, lastReport = 0, previousStep;
  return (s, now = Date.now() / 1000) => {
    const phase = s.battle_phase;
    const step = labels[s.state] || (s.state === "battle" &&
      ({loading:"载入战场", preparing:"等待开战"})[phase]);
    if (!step || !s.running || s.terminating || s.paused_by_user ||
        s.manual_intervention_latched || s.manual_intervention_active) {
      runId = previousStep = undefined;
      return null;
    }
    const line = Array.isArray(s.log) ? s.log[s.log.length - 1] : undefined;
    const stamp = Math.max(0, ...[s.updated_at, s.log_updated_at].map(Number)
      .filter(t => Number.isFinite(t) && t > 0 && t >= (s.started_at || 0) && t <= now + 5));
    const key = s.state + "/" + step + "/" + (s.message || "");
    if (s.run_id !== runId || previousStep === undefined) lastReport = stamp || now;
    else if (line !== lastTail || key !== previousStep) lastReport = now;
    else if (stamp) lastReport = Math.max(lastReport, stamp);
    runId = s.run_id;
    lastTail = line;
    previousStep = key;
    const age = Math.max(0, Math.floor(now - lastReport));
    return {step, detail:s.message || step, age, quiet:age >= 30};
  };
}
if (typeof module !== "undefined" && module.exports) module.exports = {createPreparationTracker};
