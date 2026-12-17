/* Header chip: repair the World of Warships in-game CEF browser. */
(function () {
  var chip = document.getElementById("browserFixChip");
  var popover = document.getElementById("browserFixPopover");
  var closeButton = document.getElementById("browserFixClose");
  var runButton = document.getElementById("browserFixRun");
  var note = document.getElementById("browserFixNote");
  var detail = document.getElementById("browserFixDetail");
  if (!chip || !popover || !runButton || !note) return;
  var busy = false;

  function setOpen(open) {
    popover.hidden = !open;
    chip.setAttribute("aria-expanded", String(open));
  }

  function showDetail(data) {
    if (!detail) return;
    var lines = [];
    if (data.actions && data.actions.length) lines.push("已执行：" + data.actions.join(", "));
    if (data.diagnose) {
      var d = data.diagnose;
      lines.push("游戏配置目录：" + (d.profile || "未找到"));
      lines.push("系统代理：" + (d.system_proxy_enabled ? d.system_proxy : "未启用"));
      lines.push("直连军械库：" + (d.direct_armory ? "成功" : "失败"));
      lines.push("直连静态资源：" + (d.direct_wgcdn ? "成功" : "失败"));
      lines.push("Clash 配置：" + ((d.clash_configs && d.clash_configs.length) ? d.clash_configs.join("; ") : "未检测到"));
      lines.push("CEF 失败日志：" + (d.cef_failures ? "有" : "无"));
    }
    detail.textContent = lines.join("\n");
    detail.hidden = !lines.length;
  }

  function runFix() {
    if (busy) return;
    busy = true;
    runButton.disabled = true;
    runButton.textContent = "修复中…";
    note.textContent = "正在检查并修复游戏内置浏览器…";
    fetch("/api/ingame-browser/fix", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}"
    })
      .then(function (response) { return response.json(); })
      .then(function (data) {
        if (data && data.ok) {
          note.textContent = data.summary || (data.repaired ? "已完成修复" : "未发现需要修复的问题");
          showDetail(data);
        } else {
          note.textContent = "修复失败：" + ((data && data.error) || "未知错误");
          showDetail(data || {});
        }
      })
      .catch(function (error) {
        note.textContent = "修复失败：" + (error.message || error);
      })
      .finally(function () {
        busy = false;
        runButton.disabled = false;
        runButton.textContent = "重新修复";
      });
  }

  chip.addEventListener("click", function (event) {
    event.stopPropagation();
    if (popover.hidden) {
      setOpen(true);
      runFix();
    } else {
      setOpen(false);
    }
  });
  if (closeButton) {
    closeButton.addEventListener("click", function () { setOpen(false); });
  }
  runButton.addEventListener("click", runFix);
  document.addEventListener("click", function (event) {
    if (!popover.hidden && !popover.contains(event.target) && event.target !== chip) {
      setOpen(false);
    }
  });
})();
