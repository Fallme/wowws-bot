/* Update chip: reads /api/update, shows repo version and active stats. */
(function () {
  var chip = document.getElementById("updateChip");
  var popover = document.getElementById("updatePopover");
  var closeButton = document.getElementById("updateClose");
  var checkButton = document.getElementById("updateCheck");
  var link = document.getElementById("updateLink");
  var autoPull = document.getElementById("updateAutoPull");
  var applyButton = document.getElementById("updateApply");
  var submitReport = document.getElementById("submitReport");
  if (!chip || !popover || !checkButton || !link) return;

  function text(id, value) {
    var node = document.getElementById(id);
    if (node) node.textContent = value;
  }

  function formatDate(value) {
    if (!value) return "";
    var date = new Date(value);
    if (isNaN(date.getTime())) return value;
    return date.toLocaleString("zh-CN", {
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit"
    });
  }

  function render(data) {
    var current = data.current_version || "unknown";
    var latest = data.latest_version || "unknown";
    var update = data.update_available === true;
    var commit = data.commit || {};
    var stats = data.stats || {};
    chip.classList.toggle("has-update", update);
    chip.title = update
      ? "发现新版本 " + latest
      : "当前版本 " + current + "，点击查看更新";
    text("updateVersion", update ? "可更新" : "v" + current);
    if (autoPull) autoPull.checked = !!(data.prefs && data.prefs.auto_pull);
    if (applyButton) {
      applyButton.hidden = !update;
      applyButton.disabled = false;
      applyButton.textContent = "立即更新";
    }
    text("updateCurrent", current === "unknown" ? "—" : "v" + current);
    text("updateLatest", latest === "unknown" ? "—" : "v" + latest);
    text(
      "updateCommit",
      commit.message || "—"
    );
    var commitNode = document.getElementById("updateCommit");
    if (commitNode) {
      commitNode.title = [formatDate(commit.date), commit.sha]
        .filter(Boolean)
        .join(" · ");
    }
    var days = [7, 30].find(function (n) {
      return Number.isSafeInteger(stats["active_" + n + "d"]) && stats["active_" + n + "d"] >= 0;
    });
    var people = days
      ? "最近 " + days + " 天 " + stats["active_" + days + "d"] + " 人（独立安装）用过"
      : "暂无使用人数统计";
    if (Number.isSafeInteger(stats.total)) {
      people += " · 累计 " + stats.total + " 人";
    }
    var times = [];
    if (Number.isSafeInteger(stats.starts)) times.push("启动 " + stats.starts + " 次");
    if (Number.isSafeInteger(stats.updates)) times.push("更新 " + stats.updates + " 次");
    if (Number.isSafeInteger(stats.rounds_ok)) times.push("完成对局 " + stats.rounds_ok + " 场");
    var usage = people + (times.length ? "；人次： " + times.join("、") : "");
    var activeNode = document.getElementById("updateActive");
    text("updateActive", usage);
    if (activeNode) {
      activeNode.title = "「人」按匿名安装编号去重（同一台机器重装或更换数据目录会算作新的安装）；" +
        "启动/更新/对局是事件次数（人次），由每台设备匿名心跳累计。";
    }
    if (Number.isSafeInteger(stats.local_git_events)) {
      var activity = Number.isSafeInteger(stats.git_events) ? "已接入设备更新 / 拉取 " + stats.git_events + " 次" : "本机更新 / 拉取 " + stats.local_git_events + " 次";
      text("updateActive", days ? document.getElementById("updateActive").textContent + " · " + activity : activity);
    }
    var note = "已是最新版本。";
    if (data.error) {
      note = "更新检查失败：" + String(data.error).slice(0, 140);
    } else if (data.local_ahead) {
      note = "本地版本高于仓库主分支：更新不会覆盖本地提交（开发机保持本地）。";
    } else if (update) {
      note = "发现新版本 " + latest + "：「立即更新」会把本机同步为 Git 版本" +
        "（有本地改动会先备份到 git stash）。";
    }
    var auto = data.auto_update || {};
    if (auto.result && auto.result.ok) {
      note = "更新完成：" + (auto.result.before || "") + " → " +
        (auto.result.after || "") + "，请重启控制台。";
    } else if (auto.result && !auto.result.ok) {
      note = "自动更新失败：" + (auto.result.error || "未知错误");
    } else if (auto.scheduled || auto.started) {
      note = "正在后台拉取更新，完成后请重启控制台…";
    }
    text("updateNote", note);
    var repo = String(data.repo_url || "https://github.com/Fallme/wowws-bot").replace(/\/+$/, "");
    link.href = repo + "/issues/new";
    link.textContent = "打开反馈";
  }

  function fail(error) {
    chip.classList.remove("has-update");
    chip.title = "更新检查不可用";
    text("updateVersion", "更新不可用");
    text("updateNote", "无法读取更新信息：" + String(error.message || error));
  }

  function setBusy(busy) {
    checkButton.disabled = busy;
    checkButton.textContent = busy ? "检查中…" : "重新检查";
  }

  function load(force) {
    setBusy(true);
    if (!force) text("updateVersion", "检查中…");
    return fetch("/api/update" + (force ? "?refresh=1" : ""), {
      cache: "no-store"
    })
      .then(function (response) {
        return response.json();
      })
      .then(function (data) {
        if (!data || (data.error && !data.current_version)) {
          throw new Error((data && data.error) || "更新服务未就绪");
        }
        render(data);
      })
      .catch(fail)
      .finally(function () {
        setBusy(false);
      });
  }

  function alignPopover() {
    if (popover.hidden) return;
    popover.style.right = "0px";
    var bounds = popover.getBoundingClientRect();
    var shift = Math.max(12 - bounds.left, Math.min(0, window.innerWidth - 12 - bounds.right));
    popover.style.right = -shift + "px";
  }

  window.addEventListener("resize", alignPopover);
  function open(show) {
    popover.hidden = !show;
    if (show) alignPopover();
    chip.setAttribute("aria-expanded", String(show));
  }

  chip.addEventListener("click", function (event) {
    event.stopPropagation();
    open(popover.hidden);
  });
  if (closeButton) {
    closeButton.addEventListener("click", function () {
      open(false);
    });
  }
  checkButton.addEventListener("click", function () {
    load(true);
  });
  if (autoPull) {
    autoPull.addEventListener("change", function () {
      fetch("/api/update/prefs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ auto_pull: autoPull.checked })
      }).catch(function () {});
    });
  }
  if (submitReport) {
    submitReport.addEventListener("click", function () {
      submitReport.disabled = true;
      submitReport.textContent = "提交中…";
      text("updateNote", "正在打包并提交对局报告…");
      fetch("/api/ai/report/submit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}"
      })
        .then(function (response) { return response.json(); })
        .then(function (data) {
          if (data && data.ok && data.uploaded) {
            text("updateNote", "报告已提交到服务器（" + data.size_mb + " MB，编号 " +
              (data.server_id || "—") + "），感谢协助训练！");
          } else if (data && data.ok) {
            text("updateNote", "上传失败：" + (data.error || "未知错误") +
              "；报告已保留在本机：" + data.path);
          } else {
            text("updateNote", "报告生成失败：" +
              ((data && (data.error || data.note)) || "未知错误"));
          }
        })
        .catch(function (error) {
          text("updateNote", "报告生成失败：" + (error.message || error));
        })
        .finally(function () {
          submitReport.disabled = false;
          submitReport.textContent = "提交最近一次运行报告（协助 bug 与训练）";
        });
    });
  }
  if (applyButton) {
    applyButton.addEventListener("click", function () {
      applyButton.disabled = true;
      applyButton.textContent = "更新中…";
      text("updateNote", "正在拉取更新…");
      fetch("/api/update/apply", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" })
        .then(function (response) { return response.json(); })
        .then(function (data) {
          if (data && data.ok) {
            if (data.local_ahead || data.changed === false) {
              text("updateNote", data.output || "已是最新版本。");
              applyButton.textContent = "已是最新";
              return;
            }
            text("updateNote", (data.output || "已同步到 Git 版本") +
              (data.stashed ? "；本地改动已存入 git stash（需要时 git stash pop 找回）" : "") +
              "，请重启控制台。");
            applyButton.textContent = "已更新";
          } else {
            text("updateNote", "更新失败：" + ((data && data.error) || "未知错误"));
            applyButton.disabled = false;
            applyButton.textContent = "立即更新";
          }
        })
        .catch(function (error) {
          text("updateNote", "更新失败：" + (error.message || error));
          applyButton.disabled = false;
          applyButton.textContent = "立即更新";
        });
    });
  }
  document.addEventListener("click", function (event) {
    if (!popover.hidden && !popover.contains(event.target) && !chip.contains(event.target)) {
      open(false);
    }
  });
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && !popover.hidden) open(false);
  });

  load(false);
})();
