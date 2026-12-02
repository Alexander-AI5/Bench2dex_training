"use strict";

const el = id => document.getElementById(id);
const write = (id, value) => { el(id).textContent = value };
const number = new Intl.NumberFormat("zh-CN");
const percentage = new Intl.NumberFormat("zh-CN", {style: "percent", maximumFractionDigits: 1});
const clock = new Intl.DateTimeFormat("zh-CN", {hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit"});
const statusText = {running: "运行中", queued: "排队中", failed: "已失败", stalled: "进度停滞", completed: "已完成", unreported: "暂无状态"};
const url = new URL(location.href);
let runId = url.searchParams.get("run") || "";
let data = null;
let smooth = true;
let selectedMedia = url.searchParams.get("media") || "auto";
let inFlight = null;
let pollTimer;

function serverTime(iso) {
    const timestamp = Date.parse(iso);
    return Number.isFinite(timestamp) ? clock.format(timestamp) : "—";
}

function duration(seconds) {
    if (!Number.isFinite(seconds)) return null;
    const minutes = Math.ceil(seconds / 60);
    return minutes >= 60 ? Math.floor(minutes / 60) + " 小时 " + minutes % 60 + " 分" : minutes + " 分";
}

function selectOptions(select, entries, value) {
    const signature = JSON.stringify(entries);
    if (select.dataset.options !== signature) {
        const options = entries.map(([id, label]) => new Option(label, id));
        select.replaceChildren(...options);
        select.dataset.options = signature;
    }
    select.value = value;
}

function showNotice(message) {
    write("notice", message);
    el("notice").hidden = !message;
}

function mediaUrl(value) {
    if (!value) return "";
    const resource = new URL(value, location.origin);
    return resource.origin === location.origin && resource.pathname.startsWith("/api/runs/") ? resource.href : "";
}

function displayMedia() {
    if (!data) return;
    const ev = data.evaluation;
    const options = [];
    const cameras = ev.streams || [{...ev, id: "primary", name: "推理相机"}];
    for (const camera of cameras) {
        if (camera.live_url) options.push(["live-" + camera.id, camera.name + (camera.live_trial ? " · 第 " + camera.live_trial + " 次" : "")]);
    }
    if (ev.preview_url) options.push(["preview", "官方场景参考"]);
    const clips = ev.diagnostic_videos || [];
    for (const clip of clips) options.push(["diagnostic-" + clip.id, clip.label]);
    ev.trials.filter(t => t.video_url).forEach(t => options.push(["trial-" + t.trial, "第 " + t.trial + " 次回放"]));
    const mode = selectedMedia === "auto" || !options.some(([id]) => id === selectedMedia)
        ? (data.stage === "complete" && ev.trials.some(t => t.video_url) ? "trial-" + ev.trials.find(t => t.video_url).trial : options[0]?.[0] || "") : selectedMedia;
    selectOptions(el("cameraMode"), options.length ? options : [["", "等待画面"]], mode);
    const frame = el("frame");
    const video = el("video");
    let src;
    let caption;
    if (mode === "preview") {
        src = mediaUrl(ev.preview_url);
        caption = "官方场景参考 · 示范首帧";
    } else if (mode.startsWith("live-")) {
        const camera = cameras.find(cam => "live-" + cam.id === mode);
        src = mediaUrl(camera.live_url);
        const lag = Date.parse(data.generated_at) - Date.parse(camera.live_updated_at);
        const fresh = camera.active_trial != null && lag >= -1000 && lag < 45_000;
        const details = [camera.name, fresh ? "实时推理" : "最近一次相机画面"];
        if (camera.live_trial != null) details.push("第 " + camera.live_trial + " 次");
        if (camera.live_step != null) details.push("物理步 " + number.format(camera.live_step));
        if (camera.live_updated_at) {
            details.push(serverTime(camera.live_updated_at));
            if (src) src += "?t=" + encodeURIComponent(camera.live_updated_at);
        }
        caption = details.join(" · ");
    } else if (mode.startsWith("diagnostic-")) {
        const clip = clips.find(item => "diagnostic-" + item.id === mode);
        src = mediaUrl(clip.video_url);
        caption = clip.caption;
    } else if (mode.startsWith("trial-")) {
        const trial = ev.trials.find(t => "trial-" + t.trial === mode);
        src = mediaUrl(trial.video_url);
        caption = "第 " + trial.trial + " 次闭环回放 · " + (trial.success ? "成功" : "未成功");
    }
    const isVideo = mode.startsWith("trial-") || mode.startsWith("diagnostic-");
    const viewer = isVideo ? video : frame;
    if (!isVideo && video.hasAttribute("src")) {
        video.pause();
        video.removeAttribute("src");
        video.load();
    }
    if (!mode.startsWith("live-") && mode !== "preview") frame.removeAttribute("src");
    frame.hidden = !src || isVideo;
    video.hidden = !src || !isVideo;
    el("noFrame").hidden = Boolean(src);
    el("full").disabled = !src;
    if (src && viewer.getAttribute("src") !== src) {
        viewer.setAttribute("src", src);
        if (!isVideo) viewer.alt = caption;
    }
    write("noFrame", "等待相机画面");
    write("frameDesc", caption || "等待仿真启动");
    renderPlacement(ev.trials.find(t => "trial-" + t.trial === mode));

}

function updateStageTime() {
    const trial = data?.evaluation.trials.find(t => "trial-" + t.trial === el("cameraMode").value);
    const progress = trial?.progress;
    if (!progress?.physics_hz) { write("stageTime", ""); return }
    const at = el("video").currentTime || 0;
    const count = progress.stages.filter(s => s.step != null && s.step <= Math.floor(at * progress.physics_hz + 0.0001)).length;
    write("stageTime", "播放至 " + at.toFixed(1) + " 秒 · 截至此时曾达成 " + count + " / " + progress.stages.length + " 个阶段");
}

function renderPlacement(trial) {
    const progress = trial?.progress;
    el("placement").hidden = !progress;
    if (!progress) return;
    write("placementTitle", "第 " + trial.trial + " 次 · 全程阶段达成率 " + percentage.format(progress.lscr));
    const items = progress.stages.map(stage => {
        const item = document.createElement("li");
        const title = document.createElement("strong");
        title.textContent = stage.label;
        const outcome = document.createElement("span");
        outcome.textContent = stage.reached ? (stage.end === false ? "曾达成 · 结束时未保持" : stage.end ? "结束时仍达成" : "曾达成") : "未达成放置";
        item.append(title, outcome);
        if (stage.step != null && progress.physics_hz) {
            const time = stage.step / progress.physics_hz;
            const jump = document.createElement("button");
            jump.className = "textbtn";
            jump.textContent = time.toFixed(2) + " 秒 · 首次达成 ↗";
            jump.onclick = () => { el("video").currentTime = time; updateStageTime() };
            item.append(jump);
        }
        if (stage.grasp) {
            const detail = document.createElement("small");
            detail.textContent = "抓取诊断 · 双指靠近最长 " + stage.grasp.longest_thumb_and_other_le20mm_s.toFixed(2)
                + " 秒 · 同时抬升最长 " + stage.grasp.longest_near_and_raised_s.toFixed(2) + " 秒";
            detail.title = "双指靠近指拇指和另一指均距物体包围盒不超过 2 厘米。抬升指物体中心比初始位置高出 2 厘米。";
            item.append(detail);
        }
        return item;
    });
    el("objectStages").replaceChildren(...items);
    updateStageTime();
}

for (const event of ["timeupdate", "seeking", "seeked"]) el("video").addEventListener(event, updateStageTime);

function drawChart(canvas, points, rate, xLimit) {
    const rect = canvas.getBoundingClientRect();
    const w = Math.round(rect.width), h = Math.round(rect.height);
    if (!w || !h) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    const left = 47, right = w - 16, top = 15, bottom = h - 27;
    const maxX = Math.max(2, points.length ? points[points.length - 1].x : xLimit || 2);
    let low = 0, high = 1;
    if (points.length && !rate) {
        low = Infinity;
        high = -Infinity;
        for (const p of points) { low = Math.min(low, p.y); high = Math.max(high, p.y) }
        const padding = Math.max((high - low) * .12, Math.abs(high) * .015, .00001);
        low = Math.max(0, low - padding); high += padding;
    }
    const px = x => left + (x - 1) / (maxX - 1) * (right - left);
    const py = y => bottom - (y - low) / (high - low) * (bottom - top);
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillStyle = "#596e70";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
        const y = low + (high - low) * i / 4;
        const pos = py(y);
        ctx.strokeStyle = "#e1e9e7"; ctx.beginPath(); ctx.moveTo(left, pos); ctx.lineTo(right, pos); ctx.stroke();
        ctx.textAlign = "right"; ctx.textBaseline = "middle";
        if (points.length || rate) ctx.fillText(rate ? percentage.format(y) : Number(y.toPrecision(3)).toString(), left - 7, pos);
    }
    const tickCount = w < 400 ? 4 : 6;
    const labels = new Set(Array.from({length: tickCount}, (_, i) => Math.round(1 + (maxX - 1) * i / (tickCount - 1))));
    ctx.textBaseline = "top";
    for (const x of labels) {
        ctx.textAlign = x === maxX ? "right" : x === 1 ? "left" : "center";
        ctx.fillText(number.format(x), px(x), bottom + 8);
    }
    if (points.length) {
        const color = rate ? "#08786e" : "#316ba4";
        ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2; ctx.lineJoin = "round";
        ctx.beginPath(); points.forEach((p, i) => {
            if (i === 0) ctx.moveTo(px(p.x), py(p.y));
            else ctx.lineTo(px(p.x), py(p.y));
        });
        ctx.stroke();
        if (points.length < 40 || rate && points.length < 120) {
            points.forEach(p => { ctx.beginPath(); ctx.arc(px(p.x), py(p.y), 3, 0, Math.PI * 2); ctx.fill() });
        }
    } else {
        ctx.font = "13px system-ui, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        const text = rate ? "等待首轮评估结果" : "等待首次优化器更新";
        const tw = ctx.measureText(text).width;
        ctx.fillStyle = "#fff"; ctx.fillRect((left + right - tw) / 2 - 8, (top + bottom) / 2 - 12, tw + 16, 24);
        ctx.fillStyle = "#536964"; ctx.fillText(text, (left + right) / 2, (top + bottom) / 2);
    }
    canvas.plot = {points, maxX, left, right, rate};
    canvas.nextElementSibling.hidden = true;
}

function lossCurve(rows) {
    let sum = 0, first = 0;
    return rows.map((row, i) => {
        sum += row.loss;
        while (rows[first].step <= row.step - 100) sum -= rows[first++].loss;
        return {x: row.step, y: smooth ? sum / (i - first + 1) : row.loss};
    });
}

function drawCharts() {
    if (!data) return;
    drawChart(el("lossChart"), lossCurve(data.training.series), false, data.training.target);
    drawChart(el("successChart"), data.evaluation.series.map(r => ({x: r.trial, y: r.success_rate})), true, data.evaluation.target);
}

function showTooltip(event) {
    const canvas = event.currentTarget, tip = canvas.nextElementSibling;
    const plot = canvas.plot;
    if (!plot?.points.length) return;
    const bounds = canvas.getBoundingClientRect();
    const mouseX = event.clientX - bounds.left;
    if (mouseX < plot.left || mouseX > plot.right) { tip.hidden = true; return }
    const x = 1 + (mouseX - plot.left) / (plot.right - plot.left) * (plot.maxX - 1);
    let lo = 0, hi = plot.points.length - 1;
    while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (plot.points[mid].x < x) lo = mid + 1; else hi = mid;
    }
    let p = plot.points[lo];
    if (lo && x - plot.points[lo - 1].x <= p.x - x) p = plot.points[lo - 1];
    tip.textContent = plot.rate ? "第 " + p.x + " 次 · " + percentage.format(p.y)
        : "第 " + number.format(p.x) + " 步 · " + (smooth ? "均值 " : "Loss ") + p.y.toPrecision(4);
    tip.hidden = false;
    tip.style.left = Math.max(0, Math.min(bounds.width - tip.offsetWidth, mouseX + 10)) + "px";
    tip.style.top = Math.max(0, Math.min(bounds.height - tip.offsetHeight, event.clientY - bounds.top - 22)) + "px";
}

function renderTrials(ev) {
    const scored = ev.trials.filter(t => t.progress);
    el("meanLscr").hidden = !scored.length;
    if (scored.length) {
        const mean = scored.reduce((sum, t) => sum + t.progress.lscr, 0) / scored.length;
        write("meanLscr", "平均阶段达成率（LSCR） " + Number((mean * 100).toFixed(2)) + "% · " + scored.length + " 次已计分");
    }
    const rows = [...ev.trials, ...(ev.pending_trials || [])].sort((a, b) => b.trial - a.trial).map(trial => {
        const row = document.createElement("tr");
        row.title = [trial.demo_id != null ? "演示 " + trial.demo_id : "", trial.seed != null ? "种子 " + trial.seed : ""].filter(Boolean).join(" · ");
        row.insertCell().textContent = "#" + trial.trial;
        const status = row.insertCell();
        status.className = trial.success ? "ok" : "miss";
        status.textContent = (trial.success ? "成功" : "未成功") + (trial.pending ? " · 待汇总" : "");
        row.insertCell().textContent = trial.progress ? percentage.format(trial.progress.lscr) : "—";
        row.insertCell().textContent = trial.steps == null ? "—" : number.format(trial.steps);
        const cell = row.insertCell();
        if (trial.video_url) {
            const link = document.createElement("button");
            link.type = "button"; link.className = "textbtn"; link.textContent = "回放";
            link.setAttribute("aria-label", "查看第 " + trial.trial + " 次回放");
            link.onclick = () => { selectedMedia = "trial-" + trial.trial; displayMedia(); el("screen").scrollIntoView({block: "center", behavior: "smooth"}) };
            cell.append(link);
        } else cell.textContent = "—";
        return row;
    });
    el("records").replaceChildren(...rows);
    el("noRecords").hidden = Boolean(rows.length);
}

function updatePlotLink(kind, value) {
    const link = el(kind + "PlotLink");
    const href = mediaUrl(value);
    link.hidden = !href;
    if (href) link.href = href;
    else link.removeAttribute("href");
}

function render() {
    const tr = data.training, ev = data.evaluation;
    const isTraining = data.stage === "training";
    const status = isTraining ? tr.status : ev.status;
    write("name", data.name); write("subtitle", data.subtitle);
    write("stage", data.stage === "complete" ? "实验已完成" : (isTraining ? "训练" : "评估") + " · " + statusText[status]);
    el("stage").className = "pill " + status;
    write("step", number.format(tr.current)); write("stepMax", "/ " + number.format(tr.target));
    el("stepBar").style.width = Math.min(100, 100 * tr.current / Math.max(1, tr.target)) + "%";
    write("loss", tr.loss == null ? "—" : tr.loss.toPrecision(4));
    const eta = duration(tr.eta_seconds);
    write("eta", eta ? "预计剩余 " + eta : tr.loss != null ? "第 " + number.format(tr.current) + " 步" : statusText[tr.status]);
    const r = tr.resources || {};
    const resource = el("resources");
    const parts = [];
    if (r.gpu_ids?.length) parts.push(r.gpu_ids.length + " 卡 · GPU " + r.gpu_ids.join(" / "));
    if (r.global_batch_size) parts.push("全局批量 " + r.global_batch_size);
    if (r.local_batch_size) parts.push("每卡 " + r.local_batch_size);
    resource.textContent = parts.join(" · "); resource.title = r.device_name || ""; resource.hidden = !parts.length;
    write("trial", number.format(ev.verified_current ?? ev.current)); write("trialMax", "/ " + number.format(ev.target));
    write("rate", ev.success_rate == null ? "—" : percentage.format(ev.success_rate));
    write("wins", ev.current ? "成功 " + ev.successes + " 次 / 已汇总 " + ev.current + " 次" : "尚无已汇总尝试");
    const pending = ev.pending_trials?.length || 0;
    write("evalState", pending ? "已汇总 " + ev.current + " 次 · " + pending + " 次待汇总" : "评估" + statusText[ev.status]);
    write("recordCount", (ev.verified_current ?? ev.current) + " 条");
    const active = (ev.streams || [{name: "评估", active_trial: ev.active_trial}])
        .filter(camera => camera.active_trial != null).map(camera => camera.name + " · 第 " + camera.active_trial + " 次");
    write("trialInfo", active.length ? active.join(" ｜ ") : "评估" + statusText[ev.status]);
    write("sync", serverTime(data.generated_at) + " 更新");
    updatePlotLink("loss", tr.plot_url); updatePlotLink("success", ev.plot_url);
    renderTrials(ev); displayMedia(); drawCharts();
}

function clearData() {
    el("placement").hidden = true; el("meanLscr").hidden = true;
    data = null; selectedMedia = "auto";
    updatePlotLink("loss", null); updatePlotLink("success", null);
    write("name", el("run").selectedOptions[0]?.text || "任务监控");
    write("stage", "加载中"); el("stage").className = "pill";
    for (const id of ["step", "loss", "trial", "rate"]) write(id, "—");
    for (const id of ["subtitle","stepMax","trialMax","eta","evalState","wins","recordCount","resources","trialInfo","sync","frameDesc"]) write(id, "");
    el("stepBar").style.width = "0";
    el("records").replaceChildren(); el("noRecords").hidden = false;
    el("video").pause(); el("video").removeAttribute("src"); el("video").load(); el("video").hidden = true;
    el("frame").removeAttribute("src"); el("frame").hidden = true; el("noFrame").hidden = false; el("full").disabled = true;
    selectOptions(el("cameraMode"), [["", "等待画面"]], "");
    drawChart(el("lossChart"), [], false, 2); drawChart(el("successChart"), [], true, 2);
}

async function request(path, signal) {
    const response = await fetch(path, {signal, cache: "no-store"});
    if (!response.ok) throw new Error("HTTP " + response.status);
    return response.json();
}

async function refresh(force = false) {
    if (inFlight && !force) return;
    clearTimeout(pollTimer);
    if (inFlight) inFlight.abort();
    const controller = new AbortController();
    inFlight = controller;
    el("refresh").disabled = true;
    const timeout = setTimeout(() => controller.abort("timeout"), 15_000);
    try {
        const index = await request("/api/runs", controller.signal);
        if (inFlight !== controller) return;
        if (!index.runs.some(run => run.id === runId)) {
            clearData(); runId = index.runs[0]?.id || "";
        }
        selectOptions(el("run"), index.runs.map(run => [run.id, run.name]), runId);
        if (!runId) { clearData(); showNotice("暂无已注册的实验。"); return }
        const value = await request("/api/runs/" + encodeURIComponent(runId), controller.signal);
        if (inFlight !== controller || value.id !== runId) return;
        data = value; render(); showNotice("");
        write("linkState", "已连接"); el("linkState").className = "online";
    } catch (error) {
        if (inFlight !== controller) return;
        write("linkState", "连接中断"); el("linkState").className = "";
        showNotice((data ? "上次同步于 " + serverTime(data.generated_at) + "。 " : "") + "暂时无法更新数据，5 秒后重试。");
    } finally {
        clearTimeout(timeout);
        if (inFlight === controller) {
            inFlight = null; el("refresh").disabled = false;
            pollTimer = setTimeout(refresh, 5000);
        }
    }
}

for (const [kind, label] of [["loss", "训练 Loss"], ["success", "累计成功率"]]) {
    const link = document.createElement("a");
    link.id = kind + "PlotLink";
    link.className = "textbtn";
    link.textContent = "查看 PNG ↗";
    link.setAttribute("aria-label", "查看" + label + "原始 PNG 图片");
    link.target = "_blank";
    link.rel = "noopener";
    link.hidden = true;
    el(kind + "Chart").closest("section").querySelector(".caption").append(link);
}

const resourceLabel = document.createElement("span");
resourceLabel.id = "resources"; resourceLabel.className = "statfoot";
resourceLabel.style.cssText = "display:block;margin-top:8px;line-height:1.5";
el("stepBar").parentElement.after(resourceLabel);
el("run").onchange = () => {
    runId = el("run").value; url.searchParams.delete("media"); url.searchParams.set("run", runId); history.replaceState({}, "", url);
    clearData(); refresh(true);
};
el("refresh").onclick = () => refresh(true);
el("cameraMode").onchange = () => {
    selectedMedia = el("cameraMode").value;
    url.searchParams.set("run", runId);
    url.searchParams.set("media", selectedMedia);
    history.replaceState({}, "", url);
    displayMedia();
};
el("smoothing").onclick = event => {
    const button = event.target.closest("[data-mode]");
    if (!button) return;
    smooth = button.dataset.mode === "smooth";
    el("smoothing").querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(b === button)));
    write("lossLegend", smooth ? "最近 100 步均值" : "每步原始 Loss"); drawCharts();
};
for (const id of ["lossChart", "successChart"]) {
    el(id).addEventListener("pointermove", showTooltip);
    el(id).addEventListener("pointerleave", () => { el(id).nextElementSibling.hidden = true });
}
for (const id of ["video", "frame"]) {
    el(id).addEventListener("error", () => {
        if (el(id).hidden || !el(id).getAttribute("src")) return;
        el(id).hidden = true; el("noFrame").hidden = false;
        write("noFrame", "画面暂时无法载入"); el("full").disabled = true;
    });
}
el("full").onclick = async () => {
    try {
        if (!document.fullscreenElement && el("screen").requestFullscreen) await el("screen").requestFullscreen();
        else if (document.fullscreenElement) await document.exitFullscreen();
        else if (!el("video").hidden && el("video").webkitEnterFullscreen) el("video").webkitEnterFullscreen();
        else window.open(el("frame").src || el("video").src, "_blank", "noopener");
    } catch { showNotice("浏览器未开启全屏显示。") }
};
new ResizeObserver(drawCharts).observe(el("overview").parentElement);
refresh();
