"use strict";

(() => {
  const el = {
    sseDot: document.getElementById("sse-dot"),
    badgeMode: document.getElementById("badge-mode"),
    badgePreset: document.getElementById("badge-preset"),
    marketRegime: document.getElementById("market-regime"),
    wsStatus: document.getElementById("ws-status"),
    topologyInfo: document.getElementById("topology-info"),
    activeConditions: document.getElementById("active-conditions"),
    llmInfo: document.getElementById("llm-info"),
    circuitBreaker: document.getElementById("circuit-breaker"),
    metricCash: document.getElementById("metric-cash"),
    metricEquity: document.getElementById("metric-equity"),
    metricRealized: document.getElementById("metric-realized"),
    metricUnrealized: document.getElementById("metric-unrealized"),
    metricReturn: document.getElementById("metric-return"),
    btnPauseBuys: document.getElementById("btn-pause-buys"),
    btnPanicClose: document.getElementById("btn-panic-close"),
    btnExportCsv: document.getElementById("btn-export-csv"),
    summaryInline: document.getElementById("summary-inline"),
    lastUpdated: document.getElementById("last-updated"),
    toast: document.getElementById("toast"),

    // Tab 1
    watchlistCount: document.getElementById("watchlist-count"),
    watchlistTbody: document.getElementById("watchlist-tbody"),
    positionsCount: document.getElementById("positions-count"),
    positionsContainer: document.getElementById("positions-container"),
    decisionsCount: document.getElementById("decisions-count"),
    decisionsTbody: document.getElementById("decisions-tbody"),

    // Tab 2: EOD
    optProvider: document.getElementById("opt-provider"),
    optMaxFiles: document.getElementById("opt-max-files"),
    btnRunOptimizer: document.getElementById("btn-run-optimizer"),
    optimizerStatusBadge: document.getElementById("optimizer-status-badge"),
    optimizerMeta: document.getElementById("optimizer-meta"),
    eodConsole: document.getElementById("eod-console"),
    btnRefreshReports: document.getElementById("btn-refresh-reports"),
    eodReportList: document.getElementById("eod-report-list"),
    eodDetailTitle: document.getElementById("eod-detail-title"),
    eodDetailSub: document.getElementById("eod-detail-sub"),
    eodVerdictBadge: document.getElementById("eod-verdict-badge"),
    eodPrLinkWrap: document.getElementById("eod-pr-link-wrap"),
    eodLegacyBanner: document.getElementById("eod-legacy-banner"),
    eodKpiGrid: document.getElementById("eod-kpi-grid"),
    eodSplitInfo: document.getElementById("eod-split-info"),
    eodAbTbody: document.getElementById("eod-ab-tbody"),
    eodCandCount: document.getElementById("eod-cand-count"),
    eodCandidatesContainer: document.getElementById("eod-candidates-container"),
    eodRawMd: document.getElementById("eod-raw-md"),

    // Tab 3: Analytics
    analyticsSummaryInline: document.getElementById("analytics-summary-inline"),
    btnRefreshAnalytics: document.getElementById("btn-refresh-analytics"),
    analyticsSourceCount: document.getElementById("analytics-source-count"),
    analyticsSourceGroups: document.getElementById("analytics-source-groups"),
    analyticsSourceTbody: document.getElementById("analytics-source-tbody"),
    analyticsExitCount: document.getElementById("analytics-exit-count"),
    analyticsExitTbody: document.getElementById("analytics-exit-tbody"),
    analyticsPosCount: document.getElementById("analytics-pos-count"),
    analyticsPositionsTbody: document.getElementById("analytics-positions-tbody"),
    analyticsBlockedCount: document.getElementById("analytics-blocked-count"),
    analyticsBlockedTbody: document.getElementById("analytics-blocked-tbody"),

    // Timeline drawer
    timelineBackdrop: document.getElementById("timeline-backdrop"),
    timelineDrawer: document.getElementById("timeline-drawer"),
    timelineTitle: document.getElementById("timeline-title"),
    timelineSubtitle: document.getElementById("timeline-subtitle"),
    btnCloseTimeline: document.getElementById("btn-close-timeline"),
    timelinePositionSummary: document.getElementById("timeline-position-summary"),
    timelineDecisions: document.getElementById("timeline-decisions"),
    timelineFills: document.getElementById("timeline-fills"),
  };

  let toastTimer = null;
  let currentPaused = false;
  let selectedReportId = null;
  let analyticsDays = 7;
  let optimizerPollTimer = null;
  let lastOptimizerStatus = "idle";
  let eodLoadedOnce = false;
  let analyticsLoadedOnce = false;

  const kstTimeFmt = new Intl.DateTimeFormat("ko-KR", {
    timeZone: "Asia/Seoul",
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });

  const kstDateTimeFmt = new Intl.DateTimeFormat("ko-KR", {
    timeZone: "Asia/Seoul",
    hour12: false,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });

  function esc(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function fmtNum(num, digits = 0) {
    const n = Number(num);
    if (!Number.isFinite(n)) return "-";
    return n.toLocaleString("ko-KR", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function fmtKrw(num) {
    const n = Math.round(Number(num) || 0);
    return `${n.toLocaleString("ko-KR")}원`;
  }

  function fmtSignedKrw(num) {
    const n = Math.round(Number(num) || 0);
    const prefix = n > 0 ? "+" : "";
    return `${prefix}${n.toLocaleString("ko-KR")}원`;
  }

  function fmtSignedPct(num, digits = 2) {
    if (num === null || num === undefined || num === "") return "-";
    const n = Number(num);
    if (!Number.isFinite(n)) return "-";
    const prefix = n > 0 ? "+" : "";
    return `${prefix}${n.toFixed(digits)}%`;
  }

  function fmtEokShort(krw) {
    if (krw === null || krw === undefined) return "UNKNOWN";
    const n = Number(krw);
    if (!Number.isFinite(n)) return "UNKNOWN";
    const abs = Math.abs(n);
    if (abs >= 100_000_000) {
      return `${n > 0 ? "+" : ""}${(n / 100_000_000).toFixed(1)}억`;
    }
    if (abs >= 10_000) {
      return `${n > 0 ? "+" : ""}${Math.round(n / 10_000).toLocaleString("ko-KR")}만`;
    }
    return `${n > 0 ? "+" : ""}${Math.round(n).toLocaleString("ko-KR")}원`;
  }

  function pnlClass(num) {
    const n = Number(num) || 0;
    if (n > 0) return "pos-val";
    if (n < 0) return "neg-val";
    return "neutral-val";
  }

  function fmtTimeKst(isoStr) {
    if (!isoStr) return "-";
    try {
      const d = new Date(isoStr);
      if (Number.isNaN(d.getTime())) return String(isoStr).slice(11, 19);
      return kstTimeFmt.format(d);
    } catch {
      return String(isoStr).slice(11, 19);
    }
  }

  function fmtDateTimeKst(isoStr) {
    if (!isoStr) return "-";
    try {
      const d = new Date(isoStr);
      if (Number.isNaN(d.getTime())) return String(isoStr);
      return kstDateTimeFmt.format(d);
    } catch {
      return String(isoStr);
    }
  }

  function isSafeGithubUrl(url) {
    return typeof url === "string" && /^https:\/\/github\.com\/[^\s"<>]+$/.test(url);
  }

  function showToast(msg, kind = "ok") {
    el.toast.textContent = msg;
    el.toast.className = `toast ${kind}`;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.toast.classList.add("hidden");
    }, 4500);
  }

  // --- Tab Switching ---

  function switchTab(tabName) {
    closeTimelineDrawer();
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    ["live", "eod", "analytics"].forEach((name) => {
      const panel = document.getElementById(`panel-tab-${name}`);
      if (panel) {
        panel.classList.toggle("hidden", name !== tabName);
        panel.classList.toggle("active", name === tabName);
      }
    });
    if (tabName === "eod") {
      loadReports(false);
      pollOptimizerStatus();
      eodLoadedOnce = true;
    } else if (tabName === "analytics") {
      loadAnalytics(analyticsDays);
      analyticsLoadedOnce = true;
    }
  }

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // --- Tab 1: Live Status, Watchlist, Positions, Decisions ---

  function renderStatus(status, summary) {
    el.badgeMode.textContent = (status.mode || "-").toUpperCase();
    el.badgePreset.textContent = (status.preset || "-").toUpperCase();

    if (el.marketRegime) {
      const reg = String(status.market_regime || "NEUTRAL").toUpperCase();
      const chg5 = status.market_regime_5m_pct;
      const chgTxt = chg5 !== null && chg5 !== undefined ? ` (${fmtSignedPct(chg5)})` : "";
      el.marketRegime.textContent = `KOSPI200 ${reg}${chgTxt}`;
      el.marketRegime.className =
        reg === "RISK_ON"
          ? "badge badge-regime-on"
          : reg === "RISK_OFF"
            ? "badge badge-regime-off"
            : "badge badge-regime-neutral";
    }

    if (status.ws_connected) {
      el.wsStatus.textContent = status.dual_client_active ? "WS: 연결됨 (Dual)" : "WS: 연결됨";
      el.wsStatus.className = "meta-chip ok";
    } else if (status.mode === "replay") {
      el.wsStatus.textContent = "WS: 오프라인 리플레이";
      el.wsStatus.className = "meta-chip";
    } else if (status.dual_client_active) {
      const d = status.ws_data_connected ? "OK" : "OFF";
      const t = status.ws_trade_connected ? "OK" : "OFF";
      el.wsStatus.textContent = `WS: 시세(${d}) / 주문(${t})`;
      el.wsStatus.className = "meta-chip warn";
    } else {
      el.wsStatus.textContent = "WS: 미연결";
      el.wsStatus.className = "meta-chip warn";
    }

    if (el.topologyInfo) {
      const src = status.market_data_source || "-";
      const exec = status.execution_backend || "-";
      el.topologyInfo.textContent = `데이터: ${src} · 실행: ${exec}`;
      el.topologyInfo.className =
        src === "real_readonly" || exec === "virtual" ? "meta-chip ok" : "meta-chip";
    }

    const conds = Array.isArray(status.active_conditions) ? status.active_conditions : [];
    if (conds.length > 0) {
      el.activeConditions.textContent = `조건식: ${conds.length}종 감시중 (${conds.join(", ")})`;
      el.activeConditions.className = "meta-chip ok";
    } else if (status.using_fallback) {
      el.activeConditions.textContent = "조건식: FALLBACK 감시";
      el.activeConditions.className = "meta-chip warn";
    } else {
      el.activeConditions.textContent = "조건식: 없음";
      el.activeConditions.className = "meta-chip";
    }

    el.llmInfo.textContent = `LLM: ${status.llm_provider || "-"} (${status.llm_model || "-"})`;

    if (status.circuit_breaker_tripped) {
      el.circuitBreaker.textContent = `서킷브레이커 발동 (${status.daily_max_loss_pct}%)`;
      el.circuitBreaker.className = "meta-chip danger";
    } else {
      el.circuitBreaker.textContent = `서킷브레이커: 정상 (${status.daily_max_loss_pct}%)`;
      el.circuitBreaker.className = "meta-chip ok";
    }

    el.metricCash.textContent = fmtKrw(status.available_cash_krw);
    if (el.metricEquity) {
      el.metricEquity.textContent = fmtKrw(status.total_equity_krw || status.available_cash_krw);
    }

    el.metricRealized.textContent = fmtSignedKrw(status.daily_realized_pnl_krw);
    el.metricRealized.className = `metric-value num ${pnlClass(status.daily_realized_pnl_krw)}`;

    el.metricUnrealized.textContent = fmtSignedKrw(status.daily_unrealized_pnl_krw);
    el.metricUnrealized.className = `metric-value num ${pnlClass(status.daily_unrealized_pnl_krw)}`;

    el.metricReturn.textContent = fmtSignedPct(status.daily_pnl_pct);
    el.metricReturn.className = `metric-value num ${pnlClass(status.daily_pnl_pct)}`;

    currentPaused = Boolean(status.new_buys_paused);
    if (currentPaused) {
      el.btnPauseBuys.textContent = "신규 매수 재개 (일시정지 중)";
      el.btnPauseBuys.classList.add("active-paused");
    } else {
      el.btnPauseBuys.textContent = "신규 매수 일시정지";
      el.btnPauseBuys.classList.remove("active-paused");
    }

    const s = summary || {};
    el.summaryInline.textContent =
      `거래 ${s.trade_count ?? 0}건 · 승률 ${(Number(s.win_rate_pct) || 0).toFixed(1)}% · ` +
      `평균슬리피지 ${(Number(s.avg_slippage_bps) || 0).toFixed(1)}bps · ` +
      `평균지연 ${(Number(s.avg_llm_latency_ms) || 0).toFixed(1)}ms`;
    el.lastUpdated.textContent = `KST ${fmtTimeKst(status.updated_at)}`;
  }

  function renderWatchlist(watchlist) {
    const rows = Array.isArray(watchlist) ? watchlist : [];
    el.watchlistCount.textContent = `${rows.length}종목`;
    if (rows.length === 0) {
      el.watchlistTbody.innerHTML =
        '<tr><td colspan="11" class="empty-cell">감시 종목이 없습니다.</td></tr>';
      return;
    }

    el.watchlistTbody.innerHTML = rows
      .map((item) => {
        const trig = String(item.last_trigger_status || "IDLE");
        const trigClass = trig.startsWith("FIRED")
          ? "fired"
          : trig.startsWith("BLOCK") || trig.startsWith("PAUSED")
            ? "blocked"
            : "";
        const heldTag = item.is_held ? ' <span class="badge badge-open">보유</span>' : "";

        const trendLabel = item.is_3m_uptrend === true
          ? "정배열"
          : item.is_3m_uptrend === false
            ? "역배열"
            : "NEUTRAL";
        const trendCls = item.is_3m_uptrend === true
          ? "badge-trend-up"
          : item.is_3m_uptrend === false
            ? "badge-trend-down"
            : "badge-trend-neutral";
        const candle1m = item.candle_1m_summary || "웜업 중";

        const progTotal = item.program_net_buy_krw;
        const progDelta = item.program_delta_5m_krw;
        const progHtml =
          progTotal === null && progDelta === null
            ? '<span class="muted-note">UNKNOWN</span>'
            : `<span class="${pnlClass(progTotal)}">${esc(fmtEokShort(progTotal))}</span>` +
              `<span class="sym-sub ${pnlClass(progDelta)}">5m ${esc(fmtEokShort(progDelta))}</span>`;

        return `
          <tr>
            <td>
              <span class="sym-code num">${esc(item.symbol)}</span>${heldTag}
              <span class="sym-sub">${esc(item.detection_source || "-")}</span>
            </td>
            <td class="num">${Math.round(Number(item.detected_elapsed_sec) || 0)}s</td>
            <td class="num">${(Number(item.last_price) || 0).toLocaleString("ko-KR")}</td>
            <td class="num ${pnlClass(item.vwap_deviation_pct)}">${fmtSignedPct(item.vwap_deviation_pct)}</td>
            <td class="num">${(Number(item.bid_ask_ratio_5) || 0).toFixed(2)}</td>
            <td class="num">${((Number(item.buy_vol_ratio_10s) || 0) * 100).toFixed(1)}%</td>
            <td class="num">${(Number(item.exec_strength_10s) || 0).toFixed(1)}%</td>
            <td class="num">${(Number(item.tick_acceleration) || 0).toFixed(2)}x (${(Number(item.ticks_per_sec_10s) || 0).toFixed(1)}/s)</td>
            <td>
              <span class="badge ${trendCls}">${esc(trendLabel)}</span>
              <span class="sym-sub">${esc(candle1m)}</span>
            </td>
            <td class="num">${progHtml}</td>
            <td><span class="trigger-pill ${trigClass}" title="${esc(trig)}">${esc(trig)}</span></td>
          </tr>
        `;
      })
      .join("");
  }

  function renderPositions(positions) {
    const list = Array.isArray(positions) ? positions : [];
    el.positionsCount.textContent = `${list.length}종목`;
    if (list.length === 0) {
      el.positionsContainer.innerHTML =
        '<div class="empty-card">현재 보유 중인 포지션이 없습니다.</div>';
      return;
    }

    el.positionsContainer.innerHTML = list
      .map((p) => {
        const stateCls = p.state === "CLOSING" ? "badge-closing" : "badge-open";
        const trailBadge = p.trailing_activated
          ? `<span class="badge badge-trailing">트레일링 활성 (-${Number(p.trailing_stop_pct || 0).toFixed(2)}%)</span>`
          : `<span class="meta-chip">트레일링 대기 (+${Number(p.trailing_activation_pct || 0).toFixed(1)}%)</span>`;
        return `
          <article class="pos-card">
            <div class="pos-card-top">
              <div class="pos-card-title">
                <strong class="sym-code num">${esc(p.symbol)}</strong>
                <span class="badge ${stateCls}">${esc(p.state)}</span>
                ${trailBadge}
              </div>
              <span class="num">${Number(p.quantity || 0).toLocaleString("ko-KR")}주</span>
            </div>
            <div class="pos-card-grid">
              <div class="pos-stat">
                <span>진입가</span>
                <strong class="num">${Math.round(Number(p.entry_avg_price) || 0).toLocaleString("ko-KR")}원</strong>
              </div>
              <div class="pos-stat">
                <span>현재가</span>
                <strong class="num">${Math.round(Number(p.current_price) || 0).toLocaleString("ko-KR")}원</strong>
              </div>
              <div class="pos-stat">
                <span>평가손익</span>
                <strong class="num ${pnlClass(p.unrealized_pnl_krw)}">
                  ${fmtSignedKrw(p.unrealized_pnl_krw)} (${fmtSignedPct(p.unrealized_pnl_pct)})
                </strong>
              </div>
              <div class="pos-stat">
                <span>진입 후 최고가</span>
                <strong class="num">${Math.round(Number(p.highest_price) || 0).toLocaleString("ko-KR")}원</strong>
              </div>
              <div class="pos-stat">
                <span>목표 TP / SL</span>
                <strong class="num">+${Number(p.take_profit_pct || 0).toFixed(2)}% / -${Number(p.stop_loss_pct || 0).toFixed(2)}%</strong>
              </div>
              <div class="pos-stat">
                <span>포착 출처</span>
                <strong>${esc(p.detection_source || "-")}</strong>
              </div>
            </div>
          </article>
        `;
      })
      .join("");
  }

  function renderDecisions(decisions) {
    const list = Array.isArray(decisions) ? decisions : [];
    el.decisionsCount.textContent = `${list.length}건`;
    if (list.length === 0) {
      el.decisionsTbody.innerHTML =
        '<tr><td colspan="8" class="empty-cell">LLM 의사결정 이력이 아직 없습니다.</td></tr>';
      return;
    }

    el.decisionsTbody.innerHTML = list
      .map((d) => {
        const act = String(d.action || "HOLD").toUpperCase();
        const actCls =
          act === "BUY" ? "badge-buy" : act === "SELL" ? "badge-sell" : "badge-hold";
        const riskHtml = d.risk_approved
          ? '<span class="risk-ok">승인</span>'
          : `<span class="risk-reject" title="${esc(d.risk_reject_reason || "")}">${esc(d.risk_reject_reason || "거부")}</span>`;
        return `
          <tr>
            <td class="num">${esc(fmtTimeKst(d.timestamp))}</td>
            <td class="num"><strong>${esc(d.symbol)}</strong></td>
            <td>${esc(d.trigger_type || "-")}</td>
            <td><span class="badge ${actCls}">${esc(act)}</span></td>
            <td class="num">${(Number(d.confidence) || 0).toFixed(2)}</td>
            <td class="num">${(Number(d.latency_ms) || 0).toFixed(1)}</td>
            <td>${riskHtml}</td>
            <td class="wrap-cell">${esc(d.reason || "-")}</td>
          </tr>
        `;
      })
      .join("");
  }

  function renderAll(state) {
    if (!state || typeof state !== "object") return;
    renderStatus(state.status || {}, state.summary || {});
    renderWatchlist(state.watchlist || []);
    renderPositions(state.positions || []);
    renderDecisions(state.decisions || []);
  }

  // --- Tab 2: EOD AI Reports & Optimizer Runner ---

  function renderDiffHtml(diffText) {
    if (!diffText || !diffText.trim()) {
      return '<div class="muted-note">(변경 diff 없음)</div>';
    }
    const lines = diffText.split("\n").map((line) => {
      let cls = "diff-line";
      if (line.startsWith("+") && !line.startsWith("+++")) cls += " diff-add";
      else if (line.startsWith("-") && !line.startsWith("---")) cls += " diff-del";
      else if (line.startsWith("@@")) cls += " diff-hunk";
      return `<span class="${cls}">${esc(line)}</span>`;
    });
    return `<pre class="diff-viewer num">${lines.join("")}</pre>`;
  }

  function renderOptimizerStatus(st) {
    if (!st) return;
    const status = String(st.status || "idle").toLowerCase();
    el.optimizerStatusBadge.textContent = status.toUpperCase();
    el.optimizerStatusBadge.className =
      status === "running"
        ? "badge badge-running"
        : status === "done"
          ? "badge badge-accepted"
          : status === "error"
            ? "badge badge-error"
            : "badge badge-hold";

    el.btnRunOptimizer.disabled = status === "running";
    const metaParts = [];
    if (st.started_at_kst) metaParts.push(`시작 ${st.started_at_kst}`);
    if (st.finished_at_kst) metaParts.push(`완료 ${st.finished_at_kst}`);
    if (st.error_message) metaParts.push(`오류: ${st.error_message}`);
    el.optimizerMeta.textContent = metaParts.length ? metaParts.join(" · ") : "대기 중";

    const logs = Array.isArray(st.logs) ? st.logs : [];
    if (logs.length > 0) {
      el.eodConsole.textContent = logs.join("\n");
      el.eodConsole.scrollTop = el.eodConsole.scrollHeight;
    }

    if (lastOptimizerStatus === "running" && status === "done") {
      showToast("EOD 분석이 완료되어 리포트 목록을 갱신했습니다.", "ok");
      loadReports(true);
    } else if (lastOptimizerStatus === "running" && status === "error") {
      showToast(`EOD 분석 실패: ${st.error_message || "콘솔 로그를 확인하세요."}`, "error");
    }
    lastOptimizerStatus = status;

    if (status === "running") {
      if (!optimizerPollTimer) {
        optimizerPollTimer = setInterval(pollOptimizerStatus, 1500);
      }
    } else if (optimizerPollTimer) {
      clearInterval(optimizerPollTimer);
      optimizerPollTimer = null;
    }
  }

  async function pollOptimizerStatus() {
    try {
      const res = await fetch("/api/optimizer/status");
      if (res.ok) {
        renderOptimizerStatus(await res.json());
      }
    } catch {
      // Ignore transient poll error
    }
  }

  async function loadReports(selectNewest = false) {
    try {
      const res = await fetch("/api/reports");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const reports = Array.isArray(data.reports) ? data.reports : [];
      if (reports.length === 0) {
        el.eodReportList.innerHTML = '<div class="empty-card">저장된 EOD 리포트가 없습니다.</div>';
        return;
      }

      if (selectNewest || !selectedReportId || !reports.some((r) => r.report_id === selectedReportId)) {
        selectedReportId = reports[0].report_id;
      }

      el.eodReportList.innerHTML = reports
        .map((r) => {
          const activeCls = r.report_id === selectedReportId ? "active" : "";
          const badgeCls = r.verdict === "ACCEPTED" ? "badge-accepted" : "badge-no-change";
          const jsonTag = r.has_json ? "JSON" : "MD";
          return `
            <button type="button" class="report-item ${activeCls}" data-report-id="${esc(r.report_id)}">
              <div class="report-item-top">
                <strong class="num">${esc(r.report_id)}</strong>
                <span class="badge ${badgeCls}">${esc(r.verdict)}</span>
              </div>
              <div class="report-item-meta num">
                <span>${esc(r.proposer_model || "-")} (${jsonTag})</span>
                <span class="${pnlClass(r.net_pnl_krw)}">${esc(fmtSignedKrw(r.net_pnl_krw))}</span>
              </div>
            </button>
          `;
        })
        .join("");

      el.eodReportList.querySelectorAll(".report-item").forEach((btn) => {
        btn.addEventListener("click", () => {
          selectedReportId = btn.dataset.reportId;
          el.eodReportList.querySelectorAll(".report-item").forEach((b) => {
            b.classList.toggle("active", b.dataset.reportId === selectedReportId);
          });
          loadReportDetail(selectedReportId);
        });
      });

      await loadReportDetail(selectedReportId);
    } catch (err) {
      el.eodReportList.innerHTML = `<div class="empty-card">목록 조회 실패: ${esc(err.message)}</div>`;
    }
  }

  async function loadReportDetail(reportId) {
    if (!reportId) return;
    try {
      const res = await fetch(`/api/reports/${encodeURIComponent(reportId)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const detail = await res.json();
      renderReportDetail(detail);
    } catch (err) {
      showToast(`리포트 로드 실패: ${err.message}`, "error");
    }
  }

  function renderReportDetail(detail) {
    const data = detail.data || {};
    const kpi = data.kpi || {};
    const pr = data.pr || {};

    el.eodDetailTitle.textContent = detail.report_id || "-";
    el.eodDetailSub.textContent =
      `생성(KST): ${fmtDateTimeKst(detail.generated_at)} · 모델: ${data.proposer_model || "-"} · ${data.verdict_reason || ""}`;

    const verdict = detail.verdict || data.verdict || "NO_CHANGE";
    el.eodVerdictBadge.textContent = verdict;
    el.eodVerdictBadge.className = verdict === "ACCEPTED" ? "badge badge-accepted" : "badge badge-no-change";

    if (pr.pr_url && isSafeGithubUrl(pr.pr_url)) {
      el.eodPrLinkWrap.innerHTML = `<a class="pr-link" href="${esc(pr.pr_url)}" target="_blank" rel="noopener noreferrer">GitHub PR 열기 ↗</a>`;
    } else {
      el.eodPrLinkWrap.innerHTML = "";
    }

    el.eodLegacyBanner.classList.toggle("hidden", Boolean(detail.has_json));

    const kpiCards = [
      { label: "총 거래 수", val: `${kpi.total_trades ?? 0}건 (승 ${kpi.win_count ?? 0}/패 ${kpi.loss_count ?? 0})`, cls: "" },
      { label: "승률", val: `${(Number(kpi.win_rate_pct) || 0).toFixed(2)}%`, cls: "" },
      { label: "Gross 손익", val: fmtSignedKrw(kpi.gross_pnl_krw), cls: pnlClass(kpi.gross_pnl_krw) },
      { label: "Net 손익", val: fmtSignedKrw(kpi.net_pnl_krw), cls: pnlClass(kpi.net_pnl_krw) },
      { label: "거래비용 합계", val: fmtKrw(kpi.total_cost_krw), cls: "" },
      { label: "평균 보유시간", val: `${(Number(kpi.avg_hold_seconds) || 0).toFixed(1)}s`, cls: "" },
      { label: "MDD", val: `${(Number(kpi.max_drawdown_pct) || 0).toFixed(2)}%`, cls: "" },
      { label: "차단 시그널", val: `${kpi.blocked_signals_total ?? 0}건`, cls: "" },
    ];
    el.eodKpiGrid.innerHTML = kpiCards
      .map(
        (c) => `
        <div class="kpi-card">
          <span>${esc(c.label)}</span>
          <strong class="num ${c.cls}">${esc(c.val)}</strong>
        </div>`
      )
      .join("");

    // A/B Table
    const ab = data.ab_comparison;
    const split = data.split;
    if (split) {
      el.eodSplitInfo.textContent =
        `${split.mode} · 파일 ${split.total_source_files ?? 0}개 (Train ${(split.train_files || []).length} / Val ${(split.val_files || []).length})`;
    } else {
      el.eodSplitInfo.textContent = "-";
    }

    if (!ab || !ab.baseline) {
      el.eodAbTbody.innerHTML =
        '<tr><td colspan="9" class="empty-cell">구조화 A/B 비교 데이터가 없습니다. 아래 마크다운 원문을 확인하세요.</td></tr>';
    } else {
      const fmtPf = (v) => (v === null || v === undefined ? "∞" : Number(v).toFixed(2));
      const rowHtml = (name, splitLabel, m, deltaKrw, gateHtml) => {
        if (!m) return "";
        const deltaHtml =
          deltaKrw === null || deltaKrw === undefined
            ? "-"
            : `<span class="${pnlClass(deltaKrw)}">${esc(fmtSignedKrw(deltaKrw))}</span>`;
        return `
          <tr>
            <td>${name}</td>
            <td>${esc(splitLabel)}</td>
            <td class="num">${m.trade_count ?? 0}</td>
            <td class="num">${(Number(m.win_rate_pct) || 0).toFixed(1)}%</td>
            <td class="num ${pnlClass(m.net_pnl_krw)}">${esc(fmtSignedKrw(m.net_pnl_krw))}</td>
            <td class="num">${deltaHtml}</td>
            <td class="num">${esc(fmtPf(m.profit_factor))}</td>
            <td class="num">${(Number(m.max_drawdown_pct) || 0).toFixed(2)}%</td>
            <td>${gateHtml}</td>
          </tr>
        `;
      };

      const rows = [
        rowHtml(
          "<strong>Baseline</strong>",
          "Train (70%)",
          ab.baseline.train,
          null,
          ab.baseline_regression_passed
            ? '<span class="badge badge-pass">REG PASS</span>'
            : '<span class="badge badge-reject">REG FAIL</span>'
        ),
        rowHtml("<strong>Baseline</strong>", "Val (30%)", ab.baseline.val, null, "-"),
      ];
      (ab.candidates || []).forEach((cand) => {
        if (!cand.evaluated) return;
        const label = cand.is_winner
          ? `<strong>${esc(cand.name)}</strong> <span class="badge badge-accepted">WINNER</span>`
          : esc(cand.name);
        const gateHtml = cand.passed_gate
          ? '<span class="badge badge-pass">PASS</span>'
          : `<span class="badge badge-reject" title="${esc((cand.gate_reasons || []).join(", "))}">REJECT</span>`;
        rows.push(rowHtml(label, "Train (70%)", cand.train, cand.train_pnl_delta_krw, "-"));
        rows.push(rowHtml(label, "Val (30%)", cand.val, cand.val_pnl_delta_krw, gateHtml));
      });
      el.eodAbTbody.innerHTML = rows.join("");
    }

    // Candidates cards
    const cands = ab && Array.isArray(ab.candidates) ? ab.candidates : [];
    el.eodCandCount.textContent = `${cands.length}건`;
    if (cands.length === 0) {
      el.eodCandidatesContainer.innerHTML =
        data.winner_diff
          ? `<div class="candidate-card">${renderDiffHtml(data.winner_diff)}</div>`
          : '<div class="empty-card">후보 상세 데이터가 없습니다.</div>';
    } else {
      el.eodCandidatesContainer.innerHTML = cands
        .map((c) => {
          const hbBadge = c.hard_bound_accepted
            ? '<span class="badge badge-pass">하드바운드 통과</span>'
            : '<span class="badge badge-reject">하드바운드 탈락</span>';
          const gateBadge = c.evaluated
            ? c.passed_gate
              ? '<span class="badge badge-accepted">GATE PASS</span>'
              : '<span class="badge badge-no-change">GATE REJECT</span>'
            : "";
          const reasonsTxt =
            !c.hard_bound_accepted && (c.hard_bound_rejection_reasons || []).length
              ? `<p class="neg-val"><strong>차단 사유:</strong> ${esc(c.hard_bound_rejection_reasons.join(", "))}</p>`
              : c.evaluated && !c.passed_gate && (c.gate_reasons || []).length
                ? `<p class="muted-note"><strong>미달 사유:</strong> ${esc(c.gate_reasons.join(" · "))}</p>`
                : "";
          return `
            <article class="candidate-card">
              <div class="candidate-top">
                <strong class="num">${esc(c.name)}</strong>
                <div>${hbBadge} ${gateBadge}</div>
              </div>
              <div class="candidate-body">
                <p><strong>가설:</strong> ${esc(c.hypothesis || "-")}</p>
                <p><strong>기대 효과:</strong> ${esc(c.expected_effect || "-")}</p>
                ${reasonsTxt}
                ${renderDiffHtml(c.yaml_diff)}
              </div>
            </article>
          `;
        })
        .join("");
    }

    el.eodRawMd.textContent = detail.markdown || "(마크다운 원문 없음)";
  }

  // --- Tab 3: Analytics & Position Timeline Drawer ---

  async function loadAnalytics(days) {
    analyticsDays = days;
    document.querySelectorAll(".btn-filter").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.days) === days);
    });
    try {
      const res = await fetch(`/api/analytics?days=${encodeURIComponent(days)}&limit=50`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      renderAnalytics(await res.json());
    } catch (err) {
      showToast(`분석 데이터 조회 실패: ${err.message}`, "error");
    }
  }

  function renderAnalytics(data) {
    const s = data.summary || {};
    el.analyticsSummaryInline.textContent =
      `거래 ${s.total_trades ?? 0}건 · 승률 ${(Number(s.win_rate_pct) || 0).toFixed(1)}% · Net ${fmtSignedKrw(s.net_pnl_krw)}`;

    const groups = Array.isArray(data.by_source_group) ? data.by_source_group : [];
    el.analyticsSourceGroups.innerHTML = groups
      .map(
        (g) => `
        <div class="group-chip num">
          <strong>${esc(g.label)}:</strong> ${g.trade_count}건 · 승률 ${(Number(g.win_rate_pct) || 0).toFixed(1)}% ·
          <span class="${pnlClass(g.net_pnl_krw)}">${esc(fmtSignedKrw(g.net_pnl_krw))}</span>
        </div>`
      )
      .join("");

    const sources = Array.isArray(data.by_detection_source) ? data.by_detection_source : [];
    el.analyticsSourceCount.textContent = `${sources.length}개`;
    el.analyticsSourceTbody.innerHTML = sources.length
      ? sources
          .map(
            (r) => `
          <tr>
            <td>${esc(r.detection_source)}</td>
            <td><span class="badge badge-source">${esc(r.source_category)}</span></td>
            <td class="num">${r.trade_count}</td>
            <td class="num">${(Number(r.win_rate_pct) || 0).toFixed(1)}%</td>
            <td class="num ${pnlClass(r.gross_pnl_krw)}">${esc(fmtSignedKrw(r.gross_pnl_krw))}</td>
            <td class="num ${pnlClass(r.net_pnl_krw)}">${esc(fmtSignedKrw(r.net_pnl_krw))}</td>
            <td class="num">${(Number(r.avg_hold_seconds) || 0).toFixed(1)}s</td>
          </tr>`
          )
          .join("")
      : '<tr><td colspan="7" class="empty-cell">조회 데이터가 없습니다.</td></tr>';

    const exits = Array.isArray(data.by_exit_reason) ? data.by_exit_reason : [];
    el.analyticsExitCount.textContent = `${exits.length}개`;
    el.analyticsExitTbody.innerHTML = exits.length
      ? exits
          .map(
            (r) => `
          <tr>
            <td><strong class="num">${esc(r.exit_reason)}</strong></td>
            <td class="num">${r.trade_count}</td>
            <td class="num">${(Number(r.win_rate_pct) || 0).toFixed(1)}%</td>
            <td class="num ${pnlClass(r.gross_pnl_krw)}">${esc(fmtSignedKrw(r.gross_pnl_krw))}</td>
            <td class="num ${pnlClass(r.net_pnl_krw)}">${esc(fmtSignedKrw(r.net_pnl_krw))}</td>
            <td class="num">${(Number(r.avg_hold_seconds) || 0).toFixed(1)}s</td>
          </tr>`
          )
          .join("")
      : '<tr><td colspan="6" class="empty-cell">조회 데이터가 없습니다.</td></tr>';

    const positions = Array.isArray(data.recent_positions) ? data.recent_positions : [];
    el.analyticsPosCount.textContent = `${positions.length}건`;
    el.analyticsPositionsTbody.innerHTML = positions.length
      ? positions
          .map(
            (p) => `
          <tr class="clickable-row" data-position-id="${esc(p.id)}" title="클릭하여 LLM 판단 타임라인 보기">
            <td class="num">${esc(p.closed_at_kst || "-")}</td>
            <td class="num"><strong>${esc(p.symbol)}</strong></td>
            <td>${esc(p.detection_source)}</td>
            <td class="num">${fmtNum(p.entry_price)}원</td>
            <td class="num">${p.exit_price !== null ? `${fmtNum(p.exit_price)}원` : "-"}</td>
            <td class="num">${fmtNum(p.qty)}주</td>
            <td class="num">${(Number(p.hold_seconds) || 0).toFixed(1)}s</td>
            <td><span class="badge badge-hold">${esc(p.exit_reason)}</span></td>
            <td class="num ${pnlClass(p.realized_pnl_krw)}">${esc(fmtSignedKrw(p.realized_pnl_krw))}</td>
            <td class="num ${pnlClass(p.realized_pnl_pct)}">${esc(fmtSignedPct(p.realized_pnl_pct))}</td>
          </tr>`
          )
          .join("")
      : '<tr><td colspan="10" class="empty-cell">종료 포지션 기록이 없습니다.</td></tr>';

    el.analyticsPositionsTbody.querySelectorAll(".clickable-row").forEach((tr) => {
      tr.addEventListener("click", () => openPositionTimeline(tr.dataset.positionId));
    });

    const blocked = Array.isArray(data.top_blocked_signals) ? data.top_blocked_signals : [];
    el.analyticsBlockedCount.textContent = `${blocked.length}건 (Top 10)`;
    el.analyticsBlockedTbody.innerHTML = blocked.length
      ? blocked
          .map(
            (b) => `
          <tr>
            <td><span class="badge badge-warn">${esc(b.block_key)}</span></td>
            <td class="num">${fmtNum(b.count)}</td>
            <td class="num">${fmtNum(b.symbol_count)}</td>
            <td class="num">${b.avg_vwap_gap_pct !== null ? esc(fmtSignedPct(b.avg_vwap_gap_pct)) : "-"}</td>
            <td class="num">${b.avg_buy_ratio_10s !== null ? `${(Number(b.avg_buy_ratio_10s) * 100).toFixed(1)}%` : "-"}</td>
            <td class="num">${b.avg_exec_strength_10s !== null ? `${Number(b.avg_exec_strength_10s).toFixed(1)}%` : "-"}</td>
            <td class="num">${esc(b.last_seen_at_kst || "-")}</td>
            <td class="wrap-cell">${esc(b.sample_reason || "-")}</td>
          </tr>`
          )
          .join("")
      : '<tr><td colspan="8" class="empty-cell">차단 시그널 기록이 없습니다.</td></tr>';
  }

  function openTimelineDrawer() {
    if (el.timelineBackdrop) {
      el.timelineBackdrop.hidden = false;
      el.timelineBackdrop.classList.remove("hidden");
      el.timelineBackdrop.classList.add("is-open");
      el.timelineBackdrop.setAttribute("aria-hidden", "false");
    }
    if (el.timelineDrawer) {
      el.timelineDrawer.hidden = false;
      el.timelineDrawer.classList.remove("hidden");
      el.timelineDrawer.classList.add("is-open");
      el.timelineDrawer.setAttribute("aria-hidden", "false");
    }
    document.body.classList.add("drawer-open");
  }

  function closeTimelineDrawer() {
    if (el.timelineBackdrop) {
      el.timelineBackdrop.classList.remove("is-open");
      el.timelineBackdrop.classList.add("hidden");
      el.timelineBackdrop.hidden = true;
      el.timelineBackdrop.setAttribute("aria-hidden", "true");
    }
    if (el.timelineDrawer) {
      el.timelineDrawer.classList.remove("is-open");
      el.timelineDrawer.classList.add("hidden");
      el.timelineDrawer.hidden = true;
      el.timelineDrawer.setAttribute("aria-hidden", "true");
    }
    document.body.classList.remove("drawer-open");
  }

  async function openPositionTimeline(positionId) {
    if (!positionId) return;
    try {
      const res = await fetch(`/api/positions/${encodeURIComponent(positionId)}/timeline`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      renderTimelineDrawer(data);
      openTimelineDrawer();
    } catch (err) {
      showToast(`타임라인 조회 실패: ${err.message}`, "error");
    }
  }

  function renderTimelineDrawer(data) {
    const pos = data.position || {};
    const win = data.window || {};
    el.timelineTitle.textContent = `${pos.symbol || "-"} LLM 판단 타임라인 (#${pos.id ?? "-"})`;
    el.timelineSubtitle.textContent = `KST ${win.start_kst || "-"} ~ ${win.end_kst || "-"}`;

    el.timelinePositionSummary.innerHTML = [
      ["진입가", `${fmtNum(pos.entry_price)}원`, ""],
      ["청산가", pos.exit_price !== null ? `${fmtNum(pos.exit_price)}원` : "-", ""],
      ["수량", `${fmtNum(pos.qty)}주`, ""],
      ["청산 사유", pos.exit_reason || pos.status || "-", ""],
      ["Net 손익", fmtSignedKrw(pos.realized_pnl_krw), pnlClass(pos.realized_pnl_krw)],
      ["보유시간", `${(Number(pos.hold_seconds) || 0).toFixed(1)}s`, ""],
    ]
      .map(
        ([label, val, cls]) => `
        <div class="pos-stat">
          <span>${esc(label)}</span>
          <strong class="num ${cls}">${esc(val)}</strong>
        </div>`
      )
      .join("");

    const decs = Array.isArray(data.decisions) ? data.decisions : [];
    el.timelineDecisions.innerHTML = decs.length
      ? decs
          .map((d) => {
            const act = String(d.action || "HOLD").toUpperCase();
            const actCls = act === "BUY" ? "badge-buy" : act === "SELL" ? "badge-sell" : "badge-hold";
            const phaseCls =
              d.phase === "BEFORE_ENTRY"
                ? "phase-before"
                : d.phase === "AFTER_EXIT"
                  ? "phase-after"
                  : "";
            const m = d.snapshot_metrics || {};
            const riskHtml = d.risk_approved
              ? '<span class="risk-ok">승인</span>'
              : `<span class="risk-reject">${esc(d.risk_reject_reason || "거부")}</span>`;
            return `
              <div class="timeline-item ${phaseCls}">
                <div class="timeline-item-top">
                  <div>
                    <strong class="num">${esc(d.time_kst || "-")}</strong>
                    <span class="badge badge-hold">${esc(d.phase)}</span>
                    <span class="meta-chip">${esc(d.trigger_type)}</span>
                  </div>
                  <div>
                    <span class="badge ${actCls}">${esc(act)}</span>
                    <span class="num">conf ${(Number(d.confidence) || 0).toFixed(2)}</span>
                    ${riskHtml}
                  </div>
                </div>
                <div>${esc(d.reason || "-")}</div>
                <div class="timeline-metrics num">
                  <span>vwap_gap: ${m.vwap_gap_pct !== null && m.vwap_gap_pct !== undefined ? esc(fmtSignedPct(m.vwap_gap_pct)) : "-"}</span>
                  <span>buy_ratio_10s: ${m.buy_ratio_10s !== null && m.buy_ratio_10s !== undefined ? `${(Number(m.buy_ratio_10s) * 100).toFixed(1)}%` : "-"}</span>
                  <span>str_10s: ${m.str_10s !== null && m.str_10s !== undefined ? `${Number(m.str_10s).toFixed(1)}%` : "-"}</span>
                  <span>bid_ask_ratio_5: ${m.bid_ask_ratio_5 !== null && m.bid_ask_ratio_5 !== undefined ? Number(m.bid_ask_ratio_5).toFixed(2) : "-"}</span>
                </div>
              </div>
            `;
          })
          .join("")
      : '<div class="empty-card">해당 시간 구간 내 LLM 판단 기록이 없습니다.</div>';

    const fills = Array.isArray(data.fills) ? data.fills : [];
    el.timelineFills.innerHTML = fills.length
      ? `
        <table class="data-table">
          <thead>
            <tr>
              <th>시각(KST)</th>
              <th>구분</th>
              <th class="num">체결가</th>
              <th class="num">수량</th>
              <th class="num">슬리피지(bps)</th>
              <th class="num">수수료+세금</th>
            </tr>
          </thead>
          <tbody>
            ${fills
              .map(
                (f) => `
              <tr>
                <td class="num">${esc(f.time_kst)}</td>
                <td><span class="badge ${f.side === "BUY" ? "badge-buy" : "badge-sell"}">${esc(f.side)}</span></td>
                <td class="num">${fmtNum(f.fill_price)}원</td>
                <td class="num">${fmtNum(f.fill_qty)}주</td>
                <td class="num">${Number(f.slippage_bps || 0).toFixed(2)}</td>
                <td class="num">${fmtKrw((Number(f.fee_krw) || 0) + (Number(f.tax_krw) || 0))}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>`
      : '<div class="empty-card">체결 기록이 없습니다.</div>';
  }

  // --- Shared Fetch & Control Handlers ---

  async function postJson(url, bodyObj) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: bodyObj !== undefined ? JSON.stringify(bodyObj) : "{}",
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }
    return data;
  }

  el.btnPauseBuys.addEventListener("click", async () => {
    el.btnPauseBuys.disabled = true;
    try {
      const data = await postJson("/api/control/pause-buys", { paused: !currentPaused });
      showToast(data.message || "신규 매수 상태가 변경되었습니다.", "ok");
    } catch (err) {
      showToast(`일시정지 전환 실패: ${err.message}`, "error");
    } finally {
      el.btnPauseBuys.disabled = false;
    }
  });

  el.btnPanicClose.addEventListener("click", async () => {
    if (!window.confirm("보유 중인 모든 포지션을 시장가로 즉시 청산하시겠습니까?")) {
      return;
    }
    el.btnPanicClose.disabled = true;
    try {
      const data = await postJson("/api/control/panic-close");
      const count = data.closed_requested ?? 0;
      const syms = Array.isArray(data.symbols) && data.symbols.length ? ` (${data.symbols.join(", ")})` : "";
      showToast(`긴급 시장가 청산 요청 완료: ${count}종목${syms}`, "ok");
    } catch (err) {
      showToast(`긴급 청산 실패: ${err.message}`, "error");
    } finally {
      el.btnPanicClose.disabled = false;
    }
  });

  el.btnExportCsv.addEventListener("click", async () => {
    el.btnExportCsv.disabled = true;
    try {
      const data = await postJson("/api/control/export-csv");
      showToast(`CSV 일지 내보내기 완료: ${data.path} (${data.row_count ?? 0}건)`, "ok");
    } catch (err) {
      showToast(`CSV 내보내기 실패: ${err.message}`, "error");
    } finally {
      el.btnExportCsv.disabled = false;
    }
  });

  el.btnRunOptimizer.addEventListener("click", async () => {
    el.btnRunOptimizer.disabled = true;
    try {
      const provider = el.optProvider.value || "gemini";
      const maxFiles = Math.max(0, parseInt(el.optMaxFiles.value || "0", 10) || 0);
      const res = await postJson("/api/optimizer/run", {
        dry_run: true,
        provider,
        max_files: maxFiles,
      });
      renderOptimizerStatus(res);
      showToast("EOD 분석(Dry-Run)을 백그라운드에서 시작했습니다.", "ok");
    } catch (err) {
      showToast(`EOD 실행 실패: ${err.message}`, "error");
      pollOptimizerStatus();
    }
  });

  el.btnRefreshReports.addEventListener("click", () => loadReports(false));
  el.btnRefreshAnalytics.addEventListener("click", () => loadAnalytics(analyticsDays));
  document.querySelectorAll(".btn-filter").forEach((btn) => {
    btn.addEventListener("click", () => loadAnalytics(Number(btn.dataset.days) || 7));
  });

  if (el.btnCloseTimeline) {
    el.btnCloseTimeline.addEventListener("click", closeTimelineDrawer);
  }
  if (el.timelineBackdrop) {
    el.timelineBackdrop.addEventListener("click", closeTimelineDrawer);
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeTimelineDrawer();
  });

  async function fetchInitialState() {
    try {
      const res = await fetch("/api/state");
      if (res.ok) {
        renderAll(await res.json());
      }
    } catch {
      // SSE will recover automatically
    }
  }

  function connectSSE() {
    if (typeof EventSource === "undefined") {
      setInterval(fetchInitialState, 1000);
      return;
    }
    const source = new EventSource("/api/stream");
    source.onopen = () => {
      el.sseDot.className = "brand-dot connected";
    };
    source.addEventListener("state", (event) => {
      el.sseDot.className = "brand-dot connected";
      try {
        renderAll(JSON.parse(event.data));
      } catch {
        // Ignore malformed frame
      }
    });
    source.onerror = () => {
      el.sseDot.className = "brand-dot disconnected";
    };
  }

  closeTimelineDrawer();
  fetchInitialState();
  connectSSE();
  // Avoid unused lint warnings while keeping lazy flags ready for tab hooks
  void eodLoadedOnce;
  void analyticsLoadedOnce;
})();
