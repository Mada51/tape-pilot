"use strict";

(() => {
  const el = {
    sseDot: document.getElementById("sse-dot"),
    badgeMode: document.getElementById("badge-mode"),
    badgePreset: document.getElementById("badge-preset"),
    wsStatus: document.getElementById("ws-status"),
    topologyInfo: document.getElementById("topology-info"),
    activeConditions: document.getElementById("active-conditions"),
    llmInfo: document.getElementById("llm-info"),
    circuitBreaker: document.getElementById("circuit-breaker"),
    metricCash: document.getElementById("metric-cash"),
    metricRealized: document.getElementById("metric-realized"),
    metricUnrealized: document.getElementById("metric-unrealized"),
    metricReturn: document.getElementById("metric-return"),
    btnPauseBuys: document.getElementById("btn-pause-buys"),
    btnPanicClose: document.getElementById("btn-panic-close"),
    btnExportCsv: document.getElementById("btn-export-csv"),
    summaryInline: document.getElementById("summary-inline"),
    lastUpdated: document.getElementById("last-updated"),
    toast: document.getElementById("toast"),
    watchlistCount: document.getElementById("watchlist-count"),
    watchlistTbody: document.getElementById("watchlist-tbody"),
    positionsCount: document.getElementById("positions-count"),
    positionsContainer: document.getElementById("positions-container"),
    decisionsCount: document.getElementById("decisions-count"),
    decisionsTbody: document.getElementById("decisions-tbody"),
  };

  let toastTimer = null;
  let currentPaused = false;

  function esc(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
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
    const n = Number(num) || 0;
    const prefix = n > 0 ? "+" : "";
    return `${prefix}${n.toFixed(digits)}%`;
  }

  function pnlClass(num) {
    const n = Number(num) || 0;
    if (n > 0) return "pos-val";
    if (n < 0) return "neg-val";
    return "neutral-val";
  }

  function fmtTime(isoStr) {
    if (!isoStr) return "-";
    try {
      const d = new Date(isoStr);
      return d.toLocaleTimeString("ko-KR", { hour12: false });
    } catch {
      return String(isoStr).slice(11, 19);
    }
  }

  function showToast(msg, kind = "ok") {
    el.toast.textContent = msg;
    el.toast.className = `toast ${kind}`;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.toast.classList.add("hidden");
    }, 4500);
  }

  function renderStatus(status, summary) {
    el.badgeMode.textContent = (status.mode || "-").toUpperCase();
    el.badgePreset.textContent = (status.preset || "-").toUpperCase();

    if (status.ws_connected) {
      el.wsStatus.textContent = "WS: 연결됨";
      el.wsStatus.className = "meta-chip ok";
    } else if (status.mode === "replay") {
      el.wsStatus.textContent = "WS: 오프라인 리플레이";
      el.wsStatus.className = "meta-chip";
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
    if (status.using_fallback) {
      el.activeConditions.textContent = "조건식: FALLBACK 감시";
      el.activeConditions.className = "meta-chip warn";
    } else {
      el.activeConditions.textContent = `조건식: ${conds.length ? conds.join(", ") : "없음"}`;
      el.activeConditions.className = conds.length ? "meta-chip ok" : "meta-chip";
    }

    el.llmInfo.textContent = `LLM: ${status.llm_provider || "-"} (${status.llm_model || "-"})`;

    if (status.circuit_breaker_tripped) {
      el.circuitBreaker.textContent = `서킷브레이커 발동 (${status.daily_max_loss_pct}%)`;
      el.circuitBreaker.className = "meta-chip danger";
    } else {
      el.circuitBreaker.textContent = `서킷브레이커: 정상 (한도 ${status.daily_max_loss_pct}%)`;
      el.circuitBreaker.className = "meta-chip ok";
    }

    el.metricCash.textContent = fmtKrw(status.available_cash_krw);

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
    el.lastUpdated.textContent = `갱신 ${fmtTime(status.updated_at)}`;
  }

  function renderWatchlist(watchlist) {
    const rows = Array.isArray(watchlist) ? watchlist : [];
    el.watchlistCount.textContent = `${rows.length}종목`;
    if (rows.length === 0) {
      el.watchlistTbody.innerHTML =
        '<tr><td colspan="9" class="empty-cell">감시 종목이 없습니다.</td></tr>';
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
          ? `<span class="badge badge-trailing">트레일링 활성 (-${Number(p.trailing_stop_pct || 0).toFixed(1)}%)</span>`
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
            <td class="num">${esc(fmtTime(d.timestamp))}</td>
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

  fetchInitialState();
  connectSSE();
})();
