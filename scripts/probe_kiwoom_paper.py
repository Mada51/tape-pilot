#!/usr/bin/env python3
"""Kiwoom Paper Account Smoke Probe (scripts/probe_kiwoom_paper.py).

Runs a read-only end-to-end probe against the Kiwoom mock/paper server using `.env`
credentials so every field in `docs/kiwoom_api_spec/TODO_SPEC_CHECKLIST.md` can be
verified directly against real JSON responses:

  1. POST /oauth2/token            (OAuth token issuance)
  2. POST /api/dostk/acnt kt00001  (예수금 / 계좌조회)
  3. POST /api/dostk/acnt kt00018  (계좌평가잔고내역)
  4. POST /api/dostk/rkinfo ka10032 (거래대금 상위)
  5. WebSocket LOGIN -> REG 005930 (0B/0D) -> receive 3 packets & exit

All tokens, API keys, and account numbers are masked before printing to stdout.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, TextIO

import httpx
import websockets

# Allow running directly as `python scripts/probe_kiwoom_paper.py` without editable install
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from tape_pilot.config import AppSettings, BotMode, MarketDataSource  # noqa: E402
from tape_pilot.kiwoom.exceptions import ReadOnlyClientError  # noqa: E402
from tape_pilot.kiwoom.schemas import (  # noqa: E402
    PATH_ACCOUNT,
    PATH_MRKCOND,
    PATH_OAUTH_TOKEN,
    PATH_ORDER,
    PATH_RANKING,
    PATH_SECT,
    PATH_STKINFO,
    TR_ACCOUNT_DEPOSIT,
    TR_ACCOUNT_HOLDINGS,
    TR_ORDER_AMEND,
    TR_ORDER_BUY,
    TR_ORDER_CANCEL,
    TR_ORDER_SELL,
    TR_PROGRAM_STATUS,
    TR_RANKING_TRADING_VALUE,
    TR_SECTOR_INDEX,
    TR_SECTOR_PROGRAM,
    TR_STOCK_BASIC_INFO,
    TR_SYMBOL_PROGRAM_TREND,
    WS_TR_ORDERBOOK,
    WS_TR_TRADE,
    build_account_deposit_payload,
    build_account_holdings_payload,
    build_program_status_payload,
    build_sector_index_payload,
    build_sector_program_payload,
    build_stock_basic_info_payload,
    build_symbol_program_trend_payload,
    build_trading_value_ranking_payload,
    build_ws_condition_list_frame,
    build_ws_login_frame,
    build_ws_register_frame,
    is_success_return_code,
    normalize_kiwoom_numeric_str,
    normalize_symbol,
    parse_signed_million_krw,
    parse_ws_condition_list,
    parse_ws_orderbook,
    parse_ws_trade_tick,
)

_BLOCKED_PROBE_TRS = frozenset(
    {TR_ORDER_BUY, TR_ORDER_SELL, TR_ORDER_AMEND, TR_ORDER_CANCEL}
)

_KST = timezone(timedelta(hours=9))

MASK_PLACEHOLDER = "***MASKED***"

_SENSITIVE_KEY_TOKENS = (
    "token",
    "secret",
    "appkey",
    "app_key",
    "apikey",
    "api_key",
    "authorization",
    "password",
    "passwd",
    "pwd",
    "acnt",
    "acct",
    "account",
    "cano",
    "acno",
    "계좌",
)


def _is_sensitive_key(key: str) -> bool:
    lowered = key.strip().lower()
    return any(tok in lowered for tok in _SENSITIVE_KEY_TOKENS)


def _scrub_secret_substrings(text: str, secret_values: tuple[str, ...]) -> str:
    scrubbed = text
    for secret in secret_values:
        if secret and secret in scrubbed:
            scrubbed = scrubbed.replace(secret, MASK_PLACEHOLDER)
    return scrubbed


def mask_sensitive_data(
    obj: Any,
    *,
    secret_values: Iterable[str] = (),
    max_list_items: int | None = None,
) -> Any:
    """Recursively mask sensitive keys and any exact secret substrings in JSON objects."""
    secrets_tuple = tuple(sorted({s.strip() for s in secret_values if s and len(s.strip()) >= 4}, key=len, reverse=True))

    def _walk(node: Any) -> Any:
        if isinstance(node, dict):
            masked_dict: dict[str, Any] = {}
            for k, v in node.items():
                key_str = str(k)
                if _is_sensitive_key(key_str):
                    masked_dict[key_str] = MASK_PLACEHOLDER
                else:
                    masked_dict[key_str] = _walk(v)
            return masked_dict
        if isinstance(node, list):
            items = node if max_list_items is None else node[:max_list_items]
            return [_walk(item) for item in items]
        if isinstance(node, str):
            return _scrub_secret_substrings(node, secrets_tuple)
        return node

    return _walk(obj)


def summarize_json_payload(
    data: Any,
    *,
    secret_values: Iterable[str] = (),
    max_list_items: int = 1,
) -> dict[str, Any]:
    """Build a concise, masked summary of keys and sample values for checklist verification."""
    masked = mask_sensitive_data(data, secret_values=secret_values, max_list_items=max_list_items)
    if not isinstance(data, dict):
        return {"type": type(data).__name__, "sample": masked}

    list_fields: dict[str, Any] = {}
    for k, v in data.items():
        if isinstance(v, list):
            sample_keys = sorted(v[0].keys()) if v and isinstance(v[0], dict) else []
            list_fields[str(k)] = {
                "count": len(v),
                "sample_item_keys": sample_keys,
            }

    return {
        "top_level_keys": sorted(str(k) for k in data),
        "return_code": data.get("return_code"),
        "return_msg": mask_sensitive_data(data.get("return_msg"), secret_values=secret_values),
        "list_fields": list_fields,
        "masked_sample": masked,
    }


def _emit(out: TextIO, title: str, payload: Any) -> None:
    out.write(f"\n{'=' * 72}\n")
    out.write(f"[PROBE] {title}\n")
    out.write(f"{'=' * 72}\n")
    out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    out.flush()


async def _post_rest_probe(
    *,
    http: httpx.AsyncClient,
    base_url: str,
    path: str,
    api_id: str,
    token: str,
    payload: dict[str, Any],
    secrets: list[str],
    out: TextIO,
    label: str,
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    norm_path = path.strip().rstrip("/").lower()
    if api_id.strip().lower() in _BLOCKED_PROBE_TRS or norm_path == PATH_ORDER or norm_path.startswith(f"{PATH_ORDER}/"):
        raise ReadOnlyClientError(
            f"probe_kiwoom_paper.py refuses order/mutation call api_id={api_id!r}, path={path!r}"
        )
    url = path if http.base_url.host else f"{base_url.rstrip('/')}{path}"
    headers = {
        "api-id": api_id,
        "authorization": f"Bearer {token}",
        "Content-Type": "application/json;charset=UTF-8",
    }
    try:
        response = await http.post(url, json=payload, headers=headers)
        try:
            body: Any = response.json()
        except ValueError:
            body = {"raw_text": response.text[:300]}
        summary: dict[str, Any] = {
            "http_status": response.status_code,
            "api_id": api_id,
            "path": path,
            "request_payload": payload,
            "response": summarize_json_payload(body, secret_values=secrets, max_list_items=2),
        }
        if extra_fields:
            summary.update(extra_fields)
        if api_id == TR_SECTOR_PROGRAM and isinstance(body, dict):
            raw_arb = normalize_kiwoom_numeric_str(body.get("dfrt_trst_netprps_amt"))
            raw_non_arb = normalize_kiwoom_numeric_str(body.get("ndiffpro_trst_netprps_amt"))
            summary["parsed_ka10010_krw"] = {
                "arb_net_buy_krw": parse_signed_million_krw(raw_arb) if raw_arb else None,
                "non_arb_net_buy_krw": (
                    parse_signed_million_krw(raw_non_arb) if raw_non_arb else None
                ),
            }
    except httpx.HTTPError as exc:
        summary = {
            "api_id": api_id,
            "path": path,
            "error": str(exc),
        }
    _emit(out, label, summary)
    return summary


async def _probe_websocket(
    *,
    ws_url: str,
    token: str,
    symbol: str,
    target_condition: str,
    target_packets: int,
    ws_timeout_seconds: float,
    secrets: list[str],
    out: TextIO,
    ws_connect_fn: Callable[..., Any] = websockets.connect,
) -> dict[str, Any]:
    norm_symbol = normalize_symbol(symbol)
    collected: list[dict[str, Any]] = []
    login_reply: dict[str, Any] = {}
    condition_map: dict[str, str] = {}
    ping_echoed = 0

    try:
        async with ws_connect_fn(ws_url, ping_interval=20.0) as ws:
            # 1. LOGIN and strictly wait for return_code == 0 / "0" before CNSRLST / REG
            await ws.send(json.dumps(build_ws_login_frame(token), ensure_ascii=False))

            async def _wait_for_trnm(expected_trnm: str) -> dict[str, Any]:
                nonlocal ping_echoed
                while True:
                    raw = await ws.recv()
                    text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                    frame = json.loads(text)
                    trnm = str(frame.get("trnm", "")).upper()
                    if trnm == "PING":
                        await ws.send(text)
                        ping_echoed += 1
                        continue
                    if trnm == expected_trnm or (expected_trnm == "LOGIN" and trnm == ""):
                        return frame

            login_reply = await asyncio.wait_for(_wait_for_trnm("LOGIN"), timeout=10.0)
            _emit(
                out,
                "Step 5-A: WebSocket LOGIN Response",
                summarize_json_payload(login_reply, secret_values=secrets),
            )
            if not is_success_return_code(login_reply.get("return_code")):
                return {
                    "login_ok": False,
                    "condition_found": False,
                    "condition_seq": None,
                    "packets_received": 0,
                    "ping_echoed": ping_echoed,
                }

            # 2. CNSRLST: list paper account HTS condition search formulas & locate target seq
            await ws.send(json.dumps(build_ws_condition_list_frame(), ensure_ascii=False))
            try:
                cnsrlst_reply = await asyncio.wait_for(_wait_for_trnm("CNSRLST"), timeout=10.0)
                condition_map = parse_ws_condition_list(cnsrlst_reply)
                matched_seq = condition_map.get(target_condition)
                _emit(
                    out,
                    f"Step 5-B: WebSocket CNSRLST Condition List (target={target_condition})",
                    {
                        "target_condition": target_condition,
                        "found": matched_seq is not None,
                        "matched_seq": matched_seq,
                        "condition_count": len(condition_map),
                        "conditions": condition_map,
                        "raw_summary": summarize_json_payload(
                            cnsrlst_reply, secret_values=secrets, max_list_items=10
                        ),
                    },
                )
            except TimeoutError:
                matched_seq = None
                _emit(
                    out,
                    "Step 5-B: WebSocket CNSRLST Timeout",
                    {"target_condition": target_condition, "found": False, "matched_seq": None},
                )

            # 3. REG target symbol for 0B (체결) and 0D (호가)
            reg_frame = build_ws_register_frame(
                tr_types=[WS_TR_TRADE, WS_TR_ORDERBOOK],
                symbols=[norm_symbol],
                grp_no="1",
                refresh="1",
            )
            await ws.send(json.dumps(reg_frame, ensure_ascii=False))

            # 4. Collect N packets of 0B/0D (echoing any PING verbatim)
            async def _collect_packets() -> None:
                nonlocal ping_echoed
                while len(collected) < target_packets:
                    raw = await ws.recv()
                    text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                    frame = json.loads(text)
                    trnm = str(frame.get("trnm", "")).upper()
                    if trnm == "PING":
                        await ws.send(text)
                        ping_echoed += 1
                        continue
                    if trnm != "REAL":
                        continue
                    for entry in frame.get("data", []):
                        if not isinstance(entry, dict):
                            continue
                        tr_type = str(entry.get("type", "")).strip()
                        if tr_type not in (WS_TR_TRADE, WS_TR_ORDERBOOK):
                            continue
                        item = str(entry.get("item", "")).strip()
                        values = (
                            entry.get("values") if isinstance(entry.get("values"), dict) else {}
                        )
                        parsed_preview: Any = None
                        if tr_type == WS_TR_TRADE:
                            tick = parse_ws_trade_tick(item, values)
                            parsed_preview = tick.model_dump(mode="json") if tick else None
                        elif tr_type == WS_TR_ORDERBOOK:
                            ob = parse_ws_orderbook(item, values)
                            parsed_preview = ob.model_dump(mode="json") if ob else None

                        packet_summary = {
                            "packet_index": len(collected) + 1,
                            "tr_type": tr_type,
                            "raw_item": item,
                            "normalized_symbol": normalize_symbol(item),
                            "fid_keys": sorted(str(k) for k in values),
                            "masked_values": mask_sensitive_data(values, secret_values=secrets),
                            "parsed_preview": parsed_preview,
                        }
                        collected.append(packet_summary)
                        _emit(
                            out,
                            f"Step 5-C: WS Packet {len(collected)}/{target_packets} ({tr_type})",
                            packet_summary,
                        )
                        if len(collected) >= target_packets:
                            break

            try:
                await asyncio.wait_for(_collect_packets(), timeout=ws_timeout_seconds)
            except TimeoutError:
                _emit(
                    out,
                    "Step 5-C: WS Timeout (장외 시간이거나 체결/호가 미발생)",
                    {
                        "symbol": norm_symbol,
                        "packets_received": len(collected),
                        "target_packets": target_packets,
                        "timeout_seconds": ws_timeout_seconds,
                    },
                )
    except Exception as exc:
        _emit(out, "Step 5: WebSocket Error", {"ws_url": ws_url, "error": str(exc)})
        return {"login_ok": False, "packets_received": len(collected), "error": str(exc)}

    return {
        "login_ok": True,
        "condition_map": condition_map,
        "condition_found": target_condition in condition_map,
        "condition_seq": condition_map.get(target_condition),
        "packets_received": len(collected),
        "ping_echoed": ping_echoed,
        "packets": collected,
    }


async def run_probe(
    *,
    settings: AppSettings,
    symbol: str = "005930",
    target_condition: str = "TAPE_EARLY_BREAK",
    target_packets: int = 3,
    ws_timeout_seconds: float = 20.0,
    data_source: str | MarketDataSource = MarketDataSource.PAPER,
    http_client: httpx.AsyncClient | None = None,
    ws_connect_fn: Callable[..., Any] = websockets.connect,
    out: TextIO = sys.stdout,
) -> dict[str, Any]:
    """Execute read-only Kiwoom probe for paper account or real_readonly market-data account.

    - `data_source="paper"`: probes mockapi.kiwoom.com (OAuth, kt00001/kt00018/ka10032/ka20001/
      ka10001/ka90008/ka90004/ka10010, WS LOGIN/CNSRLST/0B/0D).
    - `data_source="real_readonly"`: strictly read-only probe against api.kiwoom.com using
      KIWOOM_DATA_APP_KEY/SECRET (OAuth, ka20001/ka10001/ka90008/ka10010, WS LOGIN/CNSRLST/0B/0D;
      ZERO order or account-balance TRs, ZERO 00/04 account streams).
    """
    resolved_source = (
        data_source
        if isinstance(data_source, MarketDataSource)
        else MarketDataSource(str(data_source).strip().lower())
    )
    if settings.bot_mode == BotMode.LIVE:
        raise ValueError(
            "probe_kiwoom_paper.py is restricted to read-only / paper testing; refusing BOT_MODE=live"
        )

    is_real_readonly = resolved_source == MarketDataSource.REAL_READONLY
    if is_real_readonly:
        app_key, app_secret = settings.resolve_data_credentials(MarketDataSource.REAL_READONLY)
        rest_base, ws_url = settings.resolve_data_urls(MarketDataSource.REAL_READONLY)
    else:
        app_key = settings.kiwoom_app_key.get_secret_value().strip()
        app_secret = settings.kiwoom_app_secret.get_secret_value().strip()
        if not app_key or not app_secret:
            raise ValueError("KIWOOM_APP_KEY and KIWOOM_APP_SECRET must be set in .env")
        rest_base = settings.effective_kiwoom_rest_url
        ws_url = settings.effective_kiwoom_ws_url

    # Mask ALL configured credentials (both primary and data keys + account number)
    secrets: list[str] = [app_key, app_secret]
    for extra in (
        settings.kiwoom_app_key.get_secret_value().strip(),
        settings.kiwoom_app_secret.get_secret_value().strip(),
        settings.kiwoom_data_app_key.get_secret_value().strip(),
        settings.kiwoom_data_app_secret.get_secret_value().strip(),
        settings.kiwoom_account_no.get_secret_value().strip(),
    ):
        if extra:
            secrets.append(extra)
            digits_only = extra.replace("-", "")
            if digits_only:
                secrets.append(digits_only)

    owned_http = http_client is None
    pacing_sec = (0.30 if is_real_readonly else 0.55) if owned_http else 0.0
    http = http_client or httpx.AsyncClient(
        base_url=rest_base,
        timeout=settings.kiwoom_http_timeout_seconds,
    )

    async def _pace() -> None:
        if pacing_sec > 0.0:
            await asyncio.sleep(pacing_sec)

    try:
        # Step 1: OAuth Token Issuance
        token_url = PATH_OAUTH_TOKEN if http.base_url.host else f"{rest_base}{PATH_OAUTH_TOKEN}"
        token_resp = await http.post(
            token_url,
            json={
                "grant_type": "client_credentials",
                "appkey": app_key,
                "secretkey": app_secret,
            },
            headers={"Content-Type": "application/json;charset=UTF-8"},
        )
        token_json: dict[str, Any] = token_resp.json()
        access_token = str(token_json.get("token") or token_json.get("access_token") or "").strip()
        if access_token:
            secrets.append(access_token)

        step1 = {
            "data_source": resolved_source.value,
            "read_only": True,
            "rest_base_url": rest_base,
            "ws_url": ws_url,
            "http_status": token_resp.status_code,
            "path": PATH_OAUTH_TOKEN,
            "token_issued": bool(access_token),
            "response": summarize_json_payload(token_json, secret_values=secrets),
        }
        _emit(
            out,
            f"Step 1: OAuth Token Issuance (/oauth2/token, data_source={resolved_source.value})",
            step1,
        )

        if not access_token:
            return {
                "data_source": resolved_source.value,
                "read_only": True,
                "token_ok": False,
                "step1": step1,
            }

        step2: dict[str, Any] | None = None
        step3: dict[str, Any] | None = None
        step4: dict[str, Any] | None = None
        if not is_real_readonly:
            # Step 2: kt00001 (예수금/계좌조회 - paper only)
            await _pace()
            step2 = await _post_rest_probe(
                http=http,
                base_url=rest_base,
                path=PATH_ACCOUNT,
                api_id=TR_ACCOUNT_DEPOSIT,
                token=access_token,
                payload=build_account_deposit_payload(),
                secrets=secrets,
                out=out,
                label="Step 2: Account Deposit (kt00001)",
            )

            # Step 3: kt00018 (계좌평가잔고내역 - paper only)
            await _pace()
            step3 = await _post_rest_probe(
                http=http,
                base_url=rest_base,
                path=PATH_ACCOUNT,
                api_id=TR_ACCOUNT_HOLDINGS,
                token=access_token,
                payload=build_account_holdings_payload(),
                secrets=secrets,
                out=out,
                label="Step 3: Account Holdings (kt00018)",
            )

            # Step 4: ka10032 (거래대금 상위 - paper only)
            await _pace()
            step4 = await _post_rest_probe(
                http=http,
                base_url=rest_base,
                path=PATH_RANKING,
                api_id=TR_RANKING_TRADING_VALUE,
                token=access_token,
                payload=build_trading_value_ranking_payload(),
                secrets=secrets,
                out=out,
                label="Step 4: Top Trading Value Ranking (ka10032)",
            )

        # Step 4-B: Market Regime Probe (ka20001 KOSPI200 + ka10001 KODEX200 069500 proxy)
        await _pace()
        step4b_ka20001 = await _post_rest_probe(
            http=http,
            base_url=rest_base,
            path=PATH_SECT,
            api_id=TR_SECTOR_INDEX,
            token=access_token,
            payload=build_sector_index_payload(mrkt_tp="2", inds_cd="201"),
            secrets=secrets,
            out=out,
            label="Step 4-B1: Market Regime Index - KOSPI200 (ka20001)",
        )
        await _pace()
        step4b_ka10001 = await _post_rest_probe(
            http=http,
            base_url=rest_base,
            path=PATH_STKINFO,
            api_id=TR_STOCK_BASIC_INFO,
            token=access_token,
            payload=build_stock_basic_info_payload(symbol="069500"),
            secrets=secrets,
            out=out,
            label="Step 4-B2: Market Regime Proxy ETF - KODEX200 069500 (ka10001)",
        )

        # Step 4-C: Program Supply Probe (ka90008 per-symbol + optional ka90004 + ka10010 arb/non-arb)
        kst_date = datetime.now(_KST).strftime("%Y%m%d")
        norm_sym = normalize_symbol(symbol)
        await _pace()
        step4c_ka90008 = await _post_rest_probe(
            http=http,
            base_url=rest_base,
            path=PATH_MRKCOND,
            api_id=TR_SYMBOL_PROGRAM_TREND,
            token=access_token,
            payload=build_symbol_program_trend_payload(
                symbol=norm_sym,
                date=kst_date,
                amt_qty_tp="1",
            ),
            secrets=secrets,
            out=out,
            label=f"Step 4-C1: Symbol Program Trading Trend - {norm_sym} (ka90008)",
        )
        step4c_ka90004: dict[str, Any] | None = None
        if not is_real_readonly:
            await _pace()
            step4c_ka90004 = await _post_rest_probe(
                http=http,
                base_url=rest_base,
                path=PATH_STKINFO,
                api_id=TR_PROGRAM_STATUS,
                token=access_token,
                payload=build_program_status_payload(
                    date=kst_date,
                    mrkt_tp="P00101",
                    stex_tp="1",
                ),
                secrets=secrets,
                out=out,
                label="Step 4-C2: Market Program Trading Status - KOSPI (ka90004)",
            )
        await _pace()
        step4c_ka10010 = await _post_rest_probe(
            http=http,
            base_url=rest_base,
            path=PATH_SECT,
            api_id=TR_SECTOR_PROGRAM,
            token=access_token,
            payload=build_sector_program_payload(symbol=norm_sym),
            secrets=secrets,
            out=out,
            label=f"Step 4-C3: Arb/Non-Arb Program Flow - {norm_sym} (ka10010)",
        )

        # Step 5: WS LOGIN + CNSRLST + 005930 (0B/0D) 3 packets (never subscribes 00/04)
        step5 = await _probe_websocket(
            ws_url=ws_url,
            token=access_token,
            symbol=symbol,
            target_condition=target_condition,
            target_packets=target_packets,
            ws_timeout_seconds=ws_timeout_seconds,
            secrets=secrets,
            out=out,
            ws_connect_fn=ws_connect_fn,
        )

        return {
            "data_source": resolved_source.value,
            "read_only": True,
            "rest_base_url": rest_base,
            "ws_url": ws_url,
            "token_ok": True,
            "step1": step1,
            "step2_kt00001": step2,
            "step3_kt00018": step3,
            "step4_ka10032": step4,
            "step4b_ka20001": step4b_ka20001,
            "step4b_ka10001": step4b_ka10001,
            "step4c_ka90008": step4c_ka90008,
            "step4c_ka90004": step4c_ka90004,
            "step4c_ka10010": step4c_ka10010,
            "step5_ws": step5,
        }
    finally:
        if owned_http:
            await http.aclose()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only Kiwoom smoke probe (paper: kt00001/kt00018/ka10032/ka20001/ka90008/ka10010/WS; "
            "real_readonly: ka20001/ka10001/ka90008/ka10010/CNSRLST/0B/0D with zero orders or account TRs)."
        )
    )
    parser.add_argument(
        "--data-source",
        choices=[s.value for s in MarketDataSource],
        default=MarketDataSource.PAPER.value,
        help="Target data source: paper (mockapi.kiwoom.com) | real_readonly (api.kiwoom.com read-only)",
    )
    parser.add_argument("--symbol", default="005930", help="Target KRX symbol (default: 005930)")
    parser.add_argument(
        "--condition",
        default="TAPE_EARLY_BREAK",
        help="HTS condition search name to locate in CNSRLST (default: TAPE_EARLY_BREAK)",
    )
    parser.add_argument(
        "--packets",
        type=int,
        default=3,
        help="Number of 0B/0D WS packets to capture before exit (default: 3)",
    )
    parser.add_argument(
        "--ws-timeout",
        type=float,
        default=20.0,
        help="Seconds to wait for WS packets before exiting cleanly (default: 20.0)",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    settings = AppSettings()
    try:
        asyncio.run(
            run_probe(
                settings=settings,
                symbol=args.symbol,
                target_condition=args.condition,
                target_packets=args.packets,
                ws_timeout_seconds=args.ws_timeout,
                data_source=args.data_source,
            )
        )
    except Exception as exc:
        sys.stderr.write(f"[PROBE ERROR] {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
