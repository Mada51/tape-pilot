"""Single source of truth for Kiwoom REST TR / WebSocket schemas and field mappings.

All endpoint paths, `api-id` TR codes, JSON field names, and WebSocket FID numbers
are centralized here so they can be verified 1:1 against official documentation placed
in `docs/kiwoom_api_spec/` (see `docs/kiwoom_api_spec/TODO_SPEC_CHECKLIST.md`).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from tape_pilot.models.decision import OrderType
from tape_pilot.models.market import (
    ConditionAction,
    ConditionEvent,
    ExchangeType,
    OrderbookLevel,
    OrderbookSnapshot,
    TradeDirection,
    TradeTick,
)
from tape_pilot.models.order import AccountSummary, BalanceEvent, FillEvent, OrderSide
from tape_pilot.models.symbol import normalize_symbol

# --- REST Endpoint Paths ---
PATH_OAUTH_TOKEN = "/oauth2/token"
PATH_ORDER = "/api/dostk/ordr"
PATH_ACCOUNT = "/api/dostk/acnt"
PATH_RANKING = "/api/dostk/rkinfo"
PATH_SECT = "/api/dostk/sect"
PATH_STKINFO = "/api/dostk/stkinfo"
PATH_MRKCOND = "/api/dostk/mrkcond"

# --- REST TR Codes (`api-id` header) ---
TR_ORDER_BUY = "kt10000"
TR_ORDER_SELL = "kt10001"
TR_ORDER_AMEND = "kt10002"
TR_ORDER_CANCEL = "kt10003"
TR_ACCOUNT_DEPOSIT = "kt00001"
TR_ORDERABLE_CASH = "kt00010"
TR_ACCOUNT_HOLDINGS = "kt00018"
TR_RANKING_TRADING_VALUE = "ka10032"
TR_STOCK_BASIC_INFO = "ka10001"
TR_SECTOR_PROGRAM = "ka10010"
TR_SECTOR_INDEX = "ka20001"
TR_PROGRAM_STATUS = "ka90004"
TR_SYMBOL_PROGRAM_TREND = "ka90008"

# --- WebSocket Real-time TR Types ---
WS_TR_TRADE = "0B"  # 주식체결
WS_TR_ORDERBOOK = "0D"  # 주식호가잔량
WS_TR_ORDER_FILL = "00"  # 주문체결통보
WS_TR_BALANCE = "04"  # 잔고
WS_TR_CONDITION = "02"  # 실시간 조건검색 편입/이탈
WS_ACCOUNT_TR_TYPES = frozenset({WS_TR_ORDER_FILL, WS_TR_BALANCE})

# --- Kiwoom Condition Search Constraints ---
MAX_ACTIVE_CONDITIONS = 10
KIWOOM_CONDITION_EXCHANGE_KRX = "K"

# --- Kiwoom Order Trade Type Codes (`trde_tp`) ---
KIWOOM_TRADE_TYPE_LIMIT = "0"
KIWOOM_TRADE_TYPE_MARKET = "3"

# --- Kiwoom Trading Value Unit (ka10032 trde_prica & 0B FID 14 are in million KRW / 백만원) ---
KIWOOM_MILLION_KRW_UNIT = 1_000_000

# --- WebSocket FID Mappings (verify against docs/kiwoom_api_spec/) ---
_ASK_PRICE_FIDS = ("41", "42", "43", "44", "45")
_ASK_QTY_FIDS = ("61", "62", "63", "64", "65")
_BID_PRICE_FIDS = ("51", "52", "53", "54", "55")
_BID_QTY_FIDS = ("71", "72", "73", "74", "75")


def is_success_return_code(return_code: Any) -> bool:
    """Return True if Kiwoom `return_code` indicates success (integer 0 or string '0')."""
    if return_code is None or isinstance(return_code, bool):
        return False
    if isinstance(return_code, int):
        return return_code == 0
    raw = str(return_code).strip()
    return raw == "0"


def normalize_kiwoom_numeric_str(value: Any) -> str:
    """Normalize Kiwoom numeric strings including repeated leading signs ('--16' -> '-16', '++16' -> '+16').

    Real Kiwoom TRs such as `ka90008` (`prm_netprps_amt_irds: "--16"`, `prm_netprps_qty_irds: "--84"`)
    can emit duplicate leading sign characters. Collapsing repeated signs prevents `ValueError` and
    ensures double-minus values remain negative rather than flipping sign.
    """
    if value is None or isinstance(value, bool):
        return ""
    raw = str(value).strip().replace(",", "")
    if not raw:
        return ""
    idx = 0
    length = len(raw)
    sign_chars: list[str] = []
    while idx < length and raw[idx] in "+- \t":
        if raw[idx] in "+-":
            sign_chars.append(raw[idx])
        idx += 1
    body = raw[idx:].strip()
    if not body:
        return ""
    if not sign_chars:
        return body
    prefix = "-" if "-" in sign_chars else "+"
    return f"{prefix}{body}"


def parse_padded_int(value: Any, *, default: int = 0, absolute: bool = False) -> int:
    """Parse Kiwoom signed/double-signed/zero-padded/comma-formatted integer strings safely."""
    raw = normalize_kiwoom_numeric_str(value)
    if not raw:
        return default
    try:
        parsed = int(raw)
    except ValueError:
        try:
            parsed = int(float(raw))
        except ValueError:
            return default
    return abs(parsed) if absolute else parsed


def parse_million_krw(value: Any, *, default: int = 0) -> int:
    """Convert a Kiwoom million-KRW (백만원) value (e.g. ka10032 trde_prica, 0B FID 14) to KRW."""
    millions = parse_padded_int(value, default=default, absolute=True)
    return millions * KIWOOM_MILLION_KRW_UNIT


def parse_signed_million_krw(value: Any, *, default: int = 0) -> int:
    """Convert a signed Kiwoom million-KRW (백만원) value (e.g. ka90008/ka90004 program net buy) to signed KRW."""
    millions = parse_padded_int(value, default=default, absolute=False)
    return millions * KIWOOM_MILLION_KRW_UNIT


def parse_padded_float(
    value: Any,
    *,
    default: float | None = None,
    absolute: bool = False,
) -> float | None:
    """Parse Kiwoom signed/double-signed/zero-padded/comma-formatted float strings safely."""
    raw = normalize_kiwoom_numeric_str(value)
    if not raw:
        return default
    try:
        parsed = float(raw)
    except ValueError:
        return default
    return abs(parsed) if absolute else parsed


def parse_signed_price(value: Any, *, default: int = 0) -> int:
    """Parse signed Kiwoom price values (e.g. '+71200', '-0071200') using abs(int(...))."""
    return parse_padded_int(value, default=default, absolute=True)


def parse_signed_volume_with_side(value: Any) -> tuple[TradeDirection, int]:
    """Extract aggressor side (+/-) from Kiwoom 0B volume (FID 15) and return abs quantity.

    - Leading '+' (or '++') -> TradeDirection.BUY
    - Leading '-' (or '--') -> TradeDirection.SELL
    - Unsigned              -> TradeDirection.UNKNOWN
    """
    raw = normalize_kiwoom_numeric_str(value)
    if not raw:
        return TradeDirection.UNKNOWN, 0

    if raw.startswith("+"):
        side = TradeDirection.BUY
    elif raw.startswith("-"):
        side = TradeDirection.SELL
    else:
        side = TradeDirection.UNKNOWN

    qty = parse_padded_int(raw, default=0, absolute=True)
    return side, qty


def order_type_to_kiwoom_code(order_type: OrderType) -> str:
    """Map internal OrderType to Kiwoom `trde_tp` code."""
    if order_type == OrderType.LIMIT:
        return KIWOOM_TRADE_TYPE_LIMIT
    return KIWOOM_TRADE_TYPE_MARKET


class OrderResponse(BaseModel):
    """Normalized response for kt10000 / kt10001 / kt10002 / kt10003."""

    order_no: str
    exchange: str = ExchangeType.KRX.value
    base_orig_order_no: str = ""
    return_code: int = 0
    return_msg: str = ""
    raw: dict[str, Any] = Field(default_factory=dict)


def build_place_order_payload(
    *,
    symbol: str,
    quantity: int,
    order_type: OrderType,
    price: int = 0,
    exchange: ExchangeType = ExchangeType.KRX,
) -> dict[str, str]:
    """Build request JSON for kt10000 (buy) / kt10001 (sell).

    All numeric quantities/prices are serialized as strings; for MARKET orders
    (`trde_tp="3"`), `ord_uv` is always sent as empty string `""`.
    """
    return {
        "dmst_stex_tp": exchange.value,
        "stk_cd": normalize_symbol(symbol),
        "ord_qty": str(quantity),
        "ord_uv": str(price) if order_type == OrderType.LIMIT else "",
        "trde_tp": order_type_to_kiwoom_code(order_type),
        "cond_uv": "",
    }


def build_amend_order_payload(
    *,
    orig_order_no: str,
    symbol: str,
    quantity: int,
    price: int,
    exchange: ExchangeType = ExchangeType.KRX,
) -> dict[str, str]:
    """Build request JSON for kt10002 (amend order) with string-serialized fields."""
    return {
        "dmst_stex_tp": exchange.value,
        "orig_ord_no": str(orig_order_no).strip(),
        "stk_cd": normalize_symbol(symbol),
        "mdfy_qty": str(quantity),
        "mdfy_uv": str(price),
        "mdfy_cond_uv": "",
    }


def build_cancel_order_payload(
    *,
    orig_order_no: str,
    symbol: str,
    quantity: int = 0,
    exchange: ExchangeType = ExchangeType.KRX,
) -> dict[str, str]:
    """Build request JSON for kt10003 (cancel order; quantity='0' cancels remaining qty)."""
    return {
        "dmst_stex_tp": exchange.value,
        "orig_ord_no": str(orig_order_no).strip(),
        "stk_cd": normalize_symbol(symbol),
        "cncl_qty": str(quantity),
    }


def build_account_deposit_payload(qry_tp: str = "2") -> dict[str, str]:
    """Build request JSON for kt00001 (account deposit summary)."""
    return {"qry_tp": qry_tp}


def build_account_holdings_payload(
    *,
    qry_tp: str = "1",
    exchange: ExchangeType = ExchangeType.KRX,
) -> dict[str, str]:
    """Build request JSON for kt00018 (account holdings / evaluation balance)."""
    return {
        "qry_tp": qry_tp,
        "dmst_stex_tp": exchange.value,
    }


def build_orderable_cash_payload(
    *,
    symbol: str,
    order_type: OrderType = OrderType.MARKET,
    price: int = 0,
) -> dict[str, str]:
    """Build request JSON for kt00010 (orderable cash inquiry)."""
    return {
        "stk_cd": normalize_symbol(symbol),
        "trde_tp": order_type_to_kiwoom_code(order_type),
        "uv": str(price) if order_type == OrderType.LIMIT and price > 0 else "",
        "io_amt": "",
        "trde_qty": "",
        "exp_buy_unp": "",
    }


def build_trading_value_ranking_payload(
    *,
    mrkt_tp: str = "000",
    mang_stk_incls: str = "0",
    stex_tp: str = "1",
) -> dict[str, str]:
    """Build request JSON for ka10032 (top trading value ranking, KRX default)."""
    return {
        "mrkt_tp": mrkt_tp,
        "mang_stk_incls": mang_stk_incls,
        "stex_tp": stex_tp,
    }


def build_sector_index_payload(
    *,
    mrkt_tp: str = "2",
    inds_cd: str = "201",
) -> dict[str, str]:
    """Build request JSON for ka20001 (sector/market index snapshot; default KOSPI200)."""
    return {
        "mrkt_tp": str(mrkt_tp).strip(),
        "inds_cd": str(inds_cd).strip(),
    }


def build_stock_basic_info_payload(*, symbol: str) -> dict[str, str]:
    """Build request JSON for ka10001 (stock basic info / proxy ETF quote)."""
    return {"stk_cd": normalize_symbol(symbol)}


def build_symbol_program_trend_payload(
    *,
    symbol: str,
    date: str,
    amt_qty_tp: str = "1",
) -> dict[str, str]:
    """Build request JSON for ka90008 (per-symbol intraday program trading trend; amt_qty_tp=1 금액)."""
    return {
        "amt_qty_tp": str(amt_qty_tp).strip(),
        "stk_cd": normalize_symbol(symbol),
        "date": str(date).strip(),
    }


def build_program_status_payload(
    *,
    date: str,
    mrkt_tp: str = "P00101",
    stex_tp: str = "1",
) -> dict[str, str]:
    """Build request JSON for ka90004 (market-wide per-symbol program trading status)."""
    return {
        "dt": str(date).strip(),
        "mrkt_tp": str(mrkt_tp).strip(),
        "stex_tp": str(stex_tp).strip(),
    }


def build_sector_program_payload(*, symbol: str) -> dict[str, str]:
    """Build request JSON for ka10010 (arbitrage / non-arbitrage program trading flow)."""
    return {"stk_cd": normalize_symbol(symbol)}


def parse_order_response(data: dict[str, Any]) -> OrderResponse:
    """Parse Kiwoom order TR response."""
    return OrderResponse(
        order_no=str(data.get("ord_no", "")).strip(),
        exchange=str(data.get("dmst_stex_tp", ExchangeType.KRX.value)).strip(),
        base_orig_order_no=str(data.get("base_orig_ord_no", "")).strip(),
        return_code=parse_padded_int(data.get("return_code", 0)),
        return_msg=str(data.get("return_msg", "")).strip(),
        raw=data,
    )


def parse_account_summary(data: dict[str, Any]) -> AccountSummary:
    """Parse kt00001 or kt00010 response into AccountSummary."""
    deposit = parse_padded_int(data.get("entr", data.get("deposit_krw", 0)), absolute=True)
    orderable = parse_padded_int(
        data.get("ord_alow_amt", data.get("profa_ch", data.get("ord_psbl_amt", deposit))),
        absolute=True,
    )
    d1 = parse_padded_int(data.get("d1_entra", 0), absolute=True)
    d2 = parse_padded_int(data.get("d2_entra", 0), absolute=True)
    return AccountSummary(
        deposit_krw=deposit,
        orderable_cash_krw=orderable,
        d1_deposit_krw=d1,
        d2_deposit_krw=d2,
        raw=data,
    )


def build_ws_login_frame(token: str) -> dict[str, Any]:
    """Build WebSocket LOGIN frame."""
    return {"trnm": "LOGIN", "token": token}


def build_ws_register_frame(
    *,
    tr_types: list[str],
    symbols: list[str],
    grp_no: str = "1",
    refresh: str = "1",
) -> dict[str, Any]:
    """Build WebSocket REG subscription frame.

    Account-level streams (`00`, `04`) always enforce `item=[""]`.
    Symbol streams (`0B`, `0D`, etc.) normalize all symbols via `normalize_symbol`.
    """
    is_account_only = bool(tr_types) and all(t in WS_ACCOUNT_TR_TYPES for t in tr_types)
    items = [""] if is_account_only else [normalize_symbol(s) if s else "" for s in symbols]
    return {
        "trnm": "REG",
        "grp_no": grp_no,
        "refresh": refresh,
        "data": [{"item": items, "type": tr_types}],
    }


def build_ws_remove_frame(
    *,
    tr_types: list[str],
    symbols: list[str],
    grp_no: str = "1",
) -> dict[str, Any]:
    """Build WebSocket REMOVE unsubscription frame."""
    is_account_only = bool(tr_types) and all(t in WS_ACCOUNT_TR_TYPES for t in tr_types)
    items = [""] if is_account_only else [normalize_symbol(s) if s else "" for s in symbols]
    return {
        "trnm": "REMOVE",
        "grp_no": grp_no,
        "data": [{"item": items, "type": tr_types}],
    }


def parse_ws_trade_tick(
    item: str,
    values: dict[str, Any],
    *,
    now: datetime | None = None,
) -> TradeTick | None:
    """Parse Kiwoom WebSocket `0B` (주식체결) payload into TradeTick."""
    symbol = normalize_symbol(item)
    price = parse_signed_price(values.get("10"))
    direction, volume = parse_signed_volume_with_side(values.get("15"))
    if not symbol or price <= 0 or volume <= 0:
        return None

    return TradeTick(
        symbol=symbol,
        price=price,
        volume=volume,
        direction=direction,
        cum_volume=parse_padded_int(values.get("13"), absolute=True),
        cum_trading_value=parse_million_krw(values.get("14")),
        exec_strength=parse_padded_float(values.get("228")),
        change_pct=parse_padded_float(values.get("12")),
        session_open=parse_signed_price(values.get("16")),
        session_high=parse_signed_price(values.get("17")),
        session_low=parse_signed_price(values.get("18")),
        timestamp=now or datetime.now(UTC),
    )


def parse_ws_orderbook(
    item: str,
    values: dict[str, Any],
    *,
    now: datetime | None = None,
) -> OrderbookSnapshot | None:
    """Parse Kiwoom WebSocket `0D` (주식호가잔량) payload into OrderbookSnapshot."""
    symbol = normalize_symbol(item)
    if not symbol:
        return None

    asks: list[OrderbookLevel] = []
    for p_fid, q_fid in zip(_ASK_PRICE_FIDS, _ASK_QTY_FIDS, strict=True):
        price = parse_signed_price(values.get(p_fid))
        qty = parse_padded_int(values.get(q_fid), absolute=True)
        if price > 0:
            asks.append(OrderbookLevel(price=price, quantity=qty))

    bids: list[OrderbookLevel] = []
    for p_fid, q_fid in zip(_BID_PRICE_FIDS, _BID_QTY_FIDS, strict=True):
        price = parse_signed_price(values.get(p_fid))
        qty = parse_padded_int(values.get(q_fid), absolute=True)
        if price > 0:
            bids.append(OrderbookLevel(price=price, quantity=qty))

    if not asks and not bids:
        return None

    total_ask = parse_padded_int(values.get("121"), absolute=True) or sum(
        lv.quantity for lv in asks
    )
    total_bid = parse_padded_int(values.get("125"), absolute=True) or sum(
        lv.quantity for lv in bids
    )

    return OrderbookSnapshot(
        symbol=symbol,
        asks=asks,
        bids=bids,
        total_ask_qty=total_ask,
        total_bid_qty=total_bid,
        timestamp=now or datetime.now(UTC),
    )


def parse_ws_fill(
    item: str,
    values: dict[str, Any],
    *,
    now: datetime | None = None,
) -> FillEvent | None:
    """Parse Kiwoom WebSocket `00` (주문체결통보) payload into FillEvent.

    Kiwoom `00` provides incremental unit fill fields (`915` 단위체결량, `914` 단위체결가)
    alongside cumulative fields (`911` 체결량, `910` 체결가). Prefer incremental unit fields
    when present so split fills are never over-counted.
    """
    symbol = normalize_symbol(str(values.get("9001") or item))
    ord_no = str(values.get("9203", "")).strip()
    if not symbol or not ord_no:
        return None

    raw_side = str(values.get("907", "")).strip()
    side = OrderSide.BUY if raw_side in ("2", "매수", "+매수", "BUY") else OrderSide.SELL

    order_qty = parse_padded_int(values.get("900"), absolute=True)
    unit_qty = parse_padded_int(values.get("915"), absolute=True)
    cum_qty = parse_padded_int(values.get("911"), absolute=True)
    exec_qty = unit_qty if unit_qty > 0 else cum_qty

    raw_unfilled = values.get("902")
    if raw_unfilled not in (None, ""):
        unfilled_qty = parse_padded_int(raw_unfilled, absolute=True)
    elif order_qty > 0 and (cum_qty > 0 or exec_qty > 0):
        unfilled_qty = max(0, order_qty - (cum_qty if cum_qty > 0 else exec_qty))
    else:
        unfilled_qty = 0

    unit_price = parse_signed_price(values.get("914"))
    exec_price = unit_price if unit_price > 0 else parse_signed_price(values.get("910"))

    return FillEvent(
        kiwoom_ord_no=ord_no,
        orig_ord_no=str(values.get("904", "")).strip(),
        symbol=symbol,
        side=side,
        status=str(values.get("913", "")).strip(),
        order_qty=order_qty,
        order_price=parse_signed_price(values.get("901")),
        unfilled_qty=unfilled_qty,
        exec_price=exec_price,
        exec_qty=exec_qty,
        cum_exec_qty=cum_qty if cum_qty > 0 else None,
        timestamp=now or datetime.now(UTC),
    )


def parse_ws_balance(
    item: str,
    values: dict[str, Any],
    *,
    now: datetime | None = None,
) -> BalanceEvent | None:
    """Parse Kiwoom WebSocket `04` (잔고) payload into BalanceEvent."""
    symbol = normalize_symbol(str(values.get("9001") or item))
    if not symbol:
        return None

    return BalanceEvent(
        symbol=symbol,
        quantity=parse_padded_int(values.get("930"), absolute=True),
        avg_entry_price=float(
            parse_padded_float(values.get("931"), default=0.0, absolute=True) or 0.0
        ),
        current_price=parse_signed_price(values.get("10")),
        orderable_qty=parse_padded_int(values.get("933"), absolute=True),
        pnl_pct=float(parse_padded_float(values.get("8019"), default=0.0) or 0.0),
        timestamp=now or datetime.now(UTC),
    )


# --- Condition Search WebSocket Frames (CNSRLST / CNSRREQ / CNSRCLR / 02) ---


def build_ws_condition_list_frame() -> dict[str, Any]:
    """Build WebSocket CNSRLST frame to query HTS condition search list."""
    return {"trnm": "CNSRLST"}


def build_ws_condition_req_frame(
    *,
    seq: str,
    search_type: str = "1",
    stex_tp: str = KIWOOM_CONDITION_EXCHANGE_KRX,
) -> dict[str, Any]:
    """Build WebSocket CNSRREQ frame to register real-time condition search (KRX fixed)."""
    return {
        "trnm": "CNSRREQ",
        "seq": str(seq).strip(),
        "search_type": str(search_type).strip(),
        "stex_tp": str(stex_tp).strip().upper(),
    }


def build_ws_condition_clear_frame(*, seq: str) -> dict[str, Any]:
    """Build WebSocket CNSRCLR frame to unregister a real-time condition search."""
    return {
        "trnm": "CNSRCLR",
        "seq": str(seq).strip(),
    }


def parse_ws_condition_list(message: dict[str, Any]) -> dict[str, str]:
    """Parse CNSRLST response into a `{condition_name: seq}` mapping.

    Supports both Kiwoom list-of-pairs (`[["0", "TAPE_EARLY_BREAK"], ...]`) and
    list-of-dicts (`[{"seq": "0", "name": "TAPE_EARLY_BREAK"}, ...]`).
    """
    raw_data = message.get("data")
    if not isinstance(raw_data, list):
        return {}

    name_to_seq: dict[str, str] = {}
    for entry in raw_data:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            seq = str(entry[0]).strip()
            name = str(entry[1]).strip()
            if name and seq != "":
                name_to_seq[name] = seq
        elif isinstance(entry, dict):
            seq = str(
                entry.get("seq", entry.get("index", entry.get("cond_seq", "")))
            ).strip()
            name = str(
                entry.get("name", entry.get("condition_name", entry.get("cond_nm", "")))
            ).strip()
            if name and seq != "":
                name_to_seq[name] = seq
    return name_to_seq


def parse_ws_condition_initial_matches(
    message: dict[str, Any],
    *,
    condition_name: str,
    seq: str = "",
    now: datetime | None = None,
) -> list[ConditionEvent]:
    """Parse initial matching symbols returned by CNSRREQ into SNAPSHOT ConditionEvents."""
    raw_data = message.get("data")
    if not isinstance(raw_data, list):
        return []

    resolved_seq = str(message.get("seq") or seq).strip()
    ts = now or datetime.now(UTC)
    events: list[ConditionEvent] = []
    seen: set[str] = set()

    for entry in raw_data:
        raw_code = ""
        if isinstance(entry, str):
            raw_code = entry
        elif isinstance(entry, dict):
            raw_code = str(
                entry.get(
                    "jmcode",
                    entry.get(
                        "stk_cd",
                        entry.get("code", entry.get("item", entry.get("9001", ""))),
                    ),
                )
            )
        symbol = normalize_symbol(raw_code)
        if not symbol or len(symbol) < 6 or symbol in seen:
            continue
        seen.add(symbol)
        events.append(
            ConditionEvent(
                symbol=symbol,
                condition_name=condition_name,
                seq=resolved_seq,
                action=ConditionAction.SNAPSHOT,
                is_initial=True,
                timestamp=ts,
            )
        )
    return events


def parse_ws_condition_realtime(
    item: str,
    values: dict[str, Any],
    *,
    seq_to_name: dict[str, str] | None = None,
    now: datetime | None = None,
) -> ConditionEvent | None:
    """Parse real-time condition search stream (`REAL` type='02') insert(I)/delete(D) event."""
    raw_symbol = str(
        values.get("9001")
        or values.get("stk_cd")
        or values.get("jmcode")
        or item
        or ""
    )
    symbol = normalize_symbol(raw_symbol)
    if not symbol or len(symbol) < 6:
        return None

    seq = str(values.get("841", values.get("seq", ""))).strip()
    raw_action = str(
        values.get("843", values.get("action", values.get("type", "")))
    ).strip().upper()
    if raw_action == "I":
        action = ConditionAction.INSERT
    elif raw_action == "D":
        action = ConditionAction.DELETE
    else:
        return None

    lookup = seq_to_name or {}
    condition_name = str(
        values.get("842") or values.get("name") or lookup.get(seq) or ""
    ).strip()
    if not condition_name:
        condition_name = f"seq:{seq}" if seq else "unknown"

    return ConditionEvent(
        symbol=symbol,
        condition_name=condition_name,
        seq=seq,
        action=action,
        is_initial=False,
        timestamp=now or datetime.now(UTC),
    )

