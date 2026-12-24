"""Unit tests for scripts/probe_kiwoom_paper.py (masking & 5-step paper probe flow)."""

from __future__ import annotations

import importlib.util
import io
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from tape_pilot.config import AppSettings, BotMode

_PROBE_PATH = Path(__file__).resolve().parents[2] / "scripts" / "probe_kiwoom_paper.py"
_SPEC = importlib.util.spec_from_file_location("probe_kiwoom_paper", _PROBE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_PROBE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_PROBE)


def test_mask_sensitive_data_masks_keys_and_embedded_secret_substrings() -> None:
    payload = {
        "token": "secret-jwt-token-9999",
        "acnt_no": "81234567-01",
        "return_msg": "Account 81234567-01 authenticated with secret-jwt-token-9999",
        "nested": [{"appkey": "my-app-key-1234", "safe_field": "005930"}],
    }
    masked = _PROBE.mask_sensitive_data(
        payload,
        secret_values=["my-app-key-1234", "81234567-01", "secret-jwt-token-9999"],
    )
    rendered = json.dumps(masked, ensure_ascii=False)
    assert "secret-jwt-token-9999" not in rendered
    assert "81234567-01" not in rendered
    assert "my-app-key-1234" not in rendered
    assert masked["nested"][0]["safe_field"] == "005930"
    assert masked["token"] == _PROBE.MASK_PLACEHOLDER
    assert masked["acnt_no"] == _PROBE.MASK_PLACEHOLDER


@pytest.mark.asyncio
async def test_run_probe_executes_5_steps_and_masks_all_secrets() -> None:
    app_key = "SUPER_SECRET_APP_KEY_1234"
    app_secret = "SUPER_SECRET_VAL_5678"
    account_no = "81234567-01"
    issued_token = "ISSUED_BEARER_TOKEN_ABCD"

    def http_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth2/token":
            return httpx.Response(
                200,
                json={"return_code": 0, "token": issued_token, "expires_dt": "20991231235959"},
            )
        api_id = request.headers["api-id"]
        if api_id == "kt00001":
            return httpx.Response(
                200,
                json={
                    "return_code": "0",
                    "acnt_no": account_no,
                    "entr": "00010000000",
                    "ord_alow_amt": "00009500000",
                },
            )
        if api_id == "kt00018":
            return httpx.Response(
                200,
                json={
                    "return_code": 0,
                    "acnt_evlt_remn_indv_tot": [
                        {"stk_cd": "A005930", "rmnd_qty": "10", "pur_pric": "71200"}
                    ],
                },
            )
        if api_id == "ka10032":
            return httpx.Response(
                200,
                json={
                    "return_code": 0,
                    "trde_prica_upper": [
                        {"stk_cd": "A005930", "stk_nm": "삼성전자", "cur_prc": "+71200"}
                    ],
                },
            )
        if api_id == "ka20001":
            return httpx.Response(
                200,
                json={
                    "return_code": 0,
                    "cur_prc": "+352.40",
                    "flu_rt": "+0.45",
                    "inds_cur_prc_tm": [{"tm_n": "093000", "cur_prc_n": "+351.00"}],
                },
            )
        if api_id == "ka10001":
            return httpx.Response(
                200,
                json={"return_code": 0, "stk_cd": "069500", "cur_prc": "+36100", "flu_rt": "+0.40"},
            )
        if api_id == "ka90008":
            return httpx.Response(
                200,
                json={
                    "return_code": 0,
                    "stk_tm_prm_trde_trnsn": [
                        {"tm": "093500", "prm_netprps_amt": "+1500", "prm_netprps_amt_irds": "+200"}
                    ],
                },
            )
        if api_id == "ka90004":
            return httpx.Response(
                200,
                json={
                    "return_code": 0,
                    "stk_prm_trde_prst": [{"stk_cd": "005930", "netprps_prica": "+1500"}],
                },
            )
        if api_id == "ka10010":
            return httpx.Response(
                200,
                json={
                    "return_code": 0,
                    "dfrt_trst_netprps_amt": "+300",
                    "ndiffpro_trst_netprps_amt": "+1200",
                },
            )
        raise AssertionError(f"Unexpected api-id: {api_id}")

    raw_ping = '{"trnm": "PING", "seq": 1}'

    class _ProbeWS:
        def __init__(self) -> None:
            self.sent: list[str] = []
            self._frames = [
                json.dumps({"trnm": "LOGIN", "return_code": "0", "return_msg": "OK"}),
                json.dumps(
                    {
                        "trnm": "CNSRLST",
                        "return_code": 0,
                        "data": [["0", "OTHER_COND"], ["3", "TAPE_EARLY_BREAK"]],
                    }
                ),
                raw_ping,
                json.dumps(
                    {
                        "trnm": "REAL",
                        "data": [
                            {"type": "0B", "item": "A005930", "values": {"10": "+71200", "15": "+50"}},
                            {
                                "type": "0D",
                                "item": "A005930",
                                "values": {"41": "+71300", "61": "500", "51": "-71200", "71": "800"},
                            },
                            {"type": "0B", "item": "A005930", "values": {"10": "-71100", "15": "-30"}},
                        ],
                    }
                ),
            ]
            self._idx = 0

        async def send(self, payload: str) -> None:
            self.sent.append(payload)

        async def recv(self) -> str:
            frame = self._frames[self._idx]
            self._idx += 1
            return frame

    probe_ws = _ProbeWS()

    @asynccontextmanager
    async def fake_ws_connect(url: str, **kwargs: Any):
        yield probe_ws

    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.PAPER,
        kiwoom_app_key=app_key,
        kiwoom_app_secret=app_secret,
        kiwoom_account_no=account_no,
    )
    out = io.StringIO()

    async with httpx.AsyncClient(
        base_url="https://mockapi.kiwoom.com",
        transport=httpx.MockTransport(http_handler),
    ) as http:
        result = await _PROBE.run_probe(
            settings=settings,
            symbol="A005930",
            target_condition="TAPE_EARLY_BREAK",
            target_packets=3,
            ws_timeout_seconds=5.0,
            http_client=http,
            ws_connect_fn=fake_ws_connect,
            out=out,
        )

    assert result["token_ok"] is True
    assert result["step4b_ka20001"]["response"]["return_code"] == 0
    assert result["step4b_ka10001"]["response"]["return_code"] == 0
    assert result["step4c_ka90008"]["response"]["return_code"] == 0
    assert result["step4c_ka90004"]["response"]["return_code"] == 0
    assert result["step4c_ka10010"]["response"]["return_code"] == 0
    assert result["step5_ws"]["login_ok"] is True
    assert result["step5_ws"]["condition_found"] is True
    assert result["step5_ws"]["condition_seq"] == "3"
    assert result["step5_ws"]["packets_received"] == 3
    assert result["step5_ws"]["ping_echoed"] == 1
    assert raw_ping in probe_ws.sent

    # Verify LOGIN -> CNSRLST -> REG ordering
    assert json.loads(probe_ws.sent[0])["trnm"] == "LOGIN"
    assert json.loads(probe_ws.sent[1]) == {"trnm": "CNSRLST"}
    assert json.loads(probe_ws.sent[2])["trnm"] == "REG"
    assert json.loads(probe_ws.sent[2])["data"] == [{"item": ["005930"], "type": ["0B", "0D"]}]

    # Verify ZERO secrets leaked to stdout
    printed = out.getvalue()
    assert app_key not in printed
    assert app_secret not in printed
    assert account_no not in printed
    assert account_no.replace("-", "") not in printed
    assert issued_token not in printed
    assert _PROBE.MASK_PLACEHOLDER in printed


@pytest.mark.asyncio
async def test_run_probe_refuses_live_mode() -> None:
    settings = AppSettings(
        _env_file=None,
        bot_mode=BotMode.LIVE,
        confirm_live_trading="YES",
        kiwoom_app_key="key",
        kiwoom_app_secret="secret",
    )
    with pytest.raises(ValueError, match="BOT_MODE=live"):
        await _PROBE.run_probe(settings=settings)
