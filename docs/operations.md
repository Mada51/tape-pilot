# Tape-Pilot 실운영 매뉴얼 (Operations Runbook)

> **Private 레포 전용 운영 문서**입니다. `.pem` 키 파일과 `.env` 시크릿 원문(API 키, 계좌번호, 토큰)은 절대 저장소에 커밋하지 마세요.
> 관련 문서: [배포 가이드](DEPLOY_LIGHTSAIL.md) · [영웅문4 조건식 SSOT](conditions.md) · [전략·아키텍처 결정 로그](decisions.md)

---

## 1. 관제 대시보드 접속 (Tailscale 전용망 HTTPS)

- **접속 URL**: `https://ip-172-26-7-102.tail04afad.ts.net`
- Lightsail 내부 `127.0.0.1:8000`을 Tailscale Serve로 전용망(`tailnet`)에만 노출합니다.
- AWS 방화벽에서 `8000` 포트 외부 개방은 **0건**이며, 전용망 인증 기반이므로 대시보드 별도 비밀번호는 설정되어 있지 않습니다.

### Mac 접속
1. Tailscale 앱을 설치하고 실행합니다.
2. 서버와 동일한 Google 계정으로 로그인합니다.
3. 상단 메뉴 막대에서 `Connected` 상태를 확인합니다.
4. 브라우저로 `https://ip-172-26-7-102.tail04afad.ts.net`에 접속합니다.

### iPhone 접속
1. App Store에서 Tailscale 앱을 설치합니다.
2. 서버와 동일한 Google 계정으로 로그인합니다.
3. VPN 구성 추가를 허용하고 연결 상태를 `Active`로 활성화합니다.
4. Safari로 `https://ip-172-26-7-102.tail04afad.ts.net`에 접속합니다.
5. 공유 버튼 > **`홈 화면에 추가`**로 바로가기를 생성합니다.

### 접속 불가 시 점검
1. Mac / iPhone의 Tailscale 연결 상태(`Connected` / `Active`)를 먼저 확인합니다.
2. Lightsail 서버에서 아래 명령어로 `http://127.0.0.1:8000` 매핑과 서비스 상태를 확인합니다.

```bash
tailscale serve status
systemctl status tape-pilot --no-pager
```

---

## 2. Lightsail 서버 접속 및 기본 운영 명령어

### SSH 접속
- **AWS CloudShell**:
  ```bash
  ssh -i ~/tape-pilot-key.pem ubuntu@54.116.196.213
  ```
  권한 오류(`UNPROTECTED PRIVATE KEY FILE`)가 발생하면 먼저 권한을 조정합니다.
  ```bash
  chmod 400 ~/tape-pilot-key.pem
  ```
- **대체 수단**: AWS Lightsail 콘솔의 **브라우저 SSH** 터미널을 사용합니다.

### 코드 반영 및 서비스 재기동
```bash
cd ~/tape-pilot && git pull origin main && sudo systemctl restart tape-pilot
```

### 로그 확인
- **기동·조건식·오류 로그 필터 확인**:
  ```bash
  journalctl -u tape-pilot -n 80 --no-pager | grep -iE "TAPE_|condition|CNSRLST|8050|error|warn"
  ```
- **HTTP 폴링 제외한 핵심 로그 확인**:
  ```bash
  journalctl -u tape-pilot -n 50 --no-pager | grep -v "HTTP Request:"
  ```

> **보안 주의**: 본 문서는 Private 레포 전용 운영 문서입니다. `.pem` SSH 키 파일과 `.env` 시크릿 원문은 절대 커밋하지 않으며, 로그·스크린샷 공유 시에도 토큰과 계좌번호를 마스킹합니다.

---

## 3. 09:02 자동 개시 및 장중 스케줄 동작 원리

별도 `cron`으로 프로세스를 띄우는 방식이 아니라, `systemd`로 **24시간 상시 실행 중인 `tape-pilot` 내부 시계(KST)**가 `config/strategy.yaml`을 기준으로 장중 스케줄을 자동 전환합니다.

### 조건식 전환 (`screener`)
`refresh_interval_seconds: 240`(4분 주기)마다 현재 KST 시각과 각 조건식의 `active_from` ~ `active_to`를 대조합니다.

| 조건식 이름 | 활성 시간 (KST) | 우선순위 (`priority`) |
|---|---|---|
| `TAPE_GAP_NEW_HIGH` | `09:02` ~ `09:40` | `1` |
| `TAPE_EARLY_BREAK` | `09:02` ~ `10:30` | `2` |
| `TAPE_PULLBACK_REBREAK` | `09:50` ~ `14:45` | `3` |

- 장외 시간에는 `fallback_watchlist`로 대기하며, `allow_fallback_trading: false` 설정으로 신규 매수가 차단됩니다.
- 개장 후 **`09:02` ~ `09:06`** 사이 첫 갱신 주기에 활성 시간대가 된 실제 조건식으로 자동 전환됩니다.

### 시간 리스크 게이트 (`risk`)
- **신규 진입 허용 시작**: `entry_start_time: "09:02"`
- **점심 횡보장 신규 진입 차단**: `entry_blackout_windows: ["11:30-14:00"]`
- **신규 진입 허용 종료**: `entry_end_time: "15:15"`
- **전량 강제 청산**: `force_close_time: "15:18"` (KRX 15:20 마감 동시호가 직전)

---

## 4. 키움 API 트러블슈팅 및 조건식 사전 검증

### `8050` IP 미등록 에러 발생 시
1. 서버의 아웃바운드 IPv4를 확인합니다 (현재 `54.116.196.213`).
   ```bash
   curl -4 -s ifconfig.me
   ```
2. `openapi.kiwoom.com`에 로그인한 뒤 **실전투자** 계좌의 APP KEY 관리 화면에서 해당 IPv4가 등록되어 있는지 확인하고 저장합니다.
3. 서비스를 재기동한 뒤 로그에서 `8050` 경고가 소멸되었는지 확인합니다.
   ```bash
   sudo systemctl restart tape-pilot
   journalctl -u tape-pilot -n 80 --no-pager | grep -iE "8050|error|warn"
   ```

### 장외 실계좌 조건식 목록(`CNSRLST`) 수동 검증 절차
실계좌 Read-Only 키(`KIWOOM_DATA_APP_KEY` / `KIWOOM_DATA_APP_SECRET`, 비어 있으면 `KIWOOM_APP_KEY` / `KIWOOM_APP_SECRET` 폴백)로 `wss://api.kiwoom.com:10000/api/dostk/websocket`에 로그인한 뒤 `CNSRLST`를 호출해 3종 조건식 등록 여부를 확인합니다.

```bash
cd ~/tape-pilot
.venv/bin/python - <<'PY'
import asyncio
import json

import httpx
import websockets
from dotenv import dotenv_values

TARGETS = [
    "TAPE_GAP_NEW_HIGH",
    "TAPE_EARLY_BREAK",
    "TAPE_PULLBACK_REBREAK",
]

env = dotenv_values(".env")
app_key = (env.get("KIWOOM_DATA_APP_KEY") or env.get("KIWOOM_APP_KEY") or "").strip()
app_secret = (env.get("KIWOOM_DATA_APP_SECRET") or env.get("KIWOOM_APP_SECRET") or "").strip()
if not app_key or not app_secret:
    raise SystemExit("ERROR: KIWOOM_DATA_APP_KEY/SECRET (or KIWOOM_APP_KEY/SECRET) missing in .env")


async def main() -> None:
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(
            "https://api.kiwoom.com/oauth2/token",
            json={
                "grant_type": "client_credentials",
                "appkey": app_key,
                "secretkey": app_secret,
            },
            headers={"Content-Type": "application/json;charset=UTF-8"},
        )
        resp.raise_for_status()
        payload = resp.json()
        token = str(payload.get("token") or payload.get("access_token") or "").strip()
        if not token:
            raise SystemExit(f"ERROR: token missing (return_code={payload.get('return_code')})")

    async with websockets.connect("wss://api.kiwoom.com:10000/api/dostk/websocket") as ws:
        await ws.send(json.dumps({"trnm": "LOGIN", "token": token}))
        while True:
            raw = await ws.recv()
            msg = json.loads(raw)
            if msg.get("trnm") == "PING":
                await ws.send(raw)
                continue
            if msg.get("trnm") == "LOGIN":
                if str(msg.get("return_code")) != "0":
                    raise SystemExit(f"LOGIN failed: {msg.get('return_code')} {msg.get('return_msg')}")
                break

        await ws.send(json.dumps({"trnm": "CNSRLST"}))
        while True:
            raw = await ws.recv()
            msg = json.loads(raw)
            if msg.get("trnm") == "PING":
                await ws.send(raw)
                continue
            if msg.get("trnm") == "CNSRLST":
                raw_data = msg.get("data") or []
                found: dict[str, str] = {}
                for entry in raw_data:
                    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                        found[str(entry[1]).strip()] = str(entry[0]).strip()
                    elif isinstance(entry, dict):
                        name = str(
                            entry.get("name", entry.get("condition_name", entry.get("cond_nm", "")))
                        ).strip()
                        seq = str(
                            entry.get("seq", entry.get("index", entry.get("cond_seq", "")))
                        ).strip()
                        if name and seq != "":
                            found[name] = seq
                print(f"Total conditions returned: {len(found)}")
                for target in TARGETS:
                    seq = found.get(target)
                    status = f"OK (seq={seq})" if seq is not None else "MISSING"
                    print(f"- {target}: {status}")
                break


asyncio.run(main())
PY
```

> **주의 (계좌당 WebSocket 1세션 제한)**: 키움 API는 계좌당 WebSocket 세션을 **1개만 허용**합니다. 임시 `CNSRLST` 검증 스크립트를 실행하면 기존 연결에 영향을 줄 수 있으므로, 실행 직후 아래 명령어로 백그라운드 `tape-pilot` 서비스의 WS 연결이 정상 유지 또는 자동 재연결되었는지 반드시 확인하세요.

```bash
journalctl -u tape-pilot -n 40 --no-pager | grep -iE "WS|reconnect|CNSRLST|error|warn"
```
