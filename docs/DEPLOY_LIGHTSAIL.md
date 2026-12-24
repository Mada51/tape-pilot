# AWS Lightsail 배포 및 운영 가이드 (Ubuntu 24.04 LTS · 서울 리전)

`tape-pilot`을 AWS Lightsail(서울 리전 `ap-northeast-2`, Ubuntu 24.04 LTS)에 배포하고 평일 KRX 장 시간(`08:45 ~ 15:25 KST`)에만 자동 기동·안전 종료하도록 구성하는 절차입니다.

---

## 1. Lightsail 인스턴스 권장 사양 및 초기 세팅

- **리전 / OS**: 서울 (`ap-northeast-2`) / **Ubuntu 24.04 LTS**
- **권장 플랜**: 최소 **1 GB RAM / 2 vCPU** (실시간 WS + SQLite + 대시보드 + pip 업데이트 안정성을 위해 **2 GB RAM** 권장)
- **네트워크 방화벽**: SSH(`22`)만 허용하고 **대시보드 포트 `8000`은 외부에 열지 않습니다** (아래 4번 Cloudflare Tunnel로 안전하게 연결).

SSH 접속 후 저장소를 `/home/ubuntu/tape-pilot`에 클론하고 초기 세팅 스크립트를 실행합니다.

```bash
cd /home/ubuntu
git clone https://github.com/Mada51/tape-pilot.git
cd tape-pilot
bash deploy/setup_lightsail.sh
```

`deploy/setup_lightsail.sh`가 수행하는 작업:
1. 서버 타임존 `Asia/Seoul` 설정 (`timedatectl`)
2. 시스템 패키지 설치 (`python3`, `python3-venv`, `python3-pip`, `git`, `sqlite3`)
3. `.venv` 생성 및 `pip install -e ".[dev]"`
4. `.env`가 없을 경우 `.env.example` 복사 후 `chmod 600 .env` 적용
5. `data/`, `logs/`, `exports/` 디렉토리 생성

### `.env` 설정 및 실연동 스모크 테스트

```bash
nano /home/ubuntu/tape-pilot/.env
```

필수 항목을 입력합니다 (`BOT_MODE=paper`, `KIWOOM_APP_KEY`, `KIWOOM_APP_SECRET`, `KIWOOM_ACCOUNT_NO`, `LLM_PROVIDER=gemini`, `LLM_MODEL`, `GEMINI_API_KEY`, `DASHBOARD_HOST=127.0.0.1`, `DASHBOARD_PORT=8000`).

```bash
# 키움 모의투자 REST/WS + TAPE_EARLY_BREAK 조건식 seq 점검
.venv/bin/python scripts/probe_kiwoom_paper.py --symbol 005930 --condition TAPE_EARLY_BREAK --packets 3

# Gemini 모델 목록 및 Strict JSON 지연시간(latency_ms) 점검
.venv/bin/python scripts/probe_llm.py --thinking-level low

# 오프라인 리플레이로 전체 파이프라인 최종 확인
.venv/bin/python -m tape_pilot.main --mode replay --speed max --no-dashboard
```

---

## 2. `systemd` 서비스 및 평일 자동 기동/종료 타이머 등록

`deploy/systemd/`의 유닛 5개를 시스템에 등록합니다.

- `tape-pilot.service`: `--mode paper --record --dashboard` 실행, `KillSignal=SIGINT` + `TimeoutStopSec=30`으로 종료 시 WebSocket 해제, SQLite 정리, 당일 CSV 매매일지 자동 내보내기 보장
- `tape-pilot-start.timer`: 평일(`Mon..Fri`) KST **08:45** 자동 시작 (`Persistent=false`)
- `tape-pilot-stop.timer`: 평일(`Mon..Fri`) KST **15:25** 안전 종료 (봇 내부 15:18 `EOD_CLOSE` 강제 청산 완료 후 정리)

```bash
sudo cp /home/ubuntu/tape-pilot/deploy/systemd/tape-pilot*.service /etc/systemd/system/
sudo cp /home/ubuntu/tape-pilot/deploy/systemd/tape-pilot*.timer /etc/systemd/system/
sudo systemctl daemon-reload

# 평일 08:45 시작 / 15:25 종료 타이머만 enable (본 서비스는 장외 자동 기동 방지를 위해 enable 하지 않음)
sudo systemctl enable --now tape-pilot-start.timer tape-pilot-stop.timer

# 등록된 타이머 다음 실행 시각 확인 (KST 기준)
systemctl list-timers --all 'tape-pilot*'
```

### 수동 제어 및 로그 확인

```bash
# 장중 수동 시작 / 안전 종료 / 상태 확인
sudo systemctl start tape-pilot.service
sudo systemctl stop tape-pilot.service
sudo systemctl status tape-pilot.service

# 실시간 로그 확인
journalctl -u tape-pilot.service -f
```

---

## 3. GitHub Actions CI/CD 및 Secrets 설정

[`.github/workflows/ci-deploy.yml`](../.github/workflows/ci-deploy.yml)은 `main` 브랜치 푸시 시:
1. `ruff check src tests scripts` + `pytest -v` 전체 테스트 실행
2. 테스트 통과 및 아래 3개 GitHub Secrets가 모두 등록된 경우에만 Lightsail에 SSH 접속해 `git pull --ff-only`, `.venv/bin/pip install -e .` 수행
3. `tape-pilot.service`가 **현재 실행 중일 때만** 안전 재시작(`sudo -n systemctl restart tape-pilot.service`)하고, 장외 시간에는 봇을 띄우지 않고 코드만 갱신

### GitHub Repository Secrets 등록

GitHub 저장소 **Settings > Secrets and variables > Actions > New repository secret**에 다음 3개를 추가합니다:

| Secret 이름 | 예시 / 설명 |
|---|---|
| `LIGHTSAIL_HOST` | Lightsail 고정 IP(Static IP) 또는 도메인 |
| `LIGHTSAIL_USER` | `ubuntu` |
| `LIGHTSAIL_SSH_KEY` | 배포용 SSH 개인키 전체 내용 (`-----BEGIN ... PRIVATE KEY-----` 포함) |

> **팁**: Lightsail 기본 키 대신 배포 전용 키(`ssh-keygen -t ed25519 -C "gh-actions-tape-pilot"`)를 만들어 공개키를 `~/.ssh/authorized_keys`에 추가하는 것을 권장합니다.

### 비밀번호 없는 `restart` 최소 권한 `sudoers` 설정 (필수)

GitHub Actions가 장중 실행 중일 때 `sudo -n systemctl restart tape-pilot.service`를 비밀번호 프롬프트 없이 실행하려면 서버에서 아래 한 줄을 등록합니다:

```bash
echo 'ubuntu ALL=(root) NOPASSWD: /usr/bin/systemctl restart tape-pilot.service' \
  | sudo tee /etc/sudoers.d/tape-pilot-deploy >/dev/null
sudo chmod 440 /etc/sudoers.d/tape-pilot-deploy
sudo visudo -cf /etc/sudoers.d/tape-pilot-deploy
```

---

## 4. Cloudflare Tunnel로 `127.0.0.1:8000` 대시보드 안전 연결

대시보드는 기본값(`DASHBOARD_HOST=127.0.0.1`, `DASHBOARD_PORT=8000`)으로 로컬 루프백에만 바인딩되므로, 외부 포트 개방 없이 **Cloudflare Tunnel (`cloudflared`)**로 HTTPS 접속을 구성합니다.

### 1) `cloudflared` 설치 (Ubuntu 24.04)

```bash
curl -fsSL https://pkg.cloudflare.com/cloudflare-main.gpg | sudo tee /usr/share/keyrings/cloudflare-main.gpg >/dev/null
echo 'deb [signed-by=/usr/share/keyrings/cloudflare-main.gpg] https://pkg.cloudflare.com/cloudflared any main' \
  | sudo tee /etc/apt/sources.list.d/cloudflared.list >/dev/null
sudo apt-get update && sudo apt-get install -y cloudflared
```

### 2) Cloudflare Zero Trust 대시보드에서 터널 생성 및 서비스 등록

1. **Cloudflare Zero Trust > Networks > Tunnels > Create a tunnel > Cloudflared** 선택
2. 터널 이름(예: `tape-pilot-lightsail`) 입력 후 발급된 토큰으로 서버에 서비스 등록:
   ```bash
   sudo cloudflared service install <YOUR_CLOUDFLARE_TUNNEL_TOKEN>
   sudo systemctl enable --now cloudflared
   ```
3. 터널의 **Public Hostname** 추가:
   - **Subdomain / Domain**: 예) `tape-pilot.yourdomain.com`
   - **Type**: `HTTP`
   - **URL**: `127.0.0.1:8000`
4. **접근 제어(필수 권장)**: 대시보드에 **Panic Close / 매수 일시정지** 수동 제어 버튼이 있으므로 **Cloudflare Zero Trust > Access > Applications**에서 본인 이메일 OTP 또는 Google 로그인 정책을 반드시 걸어 외부 접근을 차단하세요.

> **SSE 스트리밍 참고**: FastAPI `/api/stream`은 `Cache-Control: no-cache` 및 `X-Accel-Buffering: no` 헤더를 포함하므로 Cloudflare Tunnel을 통해 실시간 SSE 갱신이 그대로 동작합니다.
