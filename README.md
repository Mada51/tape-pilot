# Tape-Pilot

키움증권 REST API / WebSocket(모의투자 기본)과 초저지연 LLM 의사결정 엔진(최신 Gemini `LLM_MODEL` Helium/Neon + `thinking_level`, OpenAI/Ollama 호환 지원)을 결합한 Python `asyncio` 기반 **KRX 장중 단타(Scalping) 자동매매 봇**입니다.

자세한 아키텍처와 Phase별 구현 계획은 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)를 참고하세요.
실운영 대시보드 접속, 서버 관리 명령어, 스케줄 및 키움 API 트러블슈팅은 [docs/operations.md](docs/operations.md)를 참고하세요.

---

## 주요 특징

- **KRX 전용 & 모의투자 안전 기본값**: 모의투자(`paper`)에서 NXT 주문을 차단하고 KRX 기준만 허용합니다. 실전(`live`) 실행에는 `BOT_MODE=live`와 `CONFIRM_LIVE_TRADING=YES` 이중 확인이 필요합니다.
- **우선순위 Token Bucket Rate Limiter & WS 자동 복구**: 긴급 청산/주문(`HIGH`)이 스크리너 조회(`LOW`)에 밀리지 않도록 우선순위 큐를 적용하며, WebSocket 끊김 시 지수 백오프로 재연결하고 기존 감시 종목 구독을 자동 복구합니다.
- **현행 KRX 호가단위(2023년 개정)**: 가격대별 7개 구간(1 / 5 / 10 / 50 / 100 / 500 / 1,000원) 및 경계값 스텝 이동을 정확히 처리합니다.
- **오프라인 리플레이 (`BOT_MODE=replay`)**: 장외 시간에도 녹화/합성 틱으로 전체 매매 파이프라인과 LLM 응답 지연·슬리피지를 검증합니다.
- **Raw SQL SQLite & 실시간 웹 대시보드**: ORM 없이 명시적 트랜잭션으로 로그를 기록하고 일별 매매 일지를 CSV로 내보냅니다.

---

## 빠른 시작

### 1. 설치 (Python 3.11+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. 환경변수 설정

`.env.example`을 복사해 `.env`를 생성하고 키움 API 키와 LLM API 키를 입력합니다. (`.env`는 `.gitignore`에 등록되어 있습니다.)

```bash
cp .env.example .env
```

주요 환경변수 (`src/tape_pilot/config.py` 기준):

| 변수명 | 기본값 | 설명 |
|---|---|---|
| `BOT_MODE` | `paper` | 실행 모드 (`replay` / `paper` / `live`) |
| `CONFIRM_LIVE_TRADING` | _(빈 값)_ | `BOT_MODE=live` 사용 시 반드시 `YES` 설정 |
| `STRATEGY_CONFIG_PATH` | `config/strategy.yaml` | 전략·성향 프리셋·리스크 설정 YAML 경로 |
| `SQLITE_DB_PATH` | `data/tape_pilot.db` | SQLite 데이터베이스 경로 |
| `KIWOOM_APP_KEY` / `KIWOOM_APP_SECRET` | _(필수: paper/live)_ | 키움 REST API 인증 키 |
| `KIWOOM_ACCOUNT_NO` | _(필수: paper/live)_ | 키움 계좌번호 |
| `KIWOOM_EXCHANGE` | `KRX` | 주문 거래소 (모의투자는 KRX만 지원) |
| `KIWOOM_REST_RATE_LIMIT_PER_SEC` | `3.0` | REST 초당 요청 제한 |
| `LLM_PROVIDER` | `gemini` | LLM 제공자 (`gemini` / `openai_compat` / `mock`) |
| `LLM_MODEL` | `gemini-helium` | 실시간 스캘핑 모델 ID (Helium 계열 / OpenAI / Ollama; `scripts/probe_llm.py`로 확인) |
| `LLM_REVIEW_MODEL` | `gemini-4-neon` | 정밀 판단·사후 복기용 모델 ID (Neon 계열) |
| `GEMINI_API_KEY` | _(필수: gemini)_ | Gemini API 키 (`google-genai` SDK `thinking_level` 사용) |
| `OPENAI_BASE_URL` / `OLLAMA_BASE_URL` | `https://api.openai.com/v1` | OpenAI 또는 로컬 Ollama 호환 엔드포인트 |

전략 프리셋(`aggressive` 기본, `confidence >= 0.60`), `llm.thinking_level`(`low` 기본), `fallback_watchlist`, 트레일링 스탑(`0.5%`), 일일 최대 손실(`-5.0%`), 장마감 강제 청산(`15:18`) 등은 [config/strategy.yaml](config/strategy.yaml)에서 조정할 수 있습니다.

### 3. 키움 공식 API 명세 문서 배치 및 스모크 프로브

- 키움 모의투자 REST/WS 및 `CNSRLST` 조건식 확인:
  ```bash
  python scripts/probe_kiwoom_paper.py --symbol 005930 --condition TAPE_EARLY_BREAK --packets 3
  ```
- 사용 가능한 Gemini 모델 목록 확인 및 `LLM_MODEL` 지연시간(`latency_ms`)·Strict JSON 검증:
  ```bash
  python scripts/probe_llm.py --thinking-level low
  ```

### 4. 오프라인 리플레이 및 모의투자 실행

- **오프라인 리플레이 (시나리오 A/B/C 완주, API 키 불필요)**:
  ```bash
  python -m tape_pilot.main --mode replay --speed max --no-dashboard
  ```
- **리플레이 + 실시간 웹 대시보드** (`http://127.0.0.1:8000`, 10배속):
  ```bash
  python -m tape_pilot.main --mode replay --speed 10.0 --dashboard
  ```
- **키움 모의투자 실시간 실행 + 0B/0D 패킷 녹화**:
  ```bash
  python -m tape_pilot.main --mode paper --record --dashboard
  ```

### 5. 테스트 및 린트 검증

```bash
ruff check src tests scripts
pytest -v
```

---

## 구현 진행 현황

- [x] **Phase 1**: 프로젝트 골격, 설정/보안, 도메인 모델 & KRX 호가단위, 키움 OAuth/Rate Limiter/REST/WebSocket 코어
- [x] **Phase 2**: 단일 WS 조건검색 멀티플렉싱(`CNSRLST`/`CNSRREQ`/`CNSRCLR`), 종목 선정기(`screener`, `fallback_watchlist`), 실시간 피처 집계(`market_data`) & `TickRecorder`
- [x] **Phase 3**: 로컬 2단계 트리거 엔진(`triggers.py`), KRX 호가창 `TAPE_EARLY_BREAK` 프롬프트·압축 JSON(`prompts.py`), `BaseLLMProvider`(Gemini `thinking_level` / OpenAI·Ollama / Mock) & `scripts/probe_llm.py`
- [x] **Phase 4**: `RiskManager`, 0ms `PositionMonitor`(하드 TP/SL·트레일링 스탑·`CLOSING` 이중매도 차단), `KiwoomBroker`/`ReplayPaperBroker`, Raw SQL WAL SQLite 저장소 & 일별 CSV 내보내기(`exports/journal_YYYYMMDD.csv`)
- [x] **Phase 5**: 합성 단타 리플레이 시나리오 A/B/C(`data/replays/`), 통합 오케스트레이터(`main.py`, 1초 하우스키핑·EOD 강제청산·우아한 종료) & 리플레이 콘솔 리포트
- [x] **Phase 6**: FastAPI + 바닐라 HTML/CSS/JS 실시간 웹 모니터링 대시보드(SSE `/api/stream` + 수동 제어 버튼 3종)