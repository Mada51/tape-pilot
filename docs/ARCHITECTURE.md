# Tape-Pilot 아키텍처 설계 및 Phase별 구현 계획

키움증권 REST API / WebSocket(모의투자 기본, 환경변수로 실전 전환)과 초저지연 LLM 의사결정 엔진을 결합한 Python 기반 **장중 단타(Scalping) 자동매매 봇(`tape-pilot`)**의 확정 아키텍처 및 Phase 1~6 구현 계획입니다.

---

## 1. 핵심 설계 원칙

1. **비동기 이벤트 드리븐 (`Python 3.11+`, `asyncio`)**
   - `httpx`(비동기 REST), `websockets`(실시간 체결/호가/주문통보), `aiosqlite`(비동기 Raw SQL 로깅), `FastAPI`(실시간 대시보드)를 비동기 이벤트 루프에서 논블로킹으로 구동합니다.
2. **KRX 전용 & 모의투자 안전 기본값**
   - 모의투자는 대체거래소(NXT) 주문을 지원하지 않으므로 모든 주문 요청은 **KRX 기준**으로 강제합니다.
   - 기본 실행 모드는 오프라인 `replay` 또는 모의투자 `paper`이며, 실전(`live`) 전환은 이중 환경변수 확인(`BOT_MODE=live` + `CONFIRM_LIVE_TRADING=YES`) 없이는 기동을 차단합니다.
3. **LLM과 하드 리스크 레이어의 완전 분리**
   - LLM은 `BUY` / `SELL` / `HOLD` 의사결정과 목표 익절/손절 비율만 제안합니다.
   - 최종 주문 가능 여부·포지션 한도·일일 손실 서킷브레이커·실시간 하드 익절/손절/트레일링 스탑 실행은 지연 없는 로컬 결정론적 코드(`risk`)가 강제합니다.
4. **동일 파이프라인 기반 오프라인 리플레이 (`BOT_MODE=replay`)**
   - 장외 시간에도 녹화/합성된 `0B`(체결) · `0D`(호가) 스트림을 동일한 `market_data → triggers → llm_agent → risk → broker → sqlite` 파이프라인으로 통과시켜 전체 루프와 LLM 응답 지연·슬리피지를 검증합니다.
5. **키움 API 명세 분리 (`docs/kiwoom_api_spec/`)**
   - 키움 REST/WS의 `api-id`, 엔드포인트 경로, JSON 필드명(`stk_cd`, `ord_qty` 등)은 `src/tape_pilot/kiwoom/schemas.py` 한 곳에 집중 매핑하고, 검증이 필요한 항목은 [TODO_SPEC_CHECKLIST.md](kiwoom_api_spec/TODO_SPEC_CHECKLIST.md)로 관리합니다. 공식 API 명세 문서 배치 시 비즈니스 로직 변경 없이 1:1 대조·수정할 수 있습니다.
6. **민감정보 철저 분리**
   - 키움 App Key/Secret, 계좌번호, LLM API Key는 절대 하드코딩하지 않고 `.env`(gitignore)와 `.env.example`로 분리하며, 런타임에서는 `SecretStr`로 보호합니다.

---

## 2. 실행 모드 (`BOT_MODE`)

| 모드 | 설명 | 시세/호가 소스 | 주문 체결 대상 | LLM 엔진 |
|---|---|---|---|---|
| `replay` | 오프라인 리플레이 (장외 검증용) | `data/replays/*.jsonl` (합성/녹화 틱) | `ReplayPaperBroker` (호가 기반 가상 체결 + 슬리피지/수수료) | Gemini / OpenAI호환 / `MockLLMProvider` |
| `paper` | 키움 모의투자 (기본 실연동 모드) | `wss://mockapi.kiwoom.com:10000/api/dostk/websocket` | `https://mockapi.kiwoom.com` (KRX 전용) | `LLM_MODEL` (Helium 기본, `thinking_level=low`) / OpenAI호환 |
| `live` | 키움 실전투자 (이중 가드 필수) | 실전 WS URL (환경변수/명세 기준) | 실전 REST URL (KRX 기준) | `LLM_MODEL` (Helium/Neon) / OpenAI호환 |

---

## 3. 전체 아키텍처 및 데이터 흐름

```mermaid
flowchart TD
    subgraph External["외부 / 입력 소스"]
        KWS["Kiwoom WebSocket<br/>(0B 체결, 0D 호가, 00 주문체결, 04 잔고)"]
        KREST["Kiwoom REST API<br/>(Priority Token Bucket Rate Limiter)"]
        REPLAY["Offline Replay Feed<br/>(data/replays/*.jsonl)"]
        LLMAPI["BaseLLMProvider<br/>(Gemini 2.5 Flash / OpenAI·Ollama / Mock)"]
    end

    subgraph Pipeline["Tape-Pilot Asyncio Core"]
        SCR["Step 1: Screener & WatchlistManager<br/>(3~5분 갱신 / fallback_watchlist / 5~10종목)"]
        MD["Step 2: MarketDataEngine<br/>(종목별 10s/1m/5m 링버퍼 & 피처 집계)"]
        TRG["Step 3-A: Local Trigger Engine<br/>(성향 프리셋 + 쿨다운 / 보유 재평가)"]
        AGENT["Step 3-B: LLM Decision Agent<br/>(압축 JSON 스냅샷 -> Strict JSON 출력)"]
        RISK["Step 4-A: RiskManager & PositionMonitor<br/>(하드 TP/SL + 트레일링 스탑 0.5% / KRX 호가단위)"]
        EXEC["Step 4-B: Order Executor & Position Tracker<br/>(KiwoomBroker / ReplayPaperBroker)"]
        DB[("SQLite via aiosqlite<br/>(Raw SQL + 명시적 트랜잭션 + CSV Export)")]
        DASH["Phase 6: FastAPI Dashboard<br/>(Vanilla HTML/CSS/JS + SSE/WebSocket)"]
    end

    KREST --> SCR
    SCR -- "구독 해제 -> 신규 구독" --> KWS
    KWS -- "0B / 0D" --> MD
    REPLAY -- "0B / 0D" --> MD
    MD -- "FeatureSnapshot" --> TRG
    MD -- "실시간 현재가 (0B)" --> RISK
    TRG -- "트리거 발동 이벤트" --> AGENT
    AGENT <--> LLMAPI
    AGENT -- "LLMDecision (Strict JSON)" --> RISK
    RISK -- "승인된 OrderIntent" --> EXEC
    RISK -- "하드 TP/SL/트레일링 즉시 청산" --> EXEC
    EXEC <--> KREST
    KWS -- "00 체결통보 / 04 잔고" --> EXEC
    AGENT --> DB
    RISK --> DB
    EXEC --> DB
    MD -. "실시간 상태 스트림" .-> DASH
    AGENT -. "결정 타임라인" .-> DASH
    EXEC -. "포지션/수익률" .-> DASH
```

### 이벤트 처리 흐름 요약
1. **종목 선정 (`09:00~`, 3~5분 주기)**: `Screener`가 조건에 맞는 후보 종목을 산출하면 `WatchlistManager`가 감시 목록(기본 5~10종목)을 갱신합니다. 모의투자 서버에서 순위 조회 TR이 실패하거나 빈 결과를 반환하면 `config/strategy.yaml`의 `fallback_watchlist`로 자동 전환해 중단을 방지합니다. **현재 보유 중인 종목은 교체 대상에서 보호**하며, 탈락 종목은 WebSocket 구독을 먼저 해제한 뒤 신규 종목을 구독합니다.
2. **피처 집계 (매 틱/호가 갱신 시 < 1ms)**: `MarketDataEngine`이 `0B`/`0D` 메시지를 종목별 슬라이딩 윈도우(10초, 1분, 5분) 링 버퍼에 적재하고, 호가 불균형·대량 호가벽·체결 수급·틱 가속도·VWAP 괴리율·1분 고/저가 돌파 피처를 실시간 갱신합니다.
3. **2단계 의사결정**:
   - **1차 로컬 트리거**: 진입 조건이 충족되고 종목별 쿨다운(15~30초)이 지난 경우에만 LLM을 호출합니다. 보유 종목은 20~30초 주기 또는 급격한 매도 체결 유입 시 재평가합니다.
   - **2차 LLM 판단**: 선택된 성향 프리셋(`aggressive` / `neutral` / `conservative`, 기본 `aggressive`)의 시스템 프롬프트와 압축 JSON 스냅샷을 전달해 Strict JSON 스키마 응답을 파싱합니다. 타임아웃이나 파싱 오류 시 안전하게 `HOLD`로 폴백합니다.
4. **리스크 검증 및 주문 실행**:
   - `RiskManager`가 성향 프리셋 기준 신뢰도 하한(`aggressive >= 0.60`), 최대 동시 보유 종목 수(`3`), 종목당 최대 비중(`20%`), 일일 최대 손실 서킷브레이커(`-5.0%`), 신규 진입 시간(`09:02~15:15`), 장마감 강제 청산(`15:18`), 중복 주문 락, 현행 KRX 호가단위 라운딩을 검증합니다.
   - 승인된 주문은 `OrderExecutor`가 실행(`kt10000`~`kt10003`, KRX 전용)하며, `00`(주문체결통보) 및 `04`(잔고) 스트림으로 포지션 상태를 동기화합니다.
   - **하드 익절/손절 + 트레일링 스탑**: 보유 포지션의 `take_profit_pct`, `stop_loss_pct`, 고점 대비 하락률 `trailing_stop_pct`(기본 `0.5%`)는 매 `0B` 체결 틱마다 로컬에서 즉시 평가해 LLM 지연을 기다리지 않고 청산합니다.
5. **저장소 및 실시간 모니터링**:
   - 모든 LLM 판단(`reason`, 스냅샷, `latency_ms`), 리스크 승인/거부, 주문/체결가·슬리피지(`slippage_bps`), 포지션 이력을 Raw SQL + 명시적 트랜잭션으로 SQLite에 저장하고, 일별 매매 일지를 CSV로 내보냅니다.
   - FastAPI 기반 실시간 웹 대시보드에서 감시 종목, 실시간 호가/체결 지표, 보유 포지션, LLM 의사결정 타임라인(`reason` 포함), 당일 누적 수익률을 브라우저로 실시간 모니터링합니다.

---

## 4. 모듈별 상세 설계

### 4.1 키움 API 인프라 (`src/tape_pilot/kiwoom/`)
- **인증 (`auth.py`)**:
  - `POST /oauth2/token`으로 액세스 토큰 발급 및 메모리 캐싱.
  - `asyncio.Lock` 기반 Single-flight 갱신으로 동시 요청 시 중복 토큰 발급 방지, 만료 5분 전 선제 갱신.
- **우선순위 Rate Limiter (`rate_limiter.py`)**:
  - 비동기 토큰 버킷(Token Bucket) + 우선순위 대기열(`HIGH` 긴급 청산/취소/주문 > `NORMAL` 잔고/주문가능금액 조회 > `LOW` 스크리너 순위 조회).
  - HTTP `429` 응답 시 지수 백오프 재시도.
- **REST Client (`rest_client.py` & `schemas.py`)**:
  - Base URL: 모의 `https://mockapi.kiwoom.com` (환경변수로 실전 URL 전환).
  - 공통 헤더: `api-id`, `authorization: Bearer <token>`, `Content-Type: application/json;charset=UTF-8`.
  - 주요 TR 매핑(상세 검증 항목은 [TODO_SPEC_CHECKLIST.md](kiwoom_api_spec/TODO_SPEC_CHECKLIST.md) 참조):
    - 주문: `kt10000`(매수), `kt10001`(매도), `kt10002`(정정), `kt10003`(취소) — **KRX 고정**
    - 계좌: `kt00010`(주문가능금액), `kt00001`(예수금/계좌조회)
    - 스크리너: 거래대금/등락률/체결강도/거래량 급증 순위 조회 TR
- **WebSocket Client (`ws_client.py`)**:
  - URL: 모의 `wss://mockapi.kiwoom.com:10000/api/dostk/websocket`.
  - 구독 대상: `0B`(주식체결), `0D`(주식호가잔량), `00`(주문체결통보), `04`(잔고).
  - 단절/오류 시 **지수 백오프(Jitter 포함)**로 자동 재연결하고, 메모리 내 구독 레지스트리를 순회해 기존 감시 종목과 계좌 스트림을 자동 복구.

### 4.2 Step 1: 장중 단타 종목 선정기 (`src/tape_pilot/screener/`)
- **추상 인터페이스 (`base.py`)**:
  - `ScreenerProvider` ABC:
    - `RankingRestScreener`: 키움 REST 순위 TR 조합(거래대금 상위 / 당일 등락률 `+2%~+15%` / 체결강도 상위 / 직전 대비 거래량 급증).
    - `ConditionSearchScreener`: 키움 조건검색식 실시간 편입/이탈 연동 확장 인터페이스.
- **Fallback 안전장치 (`fallback.py` / `ranking.py`)**:
  - 키움 모의투자 서버에서 순위 조회 TR이 오류를 반환하거나 빈 리스트를 줄 경우, `config/strategy.yaml`의 `screener.fallback_watchlist`로 자동 전환하여 봇이 멈추지 않고 감시를 지속.
- **WatchlistManager (`watchlist.py`)**:
  - 동시 감시 종목 수 상한(기본 5~10개), 현재 보유 포지션 종목 보호, 교체 시 이탈 종목 구독 해제 후 신규 종목 구독.

### 4.3 Step 2: 실시간 호가·체결 수집 및 피처 집계 (`src/tape_pilot/market_data/`)
- **슬라이딩 윈도우 링 버퍼 (`ring_buffer.py`)**: 종목별 10초 / 1분 / 5분 윈도우 + 당일 누적 VWAP O(1) 갱신.
- **실시간 피처 (`features.py`)**:
  - **호가 불균형**: 매수 1~5호가 총잔량 vs 매도 1~5호가 총잔량 비율, 스프레드(틱 수), 대량 호가벽 위치
  - **체결 수급**: 최근 10초/1분 매수 체결량 vs 매도 체결량, 체결강도 변화율, 틱 가속도(초당 체결 건수)
  - **가격 위치**: 당일 VWAP 대비 괴리율, 최근 1분 고가/저가 돌파 여부

### 4.4 Step 3: 이벤트 드리븐 LLM 의사결정 엔진 (`src/tape_pilot/llm_agent/`)
- **2단계 트리거 (`triggers.py`)**:
  - 진입 트리거(로컬 규칙 + 종목별 쿨다운 15~30초) 및 보유 종목 청산/재평가 트리거(20~30초 주기 또는 급격한 매도 체결 유입).
- **성향 프리셋 (`config/strategy.yaml` + `prompts.py`)**:
  - `aggressive` (기본값): 공격적 단타 모멘텀 추종 프롬프트 + `confidence >= 0.60`
  - `neutral`: 균형형 진입 프롬프트 + `confidence >= 0.70`
  - `conservative`: 보수적 확인 돌파 프롬프트 + `confidence >= 0.80`
- **Provider 추상화 (`providers.py`)**:
  - `BaseLLMProvider` ABC:
    - `GeminiProvider` (최신 `google-genai` SDK: `.env` `LLM_MODEL` 주입 — 스캘핑용 Helium / 복기용 Neon, `thinking_level="low"` 기본, 구형 `thinking_budget` 미사용)
    - `OpenAICompatibleProvider` (OpenAI API 및 로컬 Ollama `OLLAMA_BASE_URL` 지원)
    - `MockLLMClient` (결정론적 단위 테스트 및 오프라인 리플레이용)
  - Strict JSON Schema 출력 강제(Pydantic 검증) + 타임아웃/파싱 실패 시 안전 `HOLD` 폴백:
    ```json
    {
      "action": "BUY | SELL | HOLD",
      "confidence": 0.0,
      "order_type": "MARKET | LIMIT",
      "limit_price": 0,
      "allocation_pct": 0.2,
      "take_profit_pct": 1.5,
      "stop_loss_pct": 0.8,
      "reason": "호가 매수벽 지지 및 10초 체결강도 급증으로 단기 돌파 판단"
    }
    ```

### 4.5 Step 4: 리스크 관리 및 주문 실행 (`src/tape_pilot/risk/`, `src/tape_pilot/execution/`)
- **현행 KRX 호가단위 유틸 (`models/krx_tick.py`, 2023년 개정 기준)**:
  | 가격 구간 | 호가단위 |
  |---|---|
  | 2,000원 미만 | 1원 |
  | 2,000원 이상 ~ 5,000원 미만 | 5원 |
  | 5,000원 이상 ~ 20,000원 미만 | 10원 |
  | 20,000원 이상 ~ 50,000원 미만 | 50원 |
  | 50,000원 이상 ~ 200,000원 미만 | 100원 |
  | 200,000원 이상 ~ 500,000원 미만 | 500원 |
  | 500,000원 이상 | 1,000원 |
- **확정 기본 리스크 파라미터 (`config/strategy.yaml`)**:
  - 최대 동시 보유 종목 수: `3`
  - 종목당 최대 비중: `20%` (`0.20`)
  - 일일 최대 손실 서킷브레이커: `-5.0%` (모의계좌 실험용 기본값, 설정 변경 가능)
  - 신규 진입 허용 시간: `09:02 ~ 15:15`
  - 장마감 강제 청산 시각: `15:18` (KRX 정규장 마감 동시호가 `15:20` 직전)
  - 중복/진행 중 주문 종목별 락
- **하드 익절/손절 + 트레일링 스탑 모니터 (`risk/position_monitor.py`)**:
  - 매 `0B` 체결 틱마다 포지션별 장중 최고가(`high_water_mark`)를 갱신합니다.
  - 하드 익절(`take_profit_pct`), 하드 손절(`stop_loss_pct`), **트레일링 스탑(고점 대비 하락률, 기본 `0.5%`, 활성화 기준/옵션 설정 가능)** 도달 시 즉시 시장가 청산 시그널을 발사합니다.
- **주문 실행기 (`execution/`)**:
  - `KiwoomBroker`: `kt10000`~`kt10003` (KRX 전용), 미체결 타임아웃 취소/정정, `00`/`04` 체결·잔고 동기화.
  - `ReplayPaperBroker`: 현재 호가창 기준 가상 체결 + 슬리피지/수수료·거래세 모델.

### 4.6 저장소 (Raw SQL) 및 CSV 내보내기 (`src/tape_pilot/storage/`)
- **ORM 미사용 원칙**: `aiosqlite` 위에서 **Raw SQL + 명시적 트랜잭션 관리(`BEGIN` / `COMMIT` / `ROLLBACK`)**로 구현합니다.
- **테이블**: `llm_decisions`, `orders`, `fills`, `positions`, `daily_snapshots`.
- **일별 매매 일지 CSV 내보내기 (`exporter.py`)**: 지정 날짜의 체결·포지션·손익·슬리피지·LLM `reason`을 CSV 파일로 출력하는 유틸 및 CLI 제공 (`*.csv`는 `.gitignore` 처리).

### 4.7 실시간 웹 모니터링 대시보드 (`src/tape_pilot/dashboard/`)
- **기술 스택**: `FastAPI` + 바닐라 `HTML / CSS / JS` + **SSE(Server-Sent Events) 또는 WebSocket** 실시간 푸시.
- **표시 항목**:
  1. 현재 감시 종목(Watchlist) 및 스크리너 상태(정상 / Fallback 활성 여부)
  2. 종목별 실시간 호가/체결 지표(호가 잔량비, 스프레드, 10초/1분 체결강도, 틱 가속도, VWAP 괴리율)
  3. 보유 포지션 현황(진입가, 현재가, 평가손익, 고점 대비 드로다운/트레일링 스탑 라인, TP/SL 라인)
  4. LLM 의사결정 타임라인(시각, 종목, `action`, `confidence`, `latency_ms`, `reason`, 리스크 승인/거부 사유)
  5. 당일 누적 수익률(실현 + 평가 손익) 및 서킷브레이커 잔여 여유치
- **확장성**: 텔레그램/슬랙 등 메신저 알림은 이벤트 버스 구독자 형태로 추후 손쉽게 붙일 수 있도록 분리합니다.

---

## 5. 디렉토리 구조

```text
tape-pilot/
├── docs/
│   ├── ARCHITECTURE.md                 # 확정 아키텍처 및 Phase 1~6 계획
│   └── kiwoom_api_spec/
│       └── TODO_SPEC_CHECKLIST.md      # 공식 명세 대조용 TR/필드 체크리스트
├── config/
│   └── strategy.yaml                   # 성향 프리셋, 스크리너/Fallback, 트리거, 리스크 파라미터
├── data/
│   ├── replays/                        # MODE=replay용 합성/녹화 틱·호가 JSONL
│   └── .gitkeep                        # SQLite DB(*.db)는 .gitignore 제외
├── src/
│   └── tape_pilot/
│       ├── __init__.py
│       ├── main.py                     # 엔트리포인트 (replay / paper / live 오케스트레이터)
│       ├── config.py                   # Pydantic Settings (.env + strategy.yaml 로더)
│       ├── logging_setup.py            # 구조화 로깅 설정 (logs/ 선택 출력)
│       ├── models/
│       │   ├── __init__.py
│       │   ├── krx_tick.py             # 2023년 개정 현행 KRX 호가단위 계산/라운딩
│       │   ├── market.py               # TradeTick, OrderbookSnapshot, FeatureSnapshot
│       │   ├── decision.py             # LLMDecision(Strict JSON), TriggerEvent, Preset
│       │   └── order.py                # OrderIntent, OrderRecord, FillEvent, Position
│       ├── kiwoom/
│       │   ├── __init__.py
│       │   ├── exceptions.py           # 키움 API/인증/주문/WS 예외 타입
│       │   ├── schemas.py              # 키움 REST TR & WS(0B/0D/00/04) 필드 매핑
│       │   ├── auth.py                 # OAuth2 토큰 발급/캐싱/Single-flight 갱신
│       │   ├── rate_limiter.py         # 우선순위 지원 비동기 Token Bucket
│       │   ├── rest_client.py          # httpx 비동기 REST 클라이언트 (KRX 강제)
│       │   └── ws_client.py            # websockets 클라이언트 (지수 백오프 재연결/구독복구)
│       ├── screener/                   # Phase 2: 랭킹, 조건검색 추상화, Fallback, Watchlist
│       ├── market_data/                # Phase 2: 10s/1m/5m 링버퍼, 피처 집계, TickRecorder
│       ├── llm_agent/                  # Phase 3: 2단계 트리거, 프리셋 프롬프트, BaseLLMProvider
│       ├── risk/                       # Phase 4: RiskManager, PositionMonitor(TP/SL/Trailing)
│       ├── execution/                  # Phase 4: BaseBroker, KiwoomBroker, ReplayPaperBroker
│       ├── storage/                    # Phase 4: aiosqlite Raw SQL 리포지토리 + CSV Exporter
│       ├── replay/                     # Phase 5: JSONL 리플레이 피드 및 합성 시나리오
│       └── dashboard/                  # Phase 6: FastAPI + Vanilla HTML/CSS/JS 실시간 대시보드
├── tests/
│   ├── unit/                           # Phase별 단위 테스트
│   └── integration/                    # Phase 5~6 통합 테스트
├── .env.example                        # config.py와 1:1 일치하는 환경변수 템플릿
├── .gitignore                          # .env, data/*.db, logs/, *.csv 제외
├── pyproject.toml                      # 의존성 및 pytest/ruff 설정
└── README.md                           # 프로젝트 소개, 설정 가이드, 실행/테스트 방법
```

---

## 6. Phase별 구현 및 검증 계획 (Phase 1 → Phase 6)

각 Phase는 **구현 → 단위/통합 테스트 또는 실행 검증 통과 → 사용자 승인** 순서로 진행합니다.

### Phase 1: 프로젝트 골격, 설정/보안, 키움 REST/WS 코어 인프라
- **구현 내용**:
  - `pyproject.toml`, `.gitignore`, `.env.example`, `config/strategy.yaml`, `README.md`, `docs/kiwoom_api_spec/TODO_SPEC_CHECKLIST.md`
  - `config.py`(Pydantic Settings + `strategy.yaml` 로더 + 실전 이중 가드), `logging_setup.py`
  - 도메인 모델(`models/`) 및 2023년 개정 현행 KRX 호가단위 유틸(`models/krx_tick.py`)
  - 키움 코어 인프라(`kiwoom/`): OAuth2 `auth.py`, 우선순위 `rate_limiter.py`, TR/WS 매핑 `schemas.py`, `rest_client.py`(`kt10000`~`kt10003`, `kt00010`, `kt00001`, KRX 강제), `ws_client.py`(`0B`/`0D`/`00`/`04`, 지수 백오프 재연결 & 구독 자동 복구)
- **검증 기준**:
  - `pytest` 단위 테스트 통과: 설정·실전 가드, KRX 7개 구간 호가단위 경계값 및 라운딩, `LLMDecision` Strict JSON 검증, OAuth Single-flight 갱신, 우선순위 Token Bucket 속도 제한, REST KRX 강제 및 429/401 처리, WS 단절 후 지수 백오프 재연결 및 기존 감시 종목 구독 복구.

### Phase 2: 종목 선정기(`screener`) & 실시간 피처 집계(`market_data`)
- **구현 내용**:
  - `ScreenerProvider` 추상화(`RankingRestScreener`, `ConditionSearchScreener`), 실패/빈 결과 시 `fallback_watchlist` 자동 전환, `WatchlistManager`(최대 5~10종목, 보유종목 보호, 구독 해제 → 신규 구독)
  - 종목별 10초/1분/5분 링 버퍼, 호가 불균형/스프레드 틱 수/대량 호가벽, 체결 수급/체결강도 변화율/틱 가속도, 당일 VWAP 괴리율/1분 고저가 돌파 집계기, `TickRecorder`
- **검증 기준**:
  - `pytest` 단위 테스트 통과: 슬라이딩 윈도우 만료, 호가벽·VWAP·체결강도·틱 가속도 계산 정확성, 스크리너 실패 시 `fallback_watchlist` 전환, Watchlist 교체 시 WS unsubscribe → subscribe 순서 및 보유종목 보호.

### Phase 3: 2단계 트리거 & LLM 의사결정 엔진(`llm_agent`)
- **구현 내용**:
  - 로컬 진입 트리거 + 종목별 쿨다운(15~30초) + 보유종목 재평가 트리거
  - 성향 프리셋(`aggressive` / `neutral` / `conservative`) 프롬프트 및 압축 JSON 스냅샷 빌더
  - `BaseLLMProvider` (`GeminiProvider` — `LLM_MODEL` Helium/Neon + `thinking_level`, `OpenAICompatibleProvider` OpenAI/Ollama 지원, `MockLLMClient`) + Strict JSON Schema 파싱 및 타임아웃/오류 `HOLD` 폴백 + `scripts/probe_llm.py`
- **검증 기준**:
  - `pytest` 단위 테스트 통과: 트리거 발동·쿨다운, 성향 프리셋별 `confidence`·프롬프트 전환, Gemini/OpenAI호환 요청 포맷(Mock HTTP), 깨진 JSON/타임아웃 `HOLD` 폴백.

### Phase 4: 리스크 관리(`risk`), 주문 실행(`execution`), Raw SQL 저장소(`storage`)
- **구현 내용**:
  - `RiskManager`(성향별 `confidence`, 최대 3종목, 20% 비중, 일일 `-5.0%` 서킷브레이커, `09:02~15:15` 진입, `15:18` 강제 청산, 중복 락)
  - `PositionMonitor`(실시간 틱 기반 하드 TP/SL + 고점 대비 **트레일링 스탑 0.5%**)
  - `KiwoomBroker`(KRX 주문, 미체결 타임아웃 취소/정정, `00`/`04` 동기화) & `ReplayPaperBroker`(호가 기반 가상 체결 + 슬리피지/수수료·세금)
  - `aiosqlite` **Raw SQL + 명시적 트랜잭션** 리포지토리 & 일별 매매 일지 **CSV 내보내기 유틸**
- **검증 기준**:
  - `pytest` 단위 테스트 통과: 리스크 가드 위반 차단, 트레일링 스탑 및 하드 TP/SL 발동, 트랜잭션 롤백/커밋, 슬리피지(bps) 기록 및 CSV 내보내기 파일 검증.

### Phase 5: 오프라인 리플레이(`BOT_MODE=replay`) 완주 & 메인 오케스트레이터 통합
- **구현 내용**:
  - `ReplayFeed` + 합성 단타 시나리오 JSONL(돌파 익절, 트레일링 스탑 청산, 거짓 돌파 손절, 횡보 관망)
  - `main.py` 통합 오케스트레이터(`replay` / `paper` / `live`, graceful shutdown) & 리플레이 결과 리포트 CLI
- **검증 기준**:
  - `BOT_MODE=replay`로 전체 파이프라인(*호가 급변 → 트리거 → LLM JSON → 리스크 검증 → 가상 체결 → 트레일링/하드 청산 → SQLite 기록 + CSV 내보내기*) E2E 통합 테스트 및 실행 검증 통과.

### Phase 6: 실시간 웹 모니터링 대시보드 (`dashboard`)
- **구현 내용**:
  - `FastAPI` 백엔드 + 인메모리 상태/이벤트 브로드캐스터(SSE 또는 WebSocket) + 바닐라 `HTML/CSS/JS` 프론트엔드
  - 감시 종목, 실시간 호가/체결 지표, 보유 포지션(TP/SL/트레일링 스탑), LLM 의사결정 타임라인(`reason` 포함), 당일 누적 수익률 실시간 표시
- **검증 기준**:
  - FastAPI 엔드포인트 및 SSE/WS 스트림 통합 테스트 + `BOT_MODE=replay` 연동 실시간 UI 갱신 검증.
