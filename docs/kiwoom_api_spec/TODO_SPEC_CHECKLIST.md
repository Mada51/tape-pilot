# 키움증권 REST / WebSocket API 공식 명세 대조 체크리스트

키움증권 OpenAPI 포털에서 내려받은 공식 API 명세 문서(PDF / JSON / Excel 등)를 이 폴더(`docs/kiwoom_api_spec/`)에 배치한 뒤, 아래 항목들을 `src/tape_pilot/kiwoom/schemas.py`와 1:1 대조하여 확정합니다.

> **주의**: 키움 REST API는 엔드포인트 경로, `api-id` 헤더, JSON 필드명, 코드값이 하나라도 다르면 오류가 발생합니다. 현재 `schemas.py`에는 키움 REST API 표준 규칙 기반의 초안이 반영되어 있으며, 실연동(`BOT_MODE=paper`) 전 반드시 아래 항목을 공식 문서와 대조해야 합니다.

---

## 1. 베이스 URL 및 인증 (`/oauth2/token`)
- [ ] **모의 REST Base URL**: `https://mockapi.kiwoom.com`
- [ ] **실전 REST Base URL**: `https://api.kiwoom.com` (공식 문서 확인)
- [ ] **모의 WebSocket URL**: `wss://mockapi.kiwoom.com:10000/api/dostk/websocket`
- [ ] **실전 WebSocket URL**: `wss://api.kiwoom.com:10000/api/dostk/websocket` (공식 문서 확인)
- [ ] **토큰 발급 엔드포인트**: `POST /oauth2/token`
  - [ ] 요청 필드명: `grant_type` (`"client_credentials"`), `appkey`, `secretkey`
  - [ ] 응답 필드명: `token` (또는 `access_token`), `token_type`, `expires_dt` (`YYYYMMDDHHMMSS` 형식 여부 또는 `expires_in` 초 단위 여부)
  - [ ] 모의/실전 토큰 유효기간 및 재발급 제한 정책

## 2. 공통 HTTP 헤더 및 응답 규격
- [ ] 요청 헤더:
  - `api-id`: TR 코드 (예: `kt10000`)
  - `authorization`: `Bearer {token}` (소문자/대문자 헤더명 무관 여부)
  - `Content-Type`: `application/json;charset=UTF-8`
  - 연속조회 헤더: `cont-yn`, `next-key` (페이지네이션 필요 TR)
- [ ] 공통 응답 성공/실패 판정 필드:
  - `return_code` (`0` 또는 `"0"`이 정상인지 확인)
  - `return_msg`
- [ ] 초당 호출 제한(Rate Limit):
  - 모의투자 계좌 초당/분당 REST 요청 한도 및 HTTP 429 응답 형식

## 3. 주문 TR (`api-id`: `kt10000` ~ `kt10003`)
- [ ] **공통 주문 엔드포인트 경로**: `POST /api/dostk/ordr` (TR별 경로 분리 여부 확인)
- [ ] **KRX 거래소 구분 필드**: `dmst_stex_tp` 값 `"KRX"` 고정 여부 (모의투자 NXT 불가)
- [ ] **매수 주문 (`kt10000`)**:
  - [ ] 요청 필드: `dmst_stex_tp`, `stk_cd`, `ord_qty`(문자열 여부), `ord_uv`(시장가 시 `""` vs `"0"`), `trde_tp`(지정가 `"0"`, 시장가 `"3"` 코드 확인), `cond_uv`
  - [ ] 응답 필드: `ord_no`, `dmst_stex_tp`, `return_code`, `return_msg`
- [ ] **매도 주문 (`kt10001`)**:
  - [ ] 요청 필드: `kt10000`과 동일 여부 확인
  - [ ] 응답 필드: `ord_no` 등
- [ ] **정정 주문 (`kt10002`)**:
  - [ ] 요청 필드: `dmst_stex_tp`, `orig_ord_no`, `stk_cd`, `mdfy_qty`, `mdfy_uv`, `mdfy_cond_uv`
  - [ ] 응답 필드: `ord_no`, `base_orig_ord_no`, `mdfy_qty`
- [ ] **취소 주문 (`kt10003`)**:
  - [ ] 요청 필드: `dmst_stex_tp`, `orig_ord_no`, `stk_cd`, `cncl_qty` (`"0"`이 전량 취소인지 확인)
  - [ ] 응답 필드: `ord_no`, `base_orig_ord_no`, `cncl_qty`
- [ ] 계좌번호 전달 방식: OAuth 토큰에 계좌가 귀속되는지, 요청 바디에 계좌번호 필드가 별도로 필요한지 확인

## 4. 계좌 / 예수금 / 주문가능금액 TR (`kt00001`, `kt00010` 등)
- [ ] **공통 계좌 엔드포인트 경로**: `POST /api/dostk/acnt`
- [ ] **예수금/계좌조회 (`kt00001`)**:
  - [ ] 요청 필드: `qry_tp` (예: `"2"` 일반조회 / `"3"` 추정조회)
  - [ ] 응답 필드: `entr`(예수금), `ord_alow_amt`(주문가능금액), `d1_entra`, `d2_entra` 등
- [ ] **주문가능금액 조회 (`kt00010`)**:
  - [ ] 요청 필드: `stk_cd`, `trde_tp`, `uv`, `io_amt`, `trde_qty`, `exp_buy_unp` 등 필수/선택 여부
  - [ ] 응답 필드: `ord_alow_amt` (또는 `profa_ch` / `ord_psbl_amt` 등 정확한 키 확인)
- [ ] **보유 종목 잔고 조회 TR (Phase 4 동기화용)**:
  - [ ] 잔고 목록 조회 `api-id` (예: `kt00018` 계좌평가잔고내역 또는 `kt00004` 계좌평가현황) 및 배열 키/종목별 보유수량·평균단가 필드명 확인

## 5. 스크리너 순위 조회 TR (Phase 2 연동용)
- [ ] **순위 조회 엔드포인트 경로**: `POST /api/dostk/rkinfo` (예상)
- [ ] 거래대금 상위 `api-id` (예: `ka10032`) 및 요청/응답 필드명
- [ ] 전일대비 등락률 상위 `api-id` (예: `ka10027`) 및 요청/응답 필드명
- [ ] 거래량 급증 / 체결강도 상위 `api-id` (예: `ka10023` 등) 및 요청/응답 필드명
- [ ] **모의투자 서버 지원 여부**: 모의서버에서 위 `ka*` TR이 정상 응답하는지, 실패/빈 응답 시 `fallback_watchlist` 전환 동작 확인

## 6. WebSocket 프로토콜 및 실시간 FID (`0B`, `0D`, `00`, `04`)
- [ ] **로그인 프레임**: `{"trnm": "LOGIN", "token": "..."}` 및 로그인 성공 응답 포맷 (`return_code`)
- [ ] **구독 등록 (`REG`) / 해제 (`REMOVE`) 프레임**:
  - `trnm`: `"REG"` / `"REMOVE"`
  - `grp_no`, `refresh` (`"1"` 기존 유지 vs `"0"` 덮어쓰기 의미 확인!)
  - `data`: `[{"item": ["005930"], "type": ["0B", "0D"]}]`
  - 계좌 실시간(`00`, `04`) 등록 시 `item` 값 (`[""]` 또는 `[]`) 확인
- [ ] **Heartbeat (`PING`) 프레임**: 서버에서 `{"trnm": "PING"}` 수신 시 그대로 에코 반환하는 규격 확인
- [ ] **실시간 데이터 푸시 (`trnm == "REAL"`) 구조 및 FID 번호 매핑**:
  - [ ] `0B` (주식체결): 현재가(`10`), 전일대비(`11`), 등락률(`12`), 누적거래량(`13`), 누적거래대금(`14`), 체결량(`15`), 체결시간(`20`), 매도호가(`27`), 매수호가(`28`), 체결강도(`228`), 부호/매수매도구분 규칙
  - [ ] `0D` (주식호가잔량): 호가시간(`21`), 매도호가 1~5 (`41`~`45` 또는 역순 확인), 매수호가 1~5 (`51`~`55`), 매도잔량 1~5 (`61`~`65`), 매수잔량 1~5 (`71`~`75`), 총매도잔량(`121`), 총매수잔량(`125`)
  - [ ] `00` (주문체결통보): 주문번호(`9203`), 원주문번호(`904`), 종목코드(`9001`), 주문상태(`913`), 주문수량(`900`), 주문가격(`901`), 미체결수량(`902`), 체결가(`910`), 체결량(`911`), 매도수구분(`907`)
  - [ ] `04` (잔고): 종목코드(`9001`), 보유수량(`930`), 매입단가(`931`), 현재가(`10`), 주문가능수량(`933`), 손익률(`8019`)

## 7. WebSocket 실시간 조건검색 (`CNSRLST`, `CNSRREQ`, `CNSRCLR`, `02`)
- [ ] **조건식 목록 조회 (`CNSRLST`)**:
  - 요청: `{"trnm": "CNSRLST"}`
  - 응답 `data` 형태: `[["0", "TAPE_EARLY_BREAK"], ...]` 배열 쌍인지 `[{"seq": ..., "name": ...}]` 객체 배열인지 확인
- [ ] **실시간 조건검색 등록 (`CNSRREQ`)**:
  - 요청: `{"trnm": "CNSRREQ", "seq": "<seq>", "search_type": "1", "stex_tp": "K"}` (KRX 고정, 최대 10건 제한)
  - 최초 충족 종목 응답 `data`의 종목코드 키(`jmcode` / `stk_cd` / `code` / `"A"` 접두사 여부) 확인
- [ ] **실시간 조건검색 해제 (`CNSRCLR`)**:
  - 요청: `{"trnm": "CNSRCLR", "seq": "<seq>"}`
- [ ] **실시간 편입/이탈 푸시 (`REAL`, `type="02"`)**:
  - FID 매핑: 조건식 일련번호(`841`), 조건식명(`842`), 편입/이탈 구분(`843`: `"I"` / `"D"`), 종목코드(`9001`) 확인

---

## 반영 절차
1. `.env`에 모의투자 키를 입력한 뒤 스모크 프로브를 실행해 실제 응답 JSON 키와 샘플 값(민감정보 자동 마스킹, `CNSRLST` 조건식 목록 및 `TAPE_EARLY_BREAK` `seq` 포함)을 확인합니다:
   ```bash
   python scripts/probe_kiwoom_paper.py --symbol 005930 --condition TAPE_EARLY_BREAK --packets 3
   ```
2. 공식 API 명세 파일(PDF/JSON/MD)을 `docs/kiwoom_api_spec/`에 추가하거나 위 프로브 출력을 공유해주시면서 *"docs/kiwoom_api_spec 문서를 참조해서 schemas.py와 TODO_SPEC_CHECKLIST.md를 대조·수정해 줘"*라고 요청하시면 모든 필드를 1:1 검증하여 업데이트합니다.
