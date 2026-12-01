# fraud-a — 주제 A: IEEE-CIS 하이퍼엣지 구성 누수 감사와 콜드스타트 이득

상태: W1 골격(2026-12-01 KST). 실데이터는 없다. 박스에서는 합성 데이터 테스트만 실행한다.

- `configs/experiment.toml`: 시간 분할(60/20/20), 동시각 제외, 키, 창(1일·7일), 콜드스타트, 평가·가설 판정 값. TBD 항목은 G2에서 고정한다.
- `src/fraud_a/`
  - `split.py`: 시간순 분할.
  - `pit_features.py`: 과거 전용 단일 키 집계, 이전 거래 수.
  - `invariance.py`: 미래 데이터 불변성 검사.
  - `config.py`: 설정 검증.
- `tests/`: 브루트포스 대조, 동시각 제외, 불변성, 분할 경계 테스트(합성 데이터).
- `scripts/env_report.py`: 환경 보고. `scripts/data_manifest.py`: 원시 데이터 메타데이터(해시·행 수·컬럼)만 출력.
- `env/`: 고정 버전과 기기별 설치 안내(`ENVIRONMENT.md`). `docs/INVARIANCE-TEST.md`: 불변성 테스트 설계.

실행: `python -m unittest discover -s tests -v`(pytest로도 가능).
