# 데스크톱 실행 안내 (주제 A) — 결정 확정 후 사용

**상태: 초안.** `DECISIONS-W1.md`의 결정(다운로드 방식 A1/A2, 실행 방식 B1/B2, OS, 저장소 전달)이 확정되기 전에는 쓰지 않는다. 아래 명령은 B1(사용자가 직접 실행), A1(수동 다운로드)을 가정한다. Windows는 PowerShell 기준, Linux는 같은 명령을 `/` 경로로 쓴다.

## 0. 원칙
- Kaggle 토큰이나 계정 정보는 저장소·로그·박스로 보내지 않는다.
- 원시 데이터(`data/raw/`)는 데스크톱 밖으로 내보내지 않는다. 박스로 보내는 것은 아래 "회수 파일"뿐이다.
- 지정된 커밋에서만 실행한다. 실행 전 `git rev-parse HEAD`가 안내받은 해시와 같은지 확인한다.

## 1. 준비 (한 번)
1. Python 3.13을 설치한다(python.org 또는 uv). NVIDIA 드라이버는 최신으로 한다(신경망을 쓸 때만 필요).
2. 저장소를 받는다(전달 방식은 결정 4번에 따른다). 압축 파일이면 풀고, 그다음 `cd fraud-a`.
3. 가상환경을 만들고 패키지를 설치한다.
   ```powershell
   py -3.13 -m venv .venv; .\.venv\Scripts\Activate.ps1
   python -m pip install -r env\requirements-core.txt
   # (선택, 신경망) python -m pip install -r env\requirements-gpu-cu132.txt --index-url https://download.pytorch.org/whl/cu132
   ```
4. 데이터 없이 테스트한다: `python -m unittest discover -s tests -v`. 마지막 줄이 `OK`여야 한다.
5. 환경을 보고한다: `python scripts\env_report.py > out\env_report.json`(`out\` 폴더는 먼저 만든다).

## 2. 데이터 (A1)
1. 브라우저에서 Kaggle IEEE-CIS Fraud Detection 대회 페이지에 접속해 **본인이 직접 규칙에 동의**하고 데이터를 받는다.
2. `fraud-a\data\raw\`에 압축을 푼다. `data\`는 git에서 제외돼 있다.
3. 메타데이터를 만든다: `python scripts\data_manifest.py data\raw > out\data_manifest.json`.
   - 해시·행 수·컬럼·시간 범위·라벨 수만 담기고, 데이터 행은 담기지 않는다.

## 3. W2 파일럿 (안내받은 명령만 실행)
- 실측 항목: 전처리·학습·추론 시간, 최대 RAM·VRAM, 평가 구간 양성 수, 콜드스타트 집단 크기, 실데이터 불변성 검사 결과.
- 명령은 W2에 확정해 이 문서에 추가한다. 박스에서 합성 데이터로 먼저 검증한 것만 넣는다.

## 4. 회수 파일 (박스로 보내는 것)
- `out\env_report.json`, `out\data_manifest.json`, 이후 각 실행의 `out\<RUN_ID>\` 폴더 중 허용 목록만: `summary.json`, `*/metrics.json`, manifest, 로그.
- **보내지 않는 것:** `*.local_predictions\` 폴더(행 단위 라벨·점수). 데이터가 있는 PC에만 둔다.
- 보내기 전에 파일에 데이터 행이나 토큰이 없는지 확인한다(`data_manifest.json`은 컬럼 이름까지만 담는다).
- 박스는 받은 파일을 `runs/<RUN_ID>/raw/`에 두고 해시로 고정한다.

## 5. 문제가 생기면
- 오류 메시지 전체와 `env_report.json`을 보낸다. 데이터 행은 보내지 않는다.
