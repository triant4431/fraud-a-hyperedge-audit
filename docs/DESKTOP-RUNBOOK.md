# 데스크톱 실행 안내 (주제 A) — 결정 확정 후 사용

**상태: 초안.** `DECISIONS-W1.md`의 결정(다운로드 방식 A1/A2, 실행 방식 B1/B2, OS, 저장소 전달)이 확정되기 전에는 쓰지 않는다. 아래 명령은 B1(사용자가 직접 실행), A1(수동 다운로드)을 가정한다. Windows는 PowerShell 기준, Linux는 같은 명령을 `/` 경로로 쓴다.

## 0. 원칙
- Kaggle 토큰이나 계정 정보는 저장소·로그·박스로 보내지 않는다.
- 원시 데이터(`data/raw/`)는 데스크톱 밖으로 내보내지 않는다. 박스로 보내는 것은 아래 "회수 파일"뿐이다.
- 지정된 커밋에서만 실행한다. 실행 전 `git rev-parse HEAD`가 안내받은 해시와 같은지 확인한다.

## 1. 준비 (한 번)
1. Python 3.13을 설치한다(python.org 또는 uv). NVIDIA 드라이버는 최신으로 한다(신경망을 쓸 때만 필요).
2. 저장소를 받는다: `git clone https://github.com/<계정>/fraud-a-hyperedge-audit.git fraud-a` 후 `cd fraud-a`. (WSL2는 §1-W 참고)
3. 가상환경을 만들고 패키지를 설치한다.
   ```powershell
   py -3.13 -m venv .venv; .\.venv\Scripts\Activate.ps1
   python -m pip install -r env\requirements-core.txt
   # (선택, 신경망) python -m pip install -r env\requirements-gpu-cu132.txt --index-url https://download.pytorch.org/whl/cu132
   ```
4. 데이터 없이 테스트한다: `python -m unittest discover -s tests -v`. 마지막 줄이 `OK`여야 한다.
5. 환경을 보고한다: `python scripts\env_report.py > out\env_report.json`(`out\` 폴더는 먼저 만든다).

## 1-W. Windows 데스크톱: WSL2(Ubuntu) 사용 시
Windows 위 Ubuntu에서 Linux 명령으로 실행한다. 저장소와 데이터는 WSL 파일시스템(`~/`)에 둔다(`/mnt/c`는 느리다).
1. **WSL2·Ubuntu 설치**(관리자 PowerShell): `wsl --install -d Ubuntu-24.04` → 재부팅 → Ubuntu 사용자 생성. 확인: `wsl -l -v`에서 VERSION 2.
2. **NVIDIA 드라이버는 Windows에만 설치**한다(RTX 5070 지원 최신 Game Ready/Studio 드라이버). WSL 안에 Linux용 드라이버를 설치하지 않는다. 확인: Ubuntu에서 `nvidia-smi`.
   - CUDA 툴킷은 따로 필요 없다. PyTorch cu132 휠이 CUDA 런타임을 포함한다. 툴킷이 필요하면 NVIDIA의 "WSL-Ubuntu" 전용 패키지만 쓴다. RTX 5070 + cu132 동작은 **미확인**이다(W2 파일럿에서 확인).
3. **Python 3.13**(Ubuntu 24.04 기본은 3.12): uv 권장.
   ```bash
   sudo apt update && sudo apt install -y git curl build-essential
   curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env
   uv python install 3.13
   ```
4. **받기·설치·테스트**
   ```bash
   cd ~ && git clone https://github.com/<계정>/fraud-a-hyperedge-audit.git fraud-a && cd fraud-a
   git checkout <안내받은 커밋 해시>
   uv venv --python 3.13 .venv && source .venv/bin/activate
   uv pip install -r env/requirements-core.txt
   # (선택, 신경망) uv pip install -r env/requirements-gpu-cu132.txt --index-url https://download.pytorch.org/whl/cu132
   python -m unittest discover -s tests -v        # 마지막 줄 OK
   mkdir -p out && python scripts/env_report.py > out/env_report.json
   ```
5. **데이터**: Windows에서 받은 zip을 `cp /mnt/c/Users/<사용자>/Downloads/ieee-fraud-detection.zip ~/fraud-a/data/raw/` 후 `cd data/raw && unzip *.zip`.
6. **실행** (고정 그리드 91회, 주 분할 60/20/20, 재현 70/15/15, 모드 pit/pf/fo): 먼저 `python3 scripts/validate_grid.py configs/grid_g2_frozen.json` 및 `python3 scripts/run_grid.py --dry-run`으로 확인한다. 합성 스모크 예: `python scripts/run_grid.py --backend numpy_logreg --synthetic 3000 --out out/smoke`. 실데이터 명령은 W2에 §3에 추가한다.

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

## 6. 결과 업로드: `results` 브랜치 규칙
공개 저장소이므로 **집계 결과만** 올린다. 코드는 `main`, 결과는 `results` 브랜치.
- 경로: `results/<RUN_ID>/` 아래 허용 파일만 — `summary.json`, `manifest.json`, `env_report.json`, `data_manifest.json`, `<run>/metrics.json`. 그 밖의 파일(로그, `*.npz`, `*.local_predictions/`, CSV·parquet, 특징 파일, 모델)은 금지.
- 절차:
  ```bash
  git fetch origin && git switch results || git switch --orphan results   # 처음 한 번만 orphan
  mkdir -p results/<RUN_ID> && cp out/<RUN_ID>/summary.json results/<RUN_ID>/   # 허용 파일만 복사
  for d in out/<RUN_ID>/*/; do r=$(basename "$d"); [ -f "$d/metrics.json" ] && mkdir -p results/<RUN_ID>/$r && cp "$d/metrics.json" results/<RUN_ID>/$r/; done
  git add results/<RUN_ID>
  git show origin/main:scripts/check_tracked.py > /tmp/check_tracked.py && python /tmp/check_tracked.py   # FAIL이 하나라도 있으면 커밋하지 않는다
  git commit -m "results: <RUN_ID> (code <main 커밋 해시>)" && git push origin results
  ```
- 커밋 메시지에 결과를 만든 `main` 커밋 해시를 적는다. 강제 푸시(`--force`)와 `--no-verify`는 쓰지 않는다. 잘못 올렸으면 직접 고치지 말고 연락한다(공개 이력은 지워지지 않는다).
