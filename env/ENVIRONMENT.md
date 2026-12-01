# 환경 명세 (주제 A)

| 기기 | 용도 | Python | 설치 |
| --- | --- | --- | --- |
| 데스크톱(RTX 5070 12 GB, RAM 48 GB, Windows 또는 Linux) | 본 실험 | 3.13 | `requirements-core.txt`. 신경망을 쓸 때만 `requirements-gpu-cu132.txt`(PyTorch cu132 인덱스) |
| M4(16 GB, macOS) | 개발·소표본 테스트 | 3.13 | `requirements-core.txt`. 필요할 때만 `requirements-m4.txt` |
| 박스(GPU 없음) | 코드·기록·합성 데이터 테스트 | 3.13.5 | 현재 pandas 3.0.6만 있음(테스트에 충분). 새 패키지는 설치하지 않음 |

절차(사용자 기기, 승인 후):
```sh
uv venv --python 3.13 .venv   # 또는 python -m venv
uv pip install -r env/requirements-core.txt
python -m pytest -q            # 합성 데이터 테스트. 데이터 없이 통과해야 함
python scripts/env_report.py > env_report.json   # 버전·GPU 정보. 이 파일만 박스로 회수
```
- 버전 근거(F): 2026-12-01 KST PyPI JSON과 download.pytorch.org 인덱스에서 확인했다.
  - cp313 wheel: pandas·numpy·pyarrow·scipy·scikit-learn은 win_amd64와 macOS arm64 모두 있다. lightgbm은 py3 wheel이 win_amd64, macOS arm64, manylinux x86_64용으로 있다.
  - torch 2.15.0+cu132와 +cu134는 win_amd64·linux x86_64용이 있다.
- (I) RTX 5070 지원 여부는 데스크톱에서 `env_report.py`로 확인한다.
- polars는 쓰지 않는다(pandas+pyarrow로 충분하고 의존성을 줄이기 위해).
- 시드: `configs/experiment.toml`의 `[eval].seeds`. LightGBM은 `seed`, `deterministic=True`, `num_threads`를 고정한다(G2에서 확정).
