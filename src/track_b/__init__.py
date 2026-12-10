import os

# GPU 행렬곱을 결정적으로 돌리려면 cuBLAS 초기화 전에 있어야 한다(docs/track_b/plan.md 4절).
# 패키지 첫 import 시점에 두면 어느 모듈에서 torch를 먼저 불러도 적용된다.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
