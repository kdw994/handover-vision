# handover-vision

"가위 줘"라고 말하면 카메라로 물건을 찾고, 어디를 어떻게 잡을지와 사람 손이 안전한지를 로봇에게 알려주는 비전 시스템입니다.

> 개발 중입니다. 진행 상황은 [PLAN.md](PLAN.md)를 참고하세요.

## 실행 환경

- Python 3.12, [uv](https://docs.astral.sh/uv/)
- Apple Silicon(MPS), NVIDIA GPU(CUDA), CPU 모두 지원

```bash
uv sync
uv run python scripts/check_env.py
```
