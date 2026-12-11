"""개발 환경 점검: Python, PyTorch, GPU(MPS), 웹캠이 준비됐는지 확인한다.

실행: uv run python scripts/check_env.py
"""

import platform
import sys
import time

import cv2
import torch

from handover_vision.device import get_device, synchronize


def benchmark_matmul(device: torch.device, size: int = 2048, repeat: int = 10) -> float:
    """큰 행렬 곱을 반복해서 평균 시간(ms)을 잰다."""
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    # 첫 실행은 초기화 비용이 섞여 있어서 측정에서 뺀다 (워밍업)
    a @ b
    synchronize(device)

    start = time.perf_counter()
    for _ in range(repeat):
        a @ b
    synchronize(device)
    return (time.perf_counter() - start) / repeat * 1000


def check_webcam(index: int = 0) -> bool:
    cap = cv2.VideoCapture(index)
    ok, frame = cap.read()
    cap.release()
    if ok:
        h, w = frame.shape[:2]
        print(f"  웹캠 {index}: OK ({w}x{h})")
    else:
        print(f"  웹캠 {index}: 실패 (카메라 권한을 확인하세요)")
    return ok


def main() -> None:
    print("[1] 기본 정보")
    print(f"  Python : {sys.version.split()[0]}")
    print(f"  OS     : {platform.platform()}")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  OpenCV : {cv2.__version__}")

    print("\n[2] 장치")
    device = get_device()
    print(f"  MPS 사용 가능 : {torch.backends.mps.is_available()}")
    print(f"  CUDA 사용 가능: {torch.cuda.is_available()}")
    print(f"  선택된 장치   : {device}")

    print("\n[3] 속도 비교 (2048x2048 행렬 곱)")
    cpu_ms = benchmark_matmul(torch.device("cpu"))
    print(f"  CPU      : {cpu_ms:7.1f} ms")
    if device.type != "cpu":
        dev_ms = benchmark_matmul(device)
        print(f"  {device.type.upper():<9}: {dev_ms:7.1f} ms  ({cpu_ms / dev_ms:.1f}배)")

    print("\n[4] 웹캠")
    check_webcam()


if __name__ == "__main__":
    main()
