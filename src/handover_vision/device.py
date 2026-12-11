"""학습·추론에 쓸 장치를 자동으로 고른다.

같은 코드가 맥(MPS), Colab(CUDA), GPU 없는 노트북(CPU)에서 모두 돌도록
장치 선택을 이 함수 한 곳에만 둔다.
"""

import torch


def get_device() -> torch.device:
    # 우선순위: NVIDIA GPU(CUDA) > Apple GPU(MPS) > CPU
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device: torch.device) -> None:
    """GPU 작업이 끝날 때까지 기다린다.

    GPU 연산은 비동기로 실행돼서, 기다리지 않고 시간을 재면
    실제보다 훨씬 빠르게 측정된다.
    """
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
