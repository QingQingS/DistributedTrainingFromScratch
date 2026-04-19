"""基础工具函数"""


def divide(numerator: int, denominator: int) -> int:
    """整除，不整除时报错。"""
    assert numerator % denominator == 0, (
        f"{numerator} is not divisible by {denominator}"
    )
    return numerator // denominator


def get_partition_range(
    total_size: int, rank: int, world_size: int
) -> tuple[int, int]:
    """将 total_size 均匀分给 world_size 个 rank，返回 (start, end)。
    
    支持不整除：前 remainder 个 rank 多分一个元素。
    """
    base = total_size // world_size
    remainder = total_size % world_size

    if rank < remainder:
        start = rank * (base + 1)
        end = start + base + 1
    else:
        start = remainder * (base + 1) + (rank - remainder) * base
        end = start + base

    return (start, end)
