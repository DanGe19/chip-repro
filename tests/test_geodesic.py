import math
import torch
from chip.planner.release_world import geodesic_around_disk


def test_blocked_symmetric():
    p = torch.tensor([[-2.0, 0.0]]); g = torch.tensor([2.0, 0.0]); c = torch.tensor([0.0, 0.0])
    d, direc = geodesic_around_disk(p, g, c, 1.0)
    expect = 2 * math.sqrt(3) + math.pi / 3
    assert abs(float(d[0]) - expect) < 1e-4
    # 切点在 (-0.5, ±0.866)，方向应有明显的横向分量
    assert abs(float(direc[0, 1])) > 0.5


def test_unblocked_is_straight():
    p = torch.tensor([[-2.0, 2.0]]); g = torch.tensor([2.0, 2.0]); c = torch.tensor([0.0, 0.0])
    d, direc = geodesic_around_disk(p, g, c, 1.0)
    assert abs(float(d[0]) - 4.0) < 1e-5 and abs(float(direc[0, 1])) < 1e-6


def test_sidestep_reduces_geodesic():
    """往旁边横移（已经在绕的路上）应当让绕行距离变短——这正是之前直线距离给不出的梯度。"""
    g = torch.tensor([2.0, 0.0]); c = torch.tensor([0.0, 0.0])
    d0, _ = geodesic_around_disk(torch.tensor([[-2.0, 0.0]]), g, c, 1.0)
    d1, _ = geodesic_around_disk(torch.tensor([[-1.5, 1.0]]), g, c, 1.0)
    straight0 = 4.0; straight1 = math.hypot(3.5, 1.0)
    assert straight1 < straight0 + 0.1          # 直线距离几乎没变 → 没有梯度
    assert float(d1) < float(d0) - 0.3          # 绕行距离明显变短 → 有梯度


def test_geodesic_point_consistent():
    from chip.planner.release_world import geodesic_point
    import random
    random.seed(0)
    for _ in range(200):
        p = (random.uniform(-3, -1), random.uniform(-0.6, 0.6)); g = (random.uniform(1, 3), random.uniform(-0.6, 0.6))
        c, R = (0.0, 0.0), 0.8
        total = float(geodesic_around_disk(torch.tensor([p]), torch.tensor(g), torch.tensor(c), R)[0][0])
        prev = p
        for L in [0.2 * k for k in range(1, 40)]:
            pt, rest = geodesic_point(p, g, c, R, L)
            assert math.hypot(pt[0] - c[0], pt[1] - c[1]) >= R - 1e-3          # 永远不进圆
            if rest > 0:
                assert abs(rest + L - total) < 1e-3                             # 剩余 + 已走 = 全长
                assert abs(math.hypot(pt[0] - prev[0], pt[1] - prev[1]) - (0.2 if L > 0.2 else math.hypot(pt[0]-p[0], pt[1]-p[1]))) < 0.21
            else:
                assert pt == g
            prev = pt


def test_geodesic_point_straight():
    from chip.planner.release_world import geodesic_point
    pt, rest = geodesic_point((0, 2), (4, 2), (2, 0), 1.0, 1.0)
    assert abs(pt[0] - 1.0) < 1e-6 and abs(pt[1] - 2.0) < 1e-6 and abs(rest - 3.0) < 1e-6
