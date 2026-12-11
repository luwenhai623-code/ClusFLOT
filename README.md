# ClusFLOT

Day 1 的代码、复现脚本和验收记录。Windows 验收使用 RTX 5060 Ti，POT 求解测试和 HARCNN CUDA 前后向测试均通过，MSCFL 在 Fashion-MNIST 上完成 5 轮。

## 下载与复现

完整 ZIP 包含 UCI-HAR、Fashion-MNIST、验收日志和复现说明。解压后查看 `START-HERE.md`。[Day 1 Release](../../releases/tag/day1-2026-12-11)

- [HARCNN 和 UCI-HAR 加载器](clusflot/har.py)
- [Windows 验收脚本](run-day1-windows.ps1)
- [Windows 验收记录](artifacts/windows-day1/)
- [MSCFL 上游固定版本](https://github.com/TaiyakiOffical/MSCFL/tree/66944d1d4fbe7a7b41cdc9396367538b3c1f325a)
