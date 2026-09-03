# DNF Pixel Perfect Color Lock

用于 Krea2 原画转像素工作流的三个确定性节点：

- `DNFSpatialChromaLock`：保留生成图的亮度、轮廓与像素结构，只从空间对齐的原画恢复 Cb/Cr 色度；不是 RGB 图片叠加。
- `DNFReferencePaletteFinalize`：从原画提取参考调色板，并为彩色像素预留指定颜色槽，避免大面积灰背景耗尽 64 色调色板。
- `DNFPixelPerfectFinalize`：只对人物前景恢复原图色度和明暗层次，把全部调色板名额留给人物，并清理断点、孔洞与孤立颗粒后重建连续外轮廓。v2.1 为头部预留独占色板与额外亮度层级，外轮廓按邻近固有色加深，不再强制压成黑色。输出原背景成品、纯绿背景成品和人物遮罩。

默认建议：空间色度强度 `1.0`、色度模糊 `1.0`；64 色中 `48` 色预留给彩色区域，阈值 `0.06`，无抖动、最近邻 4 倍预览。


完美像素精修建议：遮罩阈值 `0.065`、参考颜色 `1.0`、参考明暗 `0.48`、饱和度 `1.24`、人物专用 `192` 色、清理 `1` 次、外轮廓 `1` 像素、描边强度 `0.64`。

## 安装

正式发布后，在 ComfyUI Manager 的 `Custom Nodes Manager` 中搜索 `DNF Pixel Perfect Color Lock` 或 Registry ID `dnf-pixel-perfect`，安装后重启 ComfyUI。

节点位于 `DNF/Color Lock` 和 `DNF/Pixel Perfect` 分类。它们使用 ComfyUI 环境已有的 PyTorch、NumPy 与 Pillow，不需要额外模型或运行时安装脚本。

## Registry 发布

仓库维护者需要在 GitHub Actions secrets 中添加 `REGISTRY_ACCESS_TOKEN`，然后在 Actions 页手动运行 `Publish to Comfy Registry`。Registry 路径为 `yifu23333/dnf-pixel-perfect`，当前版本为 `2.1.0`。
