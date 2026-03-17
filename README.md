# 122_kotu - ComfyUI 图像抠图（背景移除）节点

本插件提供一个抠图节点：输入 RGB 图像，使用 RMBG-1.4 深度学习模型自动生成前景 alpha 遮罩，并输出带透明通道的 RGBA 图像与对应 `MASK`。

## 节点

- 名称：`122_kotu RMBG-1.4 Remove BG`
- 类：`KotuImageRemoveBackgroundRMBG14`
- 类别：`122_/image/matting`

### 输入

- `image` (`IMAGE`)：形状 `[B, H, W, C]`，值域 0-1，`C` 支持 1/3/4（会转换为 RGB 推理）

### 输出

- `image_rgba` (`IMAGE`)：形状 `[B, H, W, 4]`（RGBA）
- `alpha` (`MASK`)：形状 `[B, H, W]`（0-1）

## 模型下载与缓存

- 模型：`briaai/RMBG-1.4`（`model.pth`）
- 下载位置：`models/rembg/122_kotu/RMBG-1.4-model.pth`
- 缓存策略：进程内按设备类型缓存（CPU / CUDA 各一份）

## GPU / CPU

- 自动选择：优先使用 CUDA；若不可用则回退到 CPU

## 安装

将本目录放入：`custom_nodes/122_kotu/`，重启 ComfyUI。

## 工作流验证（Web UI）

1. 加载任意图片到工作流（例如 `Load Image`）
2. 连接到节点 `122_kotu RMBG-1.4 Remove BG`
3. 将 `image_rgba` 输出连接到 `Save Image` 即可导出带透明通道的 PNG

## 单元测试

在 ComfyUI 根目录执行：

```bash
python -m pytest custom_nodes/122_kotu/tests -q
```

如需跑真实模型下载与推理（会联网下载权重），可执行：

```bash
set KOTU_RUN_INTEGRATION=1
python -m pytest custom_nodes/122_kotu/tests -q
```

