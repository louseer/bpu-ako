# Pre-Convert QAT `.bc` 等价图变换目录与数学不变量

## 1. 四大内置等价变换 Pass 家族

| Pass 代号 | 精度等级 | 核心变换 | 严格数学与量化不变量 |
|---|---|---|---|
| `E-CSE` | **E0 (`0-byte`)** | 迭代量化感知全局 CSE 与展开循环不变量提升 | 算子同名、纯函数无副作用、输入 SSA 值相同（或 `hbir.constant` 形状/dtype/`sha256(bytes)` 完全一致）、全部语义属性一致（大 `ArrayAttr`/`DenseElementsAttr` 逐元素 SHA256 防截断碰撞） |
| `E-REDUND` | **E0 (`0-byte`)** | ① 互逆 `transpose` 对消除；② 相邻同签名 `const_fake_quant` 消除；③ 恒等 `reshape`/`cast_type` 消除；④ 静态区间证明 `[-65504, +65504]` 内的 `f16 clip(-65504, +65504)` 消除；⑤ 标量二元算子下沉 `concat(const, dyn)` 编译期折叠常量半边；⑥ 单参/广播二元算子前移至单消费者 `hbir.tile` 之前 | 静态区间证明保证被消 `clip` 输入无 `NaN/±Inf`；`tile` 广播轴标量运算对每个坐标逐比特 IEEE-754 恒等 |
| `E-FUSE` | **E0 (`0-byte`)** | 同输入激活与同输入 `FakeQuant` 的兄弟 `1x1 hbir.conv` / `hbir.linear`（支持 `constant [Out,In,1,1] -> fq(axis=0) -> reshape [Out,In] -> linear`）横向合批 + 顺序贪心分块 | 仅当各分支均为 `no_out_fq` 或共享完全相同的标量 `out_fq` 时合批；线性层直接静态拼接 `values` 与 `min/max` `ArrayAttr` 生成原生单权重 `const_fake_quant(axis=0)` |
| `E-WARP-BATCH` | **E0 (`0-byte`)** | 同源通道连续切片 `feat[1, B*C, H, W]` + 同源网格连续帧切片 `grid[B, H, W, 2]` 的 `B >= 2` 路单帧 `hbir.warp([1, H, W, C], [1, H, W, 2])` 扇出-拼接结构，合批为单个 `reshape [B,C,H,W] -> B-batch hbir.warp -> reshape [1,B*C,H,W]`（`dt_3in1` 实测 `-352 us / -33.8 MB`） | 仅当 `B` 路的 `feat_fq`、`grid_fq`、`out_fq`（均为标量 per-tensor）及 `warp` 插值/边界属性完全一致且切片在通道/Batch 轴连续无间隙时触发；**严禁**对单帧 `hbir.warp` 做空间行分带切分（`+121~+340 us` Halo 边界税），**严禁**为迁就 `warp` 拆分下游 `Conv1x1` 输入通道（`+265 us`），**严禁**仅提取 `qnt`/重排单帧 `warp` 顺序（`+99 us` L1M 驻留拉长） |
| `E1-COMMUTE` | **E1 (`cos>=0.999`，后置独立分支)** | `hbir.resize2d` 上采样与 `1x1 hbir.conv(C_out <= C_in)` 交换顺序（低分辨率先算卷积） | 实数域仿射凸组合严格恒等，定点舍入顺序微调；仅在 E0 封板后独立 `ako/e1-opt` 分支开启 `--allow-e1-commute` |
| `E1-RMSNORM` | **E1 (`cos>=0.9999`，后置独立分支)** | 手写分解态 `x * rsqrt(reduce_mean(x * x, dims=[-1], keepDim=true) + eps)` 折叠为原生 `hbir.rms_norm`（降级为硬件 `b30vpu.rmsnorm_head`） | 实数域代数恒等，消除 5 算子间中间 `f16` 往返舍入与落盘；在独立 E1 分支开启 `--allow-e1-rmsnorm` |
| `E1-MIXED-FUSE` | **E1 (`cos>=0.9999`，后置独立分支)** | 允许具有不同输出标量 `FakeQuant` scale 的同输入兄弟 `1x1 Conv / Linear` 横向合批，`slice` 后接回各自分支原本的 `out_fq` | 实数域线性投影严格恒等，在独立 E1 分支开启 `--allow-e1-mixed-out-fq` |

## 2. 模型专属 `bc_patch.py` 编写规范

当模型存在领域特定的代数化简机会（例如静态坐标网格预计算、多步去噪特定常量折叠）时，在 `bc_patch.py` 中实现：

```python
def apply_pre_convert_bc_patch(module, spec: dict) -> dict:
    """仅改写 pre-convert QAT HBIR (`hbir.*` + `qnt.*`)，返回修改统计字典。"""
    # 1. 使用 replace_all_uses_with 替换死支路，不要对 live overlay op 直接调 op.erase()
    # 2. 新建算子务必使用原锚点算子的 op.location 保留 #hbdk.track 溯源信息
    # 3. 严禁修改 flatten_inputs / flatten_outputs 签名
    return {"custom_rewrites": 0}
```

## 3. 硬红线

1. **绝不触碰 `convert()` 后的 `.bc`**：任何时候不得将 `convert()` 后的 backend `.bc` 送入本工具或手工编辑 backend `.bc` 算子。
2. **保护自动 Flash-SDPA**：启用 `--verify-convert-preflight` 自动核验改写前后 `convert()` 展开统计中的 `sdpa` 算子数量不发生任何降级。
