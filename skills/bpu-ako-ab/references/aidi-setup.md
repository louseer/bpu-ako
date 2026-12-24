# AIDI 交互开发机与共享开发板

本 skill 在一台 AIDI 交互开发机上运行：Linux shell，Python 3.10 以上，装有 `torch`、
`horizon_plugin_pytorch` 和公司内网的 hbdk4 三个包，并且能直接用公钥登录两块共享 BPU 开发板。
编译、导出和上板都在这一台机器上完成，不需要芯片服务器，也不需要 C++ 编译器源码。

## 1. Python 和内网包

用一个独立 venv，不修改全局 pip 配置：

```bash
python3 -m venv ~/venvs/ako
source ~/venvs/ako/bin/activate
PIP_CONFIG_FILE=/dev/null pip install -i https://art-internal.hobot.cc/artifactory/api/pypi/pypi-local/simple \
  hbdk4_compiler_internal==<version> hbdk4_march==<version> \
  hbdk4_runtime_aarch64_unknown_linux_gnu_nash==<version>
PIP_CONFIG_FILE=/dev/null pip install -f <internal custom-algo-pypi path> horizon_plugin_pytorch==<version>
```

要点：

- `hbdk4_compiler_internal`、`hbdk4_march`、`hbdk4_runtime_aarch64_unknown_linux_gnu_nash` 三个包的版本必须一致；
- `horizon_plugin_pytorch` 的 wheel 在内部 custom-algo-pypi 的 `-f` 目录，版本和 hbdk4 配套；
- `bpu-offchip-perf` 的 `references/offchip-boards.md` 记录了可用的内网源地址，装包时照它配置。

核对版本：

```bash
python3 -c "import hbdk4, horizon_plugin_pytorch; print(hbdk4.__version__, horizon_plugin_pytorch.__version__)"
hbdk4-perf --help | head -20
```

## 2. 定位 runner 目录

`init_workspace.py --runner-dir` 指向 hbdk4 runtime 包里面的 aarch64 nash 目录，它包含
`hbrt4-run-model-nash` 和配套的 `.so`：

```bash
python3 - <<'PY'
import os, hbdk4
base = os.path.dirname(os.path.abspath(hbdk4.__file__))
print(os.path.join(base, "runtime", "aarch64_unknown_linux_gnu", "nash"))
PY
```

目录下面通常是 `bin/hbrt4-run-model-nash` 和 `lib/*.so`；也可以直接给同时包含
`hbrt4-run-model-nash` 与 `.so` 的目录。`board_bench.sh` 会把这一组文件上传到开发板。

## 3. 两块共享开发板

| 项目 | 10.64.61.25 | 10.103.122.120 |
|---|---|---|
| 芯片 | J6P | S6P |
| hbdk4-perf 的 march | `nash-p` | `nash-starry-p` |
| Python compile() 的 march | `nash_p` | `nash_starry_p` |
| BPU 时钟 | 1.5 GHz | 1.8 GHz |
| 整芯片 DDR | 204 GB/s（大模型场景） | 273 GB/s |
| 单核 int8 代价模型峰值 | 49.2 TOPS | 59.0 TOPS |
| 单核 int16 代价模型峰值 | 24.6 TOPS | 29.5 TOPS |
| 可写空间 | `/` 和 `/tmp` 约 5.3 GB | `/` 和 `/tmp` 约 7.8 GB |

march 的两种拼写不要混用：`hbdk4-perf` 用带连字符的名字，Python `compile()` 用下划线名字。
第一次使用前分别用 `hbdk4-perf --help` 和本地 `compile()` 的帮助确认一次，`plan.json` 里两个字段
都记了下来（`march_perf` 和 `march_compile`）。

配置公钥登录：

```bash
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
ssh-copy-id -i ~/.ssh/id_ed25519.pub root@10.64.61.25
ssh-copy-id -i ~/.ssh/id_ed25519.pub root@10.103.122.120
ssh -o BatchMode=yes root@10.64.61.25 true
ssh -o BatchMode=yes root@10.103.122.120 true
```

开发板重刷固件后公钥可能丢失，两行 `BatchMode=yes` 的检查失败时重新执行 `ssh-copy-id`。

## 4. 共用板守则

- 一次只在一个板上跑一个任务。`board_bench.sh` 已经内置空闲检查、运行监控、固件日志检查和
  目录清理，所有上板都走它。
- 不要用 hbdk4 自带的远程上板接口（`Hbm.feed(remote_ip=...)`、`Graph.perf(remote_ip=...)`、
  `RemoteBPU`）。它们会删除 `/tmp/verifier_*` 并锁共享的 `/tmp/hbdk_model_verifier.lock*`，
  在共用板上会碰到别人的任务。手动把 runner 推到自己的 `/tmp/<user>_bpu_<tag>_<ts>/` 下运行。
- 只写自己那次运行的临时目录，跑完删除；别人的文件、锁和目录不动。
- runner 返回 0 不代表结果正确。新板、新固件第一次跑，先看
  `/log/bpu<N>/message` 里有没有 `Unknown firmware features` 或 `Task failed`，再把板上输出和
  PyTorch 参考逐项比。`board_bench.sh` 会把这些日志片段拉回本地。

## 5. 用 aidi-inf-cli 批量任务代替本机编译

> 当前 AIDI CPU 编译队列的标准流程（JobSpec、run.sh、并行提交脚本 `aidi_parallel_submit.py`、
> 配额与并发规则）以 `~/.claude/skills/aidi-inf-cli/references/queue-compile.md` 为准；
> 下面旧示例里的 `--tag` / `job list` 参数在 v1.26 CLI 上已不可用，仅作概念参考。

交互开发机直接跑 `solution/build.py` 是最简单的方式。如果模型很大、本机内存不够，或者团队要求
编译进入队列，可以把编译放到 AIDI 集群的 pod 里，上板仍然在能访问开发板的交互机上执行。
`bench.sh` 的接口不变，只把调用 `build.py` 的那一行换成下面这个包装脚本。

做法分四步：

1. 把 `plan.json`、`solution/`、`shared/workloads/` 和 `shared/floor.json` 同步到自己的 JuiceFS 桶目录；
2. 用 `aidi-inf-cli` 提交一个批量任务，任务命令在 pod 里执行 `solution/build.py`，产物写回桶目录；
3. 在交互机上轮询任务状态，结束后把 `model.hbm` 和 `model_convert.bc` 拉回本次 `build/<label>_<ts>/`；
4. 校验产物 sha256，然后照常调用 `board_bench.sh`。

下面是一个可以直接改路径的包装脚本，放在 `tools/compile_via_aidi.sh`，约 20 行：

```bash
#!/usr/bin/env bash
# compile_via_aidi.sh <out_dir> <label> <seed>
set -euo pipefail
OUT=$1; LABEL=$2; SEED=$3
BUCKET=${AKO_AIDI_BUCKET:?set AKO_AIDI_BUCKET to your JuiceFS path}
SRC="$BUCKET/ako/$AKO_EXP/src"; DST="$BUCKET/ako/$AKO_EXP/out"
mkdir -p "$SRC" "$DST"
rsync -a --delete plan.json solution shared "$SRC"/
TAG="ako-$AKO_EXP-$LABEL"
JOB=$(aidi-inf-cli job submit --tag "$TAG" -f tools/ako_compile_job.yaml | tail -1)
for _ in $(seq 1 240); do
  status=$(aidi-inf-cli job list --tag "$TAG" | tail -1)
  case "$status" in *done*) break;; *failed*|*error*) echo "compile job failed: $status" >&2; exit 1;; esac
  sleep 30
done
aidi-inf-cli job list --tag "$TAG" | tail -1 | grep -q done || { echo "compile job timeout" >&2; exit 1; }
mkdir -p "$OUT"
cp "$DST/model.hbm" "$OUT/model.hbm"
if [ -f "$DST/model_convert.bc" ]; then cp "$DST/model_convert.bc" "$OUT/model_convert.bc"; fi
sha256sum "$OUT/model.hbm" > "$OUT/model.hbm.sha256"
if [ -f "$DST/model.hbm.sha256" ]; then
  pod=$(cut -d' ' -f1 "$DST/model.hbm.sha256"); host=$(cut -d' ' -f1 "$OUT/model.hbm.sha256")
  [ "$pod" = "$host" ] || { echo "artifact sha256 mismatch" >&2; exit 1; }
fi
echo "pulled $OUT/model.hbm from aidi job $JOB"
```

`tools/ako_compile_job.yaml` 里的命令写成在 pod 中执行
`cd $SRC && python3 -I solution/build.py --plan plan.json --out $DST --label $LABEL --seed $SEED`，
并把 `SRC`、`DST`、`LABEL`、`SEED` 作为任务环境变量传入。不同版本的 `aidi-inf-cli` 参数名可能
不同，先用 `aidi-inf-cli job submit --help` 核对。

接进 `bench.sh`：把

```bash
python3 -I solution/build.py --plan plan.json --out "$BUILD" --label "$LABEL" --seed "$SEED"
```

替换成

```bash
bash tools/compile_via_aidi.sh "$BUILD" "$LABEL" "$SEED"
```

其余步骤（拉输出、解码 hwperf、参考精度、接口检查、汇总）保持不变。
