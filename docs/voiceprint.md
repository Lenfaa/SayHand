# 本地声纹模块（P1 滑窗旁路与句子门禁）

本模块只做本地说话人 embedding、离线评分和加密注册。它是逐句归属、防误触和多用户分流的软门禁基础，**不是身份认证，也不能保护付款、删除或不可撤销操作**。现有确认闸门、双击 Esc、暂停和用户接管逻辑不经过本模块。

`enabled = true` 时，模块从 24 kHz 音频链路复制 40 ms 块到有界旁路，在自己的后台线程里每 `hop_ms` 对最近 `window_ms` 重新打分并记录事件；这条滑窗路径不等待，也不改变命令。另有一个句子门禁：`open_mic` 的完整句子转写完成且收到 `Cut::Stands` 后，在交给 `ListenEv::Words` 前比较整句 embedding；按住说话路径在最终转写文本提交前比较完整录音。推理在有界线程任务中运行，不阻塞音频采集线程。`agent.rs` 与 `executor.rs` 不包含声纹决策。默认 `enabled = false` 时不创建线程、不加载模型，只保留音频线程中的一个原子状态检查和未启用的分支。

## 模型与运行库

仓库不附带模型权重或 `onnxruntime.dll`。先把文件放在 `settings.toml` 旁边，例如：

```text
models/
  voiceprint.onnx
  voiceprint.toml
  onnxruntime.dll
```

运行时只按配置的路径加载，不下载网络文件。文件名、模型家族或许可证都不能代替实测：使用前必须确认所选模型确实采用下列端到端契约，并保存其来源和许可证文本。

### 支持的 ONNX 契约

- 输入名为 `input`，类型为 float32，形状为 `[1, samples]` 或 `[1, 1, samples]`。
- 输入是 PCM16 转换到 `[-1, 1]` 后的原始波形；本程序负责从 SayHand 的 24 kHz 重采样到清单声明的采样率。
- 第一个输出是 batch 大小为 1 的 float32 embedding。
- 输出经 L2 归一化，维度必须与清单一致。
- 模型必须自行包含它需要的预加重、特征提取、CMN 等前端。只接收外部生成的 Fbank/梅尔谱、且仓库没有经过参考实现验证的适配器时，本版本会拒绝使用。

`voiceprint.toml` 示例：

```toml
schema = 1
id = "campplus-raw-pcm-v1"
sample_rate = 16000
window_ms = 800
input_layout = "batch_samples" # batch_samples 或 batch_channel_samples
embedding_dimension = 192
```

`id` 标识模型及导出契约；改变权重、前端或输出含义时必须使用新 id。模型和 DLL 的实际校验值配置在 `settings.toml`，清单缺失、采样率不匹配、算子不支持、输出维度不符都会阻止加载。

### 已核对的参考模型：3D-Speaker CAM++（中文通用）

- 权重：`iic/speech_campplus_sv_zh-cn_16k-common`（ModelScope，CAM++ 200k 说话人，192 维，16 kHz）。模型卡标注 **Apache License 2.0**（2026-12-30 查询模型元数据得到，分发前请自行再核对模型卡与随附许可文本）。
- 上游 ONNX（k2-fsa/sherpa-onnx 发布资源，Apache-2.0）：`3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx`，28,281,139 字节，SHA-256 `e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25`。它的输入是 `x` float32 `[N, T, 80]`（Kaldi fbank），输出 `embedding` `[N, 192]`，元数据为 `framework=3d-speaker / sample_rate=16000 / output_dim=192 / normalize_samples=1 / feature_normalize_type=global-mean`。**它不满足下面的 raw-PCM 契约**，直接把特征当波形喂进去只会得到无意义向量。
- 用 `tools/export_voiceprint_onnx.py` 把 Kaldi/kaldi-native-fbank 同款前端（25 ms 窗 / 10 ms 步、`snip_edges=false` 反射边界、去直流、预加重 0.97、Povey 窗、512 点补零、功率谱、80 维 Kaldi mel 20–7600 Hz、`log(max(x, ε))`、逐维减均值）包进 ONNX 后，产物输入是 `input` float32 `[1, 12800]`（800 ms @ 16 kHz），输出 `embedding` `[1, 192]`。该脚本只依赖 numpy + onnx，`--verify` 会对比 kaldi-native-fbank 加源模型的结果，本机实测余弦 `1.000000`。
- 本机导出产物的 SHA-256 为 `9f3dabbd36aa099441a0add3b382adc924e1e32966fe0b5d5dd14643579d1459`（不同 onnx 版本重新导出可能变化，以实际文件哈希填 `settings.toml` 为准），清单 id 用 `campplus-sv-zh-cn-16k-common-rawpcm-fbank-v1`，`window_ms` 必须保持 `800`：前端帧数是按 12800 个样本烘进图里的，改窗长要重新导出并换 id。
- 运行库：本机验证用 ONNX Runtime 1.31.1 的 `onnxruntime.dll`（SHA-256 `68d0d5f502be4509e2a16f932627a95137d748b2fae519027f80125c0b1f550b`）；DLL 不随仓库分发，需自行获取并同步 `runtime_sha256`。它依赖 `MSVCP140.dll` / `VCRUNTIME140.dll`，所以最终程序并不是零运行库依赖的单文件。
- 用合成夹具（非真人语音，24 kHz 经 `audio::at_rate` 重采样到 16 kHz）实测的只是管线：`owner-test.wav` 最终相似度 0.8735（本人），`other-test.wav` 0.6180（他人）。调试构建 8 个 800 ms 窗口推理约 116–150 ms；release 构建 10 次实测 82.5–106.1 ms（单窗约 11 ms，对 800 ms 窗约 70× 实时；若按 200 ms 步长滑窗，相当于每 200 ms 新增一次推理，约 17× 实时）；单次 CLI 冷启动全程（含加载 31 MB 模型与运行库）约 0.48–0.55 s，峰值工作集约 95 MB（release，本机 Windows 11 x64）。合成音不能代表真实说话人区分度，FAR/FRR/EER 仍需真人授权数据测量。除非你另外准备 ERes2Net/ECAPA 等同样导出为 raw-PCM 的模型，否则不必因为名称含 CAM++ 就假定任意下载文件可用。

在 PowerShell 中计算 SHA-256：

```powershell
(Get-FileHash .\models\voiceprint.onnx -Algorithm SHA256).Hash.ToLower()
(Get-FileHash .\models\onnxruntime.dll -Algorithm SHA256).Hash.ToLower()
```

在 `settings.toml` 中填写：

```toml
[voiceprint]
enabled = false
profile = "default"            # voiceprint-enroll 保存的配置名
mode = "soft_gate"             # soft_gate / attribution_only / multi_user
threshold = 0.75
reject_threshold = 0.65
confirm_segments = 2
window_ms = 800
hop_ms = 200
model_path = "models/voiceprint.onnx"
model_sha256 = "把模型校验值填在这里"
model_manifest = "models/voiceprint.toml"
runtime_path = "models/onnxruntime.dll"
runtime_sha256 = "把 DLL 校验值填在这里"
embedding_dir = "voiceprints"
fail_policy = "allow_and_mark" # allow_and_mark / log_only / reject
```

`model_path`、`model_manifest` 和 `runtime_path` 相对设置文件目录解析。`window_ms` 必须与模型清单一致，`profile` 选择要比较的加密注册。`reject_threshold` 必须低于 `threshold`：分数达到 `threshold` 为“本人”，低于 `reject_threshold` 为“他人”，两者之间为“不确定”。这些数值需要用自己的模型、麦克风和房间数据校准，不是跨模型通用常数。

项目原有的 `.cargo/config.toml` 对 Windows x64 MSVC 使用 `+crt-static`。`ort` 的 `load-dynamic` 特性让程序运行时加载 DLL，从而避免把它在链接期直接装入静态 CRT 宿主；这仍要求 DLL 与架构、CPU 能力和 ONNX Runtime ABI 匹配。DLL 自身可能依赖其他运行库，发布前应检查它的依赖链和许可证。校验值检查用于发现拿错文件或损坏，不是针对恶意改写的安全边界。

## 使用

以下命令都是显式离线操作，不读取麦克风。`enabled = false` 时仍可用于检查模型和注册文件。

```powershell
# 3–5 个 PCM16 WAV，总时长约 10–30 秒
.\sayhand voiceprint-enroll --profile default a.wav b.wav c.wav

# 输出每个窗口的相似度、最终相似度和判定，不输出向量
.\sayhand voiceprint-test --profile default test.wav

# 查看加密登记和模型兼容信息
.\sayhand voiceprint-status --profile default

# 删除该配置，必须明确确认
.\sayhand voiceprint-delete --profile default --yes
```

覆盖已有登记需要 `--replace`。注册文件整体用当前 Windows 用户的 DPAPI 加密，写到 `%USERPROFILE%\.sayhand\<embedding_dir>`；不保存原始注册音频，不输出或记录 embedding。换 Windows 用户或迁移机器后通常无法解密，需要重新注册；同一用户权限下的进程仍可能解密，备份和文件系统也可能短时保留旧副本，所以这不是防御管理员或恶意软件的安全认证存储。

离线测试的最终分数，是各窗口 embedding 再次取平均并归一化后与注册向量的余弦相似度；窗口分数仅作诊断。确认状态机目前只有单元测试，不代表已经接到实时句子。

启用被动运行期后，日志里的 `ev = "voiceprint"` 事件包含 `ready`、`unavailable`、`score` 或 `failed` 状态。`score` 只记录配置名、`owner` / `other` / `uncertain`、保留六位小数的余弦分数、推理毫秒数和策略标记；不会记录音频、embedding、向量、Key 或原话。旁路队列容量为 16 个 40 ms 块；满了会丢给旁路，连续序号出现缺口时立即清空旧窗口，直到重新攒够一个完整窗口才再次评分。

## 流式取舍与当前策略

0.5–1 秒滑窗意味着标签最早只能在说完约 0.5–1 秒后稳定；这条路径只做事后归属和校准记录，不让听写晚一个窗口。句子门禁则以完整 `Cut::Try` 音频计算 embedding，但即使推理提前开始，结果也必须等 `Cut::Stands` 与转写都完成才可能提交，因此会透明承担该句的模型延迟。重叠滑窗不能冒充独立句子，也不计入 `confirm_segments`。

当前 `fail_policy`：

- `allow_and_mark`：滑窗与整句分数都保持原行为，日志带 `mark: true`。
- `log_only`：只记录分数，不带标记，也允许句子进入现有流程。
- `reject`：只在 `soft_gate` 下，完整句子的判定为 `other` 时，不提交该句文字；`owner` 和 `uncertain` 仍放行。模型不可用、注册缺失或推理失败时，这条策略也拒绝新的语音句子。它不能停止推理模型、取消已经确认的动作，也不接管 Esc、暂停、用户接管或键盘输入。

`mode = "multi_user"` 仍会明确拒绝启动。`allow_and_mark` / `log_only` 下模型加载失败、注册缺失或模型不兼容只写一条 `state: "unavailable"` 的脱敏事件，原有功能继续运行；`reject` 下则按上述失败策略拒绝新语音句子。OpenAI 持续 Live 模式不经过 `Gate`，无法覆盖其转写，因此在该模式下请求 `reject` 会在启动时明确报错；它仍可使用只记录策略。无论哪种策略，都不会改变现有确认闸门和直接输入控制。

## 风险与不能承诺的结果

- 手机回放、合成或克隆语音、不同麦克风、远场、感冒和气声都可能改变分数。低分不是可靠的“不是本人”，高分也不能证明本人。
- 3–5 句注册可能欠拟合。模型更换、前端变化或窗口变化后，旧注册必须重新生成；模块用模型 id、SHA-256、采样率、窗长和维度拒绝跨空间比较。
- 合成正弦或噪声只验证重采样、分窗、确定性、错误处理和资源消耗，不能提供有意义的 FAR/FRR/EER。真实 EER 需要另备有授权且带标签的多说话人、回放和合成语料；没有数据时应写“未测量”。
- `+crt-static` 与动态 ONNX Runtime 的组合已经在本机 Windows/MSVC 上验证；加载失败时仍不应自动切换另一推理后端，因为不同模型或实现产生的 embedding 未必兼容。
- 延迟与内存数据见上方的本机 release 实测，并注明模型哈希、硬件与发布构建；其他机器仍需重测。

## 合成夹具

`tools/make_voiceprint_fixtures.py` 用 Python 标准库生成确定性的 24 kHz PCM16 WAV（每段 4 秒，3 段即 12.2 秒，刚好高于注册 10 秒下限）。它只用于接口和性能烟测：

```powershell
python tools\make_voiceprint_fixtures.py --output .voiceprint-fixtures
```

不要把合成夹具的分数当作说话人验证准确率，也不要提交真人注册音频。
