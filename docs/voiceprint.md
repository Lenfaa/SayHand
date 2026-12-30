# 本地声纹模块（P0）

本模块只做本地说话人 embedding、离线评分和加密注册。它是逐句归属、防误触和多用户分流的软门禁基础，**不是身份认证，也不能保护付款、删除或不可撤销操作**。现有确认闸门、双击 Esc、暂停和用户接管逻辑不经过本模块。

当前 P0 没有接入麦克风、`voice.rs`、`open_mic.rs`、`agent.rs` 或 `executor.rs`。即使配置中写了 `enabled = true`，运行期也不会拒绝或放行语音命令。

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

3D-Speaker 的 CAM++/ERes2Net 可作为候选，但必须使用其许可证核验通过的权重，并导出包含完整前端的 ONNX。不得仅因为名称含 CAM++ 就假定某个下载文件符合该契约。项目尚未绑定具体下载地址，因为此工作环境中没有网络和模型产物可供核对。

在 PowerShell 中计算 SHA-256：

```powershell
(Get-FileHash .\models\voiceprint.onnx -Algorithm SHA256).Hash.ToLower()
(Get-FileHash .\models\onnxruntime.dll -Algorithm SHA256).Hash.ToLower()
```

在 `settings.toml` 中填写：

```toml
[voiceprint]
enabled = false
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
fail_policy = "allow_and_mark" # allow_and_mark / reject / log_only
```

`model_path`、`model_manifest` 和 `runtime_path` 相对设置文件目录解析。`window_ms` 必须与模型清单一致。`reject_threshold` 必须低于 `threshold`：分数达到 `threshold` 为“本人”，低于 `reject_threshold` 为“他人”，两者之间为“不确定”。这些数值需要用自己的模型、麦克风和房间数据校准，不是跨模型通用常数。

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

## 流式取舍与后续阶段

后续若要在听写主链路之前判定，0.5–1 秒窗口意味着本人标签最早只能在说完约 0.5–1 秒后稳定，推理慢时还会更晚。若不等待，只能先发送文字再做事后归属；若要“先判后发”，必须有限缓冲并接受额外延迟。重叠窗口不能冒充独立句子，试探性的 `Cut::Try` 也要等 `Cut::Stands` 或正确的去重后才能影响 `confirm_segments`。

失败策略也不改变现有安全逻辑：

- `allow_and_mark`：声纹不可用或不确定时保持原行为并标记，优先保证可用性。
- `log_only`：只做旁路记录，不改变归属。
- `reject`：将来只可能在新语音命令入口拒绝继续处理；不能停止推理模型、取消已确认动作或接管 Esc、暂停和用户操作。

上述失败策略以及 `mode = "multi_user"` 在 P0 只做配置校验，没有实时效果。后续必须先交付被动滑窗旁路和融合测试，再决定是否把标签交到现有事件循环。

## 风险与不能承诺的结果

- 手机回放、合成或克隆语音、不同麦克风、远场、感冒和气声都可能改变分数。低分不是可靠的“不是本人”，高分也不能证明本人。
- 3–5 句注册可能欠拟合。模型更换、前端变化或窗口变化后，旧注册必须重新生成；模块用模型 id、SHA-256、采样率、窗长和维度拒绝跨空间比较。
- 合成正弦或噪声只验证重采样、分窗、确定性、错误处理和资源消耗，不能提供有意义的 FAR/FRR/EER。真实 EER 需要另备有授权且带标签的多说话人、回放和合成语料；没有数据时应写“未测量”。
- `+crt-static` 与动态 ONNX Runtime 的组合仍须在具体 Windows/MSVC 工具链上实际链接验证。若加载失败，不应自动切换另一推理后端，因为不同模型或实现产生的 embedding 未必兼容。
- 延迟与内存要分别报告冷加载、单窗 p50/p95、CPU 实时率和峰值工作集，并注明模型哈希、硬件、线程配置和发布构建。P0 未持有模型产物，因此本仓库不提供未经测量的数字。

## 合成夹具

`tools/make_voiceprint_fixtures.py` 用 Python 标准库生成确定性的 24 kHz PCM16 WAV。它只用于接口和性能烟测：

```powershell
python tools\make_voiceprint_fixtures.py --output .voiceprint-fixtures
```

不要把合成夹具的分数当作说话人验证准确率，也不要提交真人注册音频。
