# Ablation Study for AAAI

## 医学 referring segmentation 数据

`--dataset qata` / `--dataset mosmed` 可用于 `train_with_val.py`、
`test.py` 和 `benchmark_validation.py`；不改变现有 RefCOCO 数据加载。
原始数据分别来自用户指定的 Kaggle QaTa-COV19、MosMedData+，
文本描述和 train/val/test 划分来自 [LViT 官方公开标注](https://github.com/HUANGLIZI/LViT)。
QaTa 明确使用原始包的 **v2**，不混入同名的 v1 或无对应描述的对照组。

```bash
export MEDICAL_DATA_ROOT=/data2/lizuolei/data
# 医疗专用入口：下载、解压并生成 anns/{train,val,test}.json；需要 openpyxl、Pillow。
# 不下载 COCO、REFER 标注、DETRIS 工具或权重，也不生成 LMDB。
bash prepare.sh medical
# 只处理一套；已下载时可加 --skip_download。
bash prepare.sh medical --dataset qata
bash prepare.sh medical --dataset mosmed --skip_download
# all/data/lmdb/weights 的原行为不变；权重可单独 bash prepare.sh weights。
# 可用 PYTHON=/path/to/python 选择数据准备所用的解释器。

# 预训练权重、WORK_DIR 等仍沿用下文的环境变量配置。
DATASET=qata ABLATION=full bash train_with_val_new.sh
DATASET=mosmed ABLATION=full bash train_with_val_new.sh
```

若环境混用了 `~/.local` 与 Conda 包，导致 Transformers 导入 `kernels` 时
找不到 `huggingface_hub.errors.IncompleteSnapshotError`，可复用现有 PyTorch，
在项目目录建立单独环境并安装已验证的文本依赖组合：

```bash
python -m venv --system-site-packages .venv-medical
.venv-medical/bin/python -m pip install \
    transformers==4.51.3 huggingface-hub==0.30.2 tokenizers==0.21.4
.venv-medical/bin/python -c "from model.SAM2_RIS import SAM2_RIS; print('Import OK')"
```

无需卸载共享 Conda 中的 `kernels`，也不要盲目将 huggingface-hub 升至最新版。
训练脚本现在通过 `${PYTHON:-python} -m torch.distributed.run` 启动，
避免 PATH 中旧 `torchrun` 的 shebang 指向其他解释器。使用上述环境时，
在启动命令前增加 `PYTHON="$PWD/.venv-medical/bin/python"`。

MosMedData+ 可选固定通用分割 prompt（默认仍为原始逐图描述）：

```bash
DATASET=mosmed BATCH_SIZE=4 TASK_NAME=mosmed_full_generic_prompt \
    bash train_with_val_new.sh --mosmed_prompt generic
```

此模式统一使用 `Segment all pulmonary infection regions in this chest CT image.`，
训练、验证、测试使用相同文本，不改写 XLSX/JSON、图像或 mask，也不根据 mask 生成
任何位置或数量提示。仅影响 MosMedData+，QaTa 保持原始描述不变。
`--mosmed_prompt original` 恢复原描述。新设置会存入 checkpoint；
旧 checkpoint 未记录此字段时按 `original` 解释，禁止 original/generic 混用。
请使用新的 TASK_NAME 从头训练，其他参数保持与对照实验一致。
单独测试 generic 权重时同样传 `--mosmed_prompt generic`。
这改变了输入文本条件，应作为额外对照实验报告，不能冒称沿用原论文的完整文本协议。
固定 prompt 不会增加独立训练样本量，效果需要实测。

数据目录为 `$MEDICAL_DATA_ROOT/QaTa-COV19/`、`MosMedDataPlus/`，
各含 `dataset.zip`、`raw/`、`annotations/`、`anns/`。
划分数量（train/val/test）：QaTa **5716/1429/2113**，
MosMed **2183/273/273**。脚本拒绝缺失/歧义配对、尺寸不一致及跨划分同名图像。
这些是原公开划分，不额外承诺患者级互斥。
灰度 PNG 转三通道 RGB，掩码按 `>0` 二值化；保留原始文字，不随机生成描述，
不引入可能颠倒 left/right 语义的翻转。每张图一条描述，因此之前的
`val_batch_size` 句子批处理对这两套数据通常没有提速作用。

这是把公开医学图像、掩码和文本接入当前 SAM_RIS，**不是复现 MedMARS 模型或其完整实验协议**。
仍沿用当前训练损失和验证的 mIoU/oIoU/precision。`test.py` 在 `--dataset qata`
或 `--dataset mosmed` 时额外报告逐图平均 Dice（百分数），使用与 IoU 相同的
原尺寸预测、`sigmoid > 0.5` 二值化，逐图计算 `2I / (I + U + 1e-5)` 后平均；
预测和真值均为空时记 0。测试集需显式指定 `--split test`。
默认 `--medical_split_setting standard` 下，
`train_with_val.py` 对医学数据在每轮验证中同样报告 Dice；训练结束后，
自动加载当前运行的 `ris_sam_model_best_oiou.pth`，仅在独立 `test` 集上评估一次，
将结果写入日志及权重目录的 `medical_test_results.json`。仍仅按验证集 oIoU 选权重，
不使用测试集选模型。禁用验证时不自动测试。
已经训练完成的运行可以跳过训练、直接测试（模型配置、数据路径等需与原训练一致）：

```bash
DATASET=qata ABLATION=full bash train_with_val_new.sh \
    --resume /path/to/run/ris_sam_model_latest.pth --medical_test_only
```

此模式读取 `--resume` 同目录下的验证最佳权重，而非默认使用最后一轮权重。
纯测试不恢复优化器、调度器或 AMP scaler，也不要求训练 GPU 数、batch size、
学习率和训练轮数一致；仍校验消融配置、骨干、输入尺寸及数据集等推理必要设置。
配置不匹配时会列出具体字段及权重/当前值。恢复训练则保持完整配置严格校验。
不要直接将这些指标与采用不同预处理、划分或 Dice 定义的论文数字对比。

### 额外设置：train+val 训练、test 用作验证

仅针对 QaTa / MosMed，可显式指定 `--medical_split_setting trainval_test`。
它只在运行时拼接原 `train.json` 与 `val.json`，不改动原标注；
每轮验证改用原 `test.json`，仍按 oIoU 保存最佳权重。
MosMed 训练量由 2183 增至 **2456**（约增加 12.5%），验证为原 test 的 **273** 张。
不混合两个数据集，文本仍由 `--mosmed_prompt` 控制。

```bash
# PYTHON、LR、权重与数据路径等沿用当前环境；使用新任务名从头训练。
DATASET=mosmed BATCH_SIZE=4 TASK_NAME=mosmed_full_original_trainval_test \
    bash train_with_val_new.sh \
    --medical_split_setting trainval_test --mosmed_prompt original
```

此设置**没有剩余的独立测试集**：test 参与了模型选择，不能把其结果作为未参与调参的
独立测试成绩，也不能与标准划分结果混在同一设置下比较。更多数据不保证提升效果。
日志明确标记 test-as-validation；训练结束重载最佳权重后，结果保存为
`medical_validation_results.json`（不是 `medical_test_results.json`），记录划分设置、
训练来源、验证划分、评估用途和 `independent_test: false`。
默认标准设置的划分、选模和自动独立测试行为保持不变。

划分设置会写入 checkpoint，并在恢复训练或评估时校验；旧 checkpoint 缺少该字段时
按 `standard` 解释，禁止直接恢复为新设置。纯评估已完成的运行时也需保留
`--medical_split_setting trainval_test`，包括 `--medical_test_only` 或 `test.py --split test`；
此时仍只是重新评估选模用的验证集，不会产生独立测试结果。

## 小修受控消融（新实验，不替换下方历史结果）

入口为 `train_with_val.py` / `train_with_val_new.sh`，四组均保留同一
InstructBLIP/Q-Former、SAM2 骨干及投影层，不再以 CLIP 替换代表关闭 TMFM。

| `--ablation` / `ABLATION` | MMA | TMFM | decoder 提示 |
|---|---|---|---|
| `baseline` | 无 | 无 | 第一次 Q-Former 输出 Q_e |
| `mma_only` | 有 | 无 | Q_e |
| `tmfm_only` | 无 | 有 | 第二次融合后的文本 token |
| `full` | 有 | 有 | 第二次融合后的文本 token |

```bash
export PRETRAIN_WEIGHT_ROOT=/data2/lizuolei/weights/pretrained
export REFER_DATA_ROOT=/data2/lizuolei/data/coco
export BERT_MODEL_PATH="$PRETRAIN_WEIGHT_ROOT/bert-base-uncased"
export EVA_VIT_PATH="$PRETRAIN_WEIGHT_ROOT/eva_vit_g.pth"
export WORK_DIR=/data2/lizuolei/weights/MM_SAM/work_dir
export LOG_PATH=/data2/lizuolei/weights/MM_SAM/log_path

# 四次独立训练：所有训练设置保持一致；batch_size 为每卡大小。
for mode in baseline mma_only tmfm_only full; do
    ABLATION="$mode" NPROC_PER_NODE=8 BATCH_SIZE=18 \
        bash train_with_val_new.sh
done

# 单数据集示例；RefCOCO/+ 使用 unc，RefCOCOg 使用 umd。
ABLATION=full DATASET=refcocog NPROC_PER_NODE=8 BATCH_SIZE=18 \
    bash train_with_val_new.sh --splitBy umd

# 相同数据/划分/图像尺寸、相同顺序下，导出四组预测概率图和掩码。
# 每组分别传入其 checkpoint，并使用各自的 --ablation。
python test.py --ablation baseline --resume /path/to/baseline/ris_sam_model_best_oiou.pth \
    --model_cfg sam2.1_hiera_l.yaml --image_size 480 \
    --dataset refcoco --split val --splitBy unc --controlled_visuals
```

`--tmfm_output`（脚本环境变量 `TMFM_OUTPUT`）可选择
`text`（默认）、`query`、`all`、`cls`，用于 TMFM 输出表示实验。
关闭 TMFM 时固定使用 Q_e；不要将输出选项实验当成新增独立模块。

新脚本默认启用 `--exclude_eval_images`，从训练数据中去掉所有已加载
数据集的非训练引用对应的图像；混合训练加载 RefCOCO/UNC、
RefCOCO+/UNC、RefCOCOg/UMD，不包含 Google 划分。
单集默认验证本集；混合默认验证 RefCOCO。
可通过 `--val_dataset`、`--val_split_by` 显式指定，但四组应保持一致。

验证默认将同一对象的最多 4 句描述合批（`VAL_BATCH_SIZE` /
`--val_batch_size`），仍遍历全部描述，在 GPU 上累计逐句 IoU 后计算
mIoU/oIoU/Precision，不保存图片。可设为 1 对照原逐句方式；显存不足时
降低该值。`--val_amp` 可选开启验证 AMP，默认关闭，开启可能产生指标数值
差异，四组需统一。验证目前仍由 rank 0 单卡执行，未做多卡分片。

已恢复旧版实际训练行为：四组的 Q-Former 和 query tokens 均冻结，
特征提取使用 `no_grad`，投影层、mask decoder、no-mask embedding 及启用的
MMA 仍可训练。不额外切换 Q-Former 到 eval 模式，保留旧版 train/eval 行为。
之前 `qformer_grad=True` 的受控实验与恢复后的设置不同，不能续训其异常权重；
需换新的 `TASK_NAME`（如 `1103_mm_sam_full_all_frozen`）从预训练权重重新开始，
也不要通过 `--pretrain` 加载这些异常任务权重。可训练 no-mask embedding 仍写入 checkpoint。
四组（包括 full）都应按统一设置新训；历史完整模型只可作为旧结果，不是本组 full。
checkpoint 保存实验设置，配置不同或缺少设置的旧文件不能用于续训。
`--pretrain` 仅用于有意初始化，不是续训；严格受控比较不要用完整任务模型
初始化某一消融组。SAM2.1 与论文原 SAM2 也不能混用为同一骨干。

`--controlled_visuals` 导出的是最终预测概率图，不是 MMA attention。
无 MMA 的模型没有 MMA attention；比较图像特征响应与预测响应时应明确区分。

### 四配置可比空间响应图

`visualize_ablations.py` 从四个任务目录各取一个 `ris_sam_model_best_oiou.pth`，
检查模块开关和训练设置，再在推理前固定随机抽取图像及每张图的一条表达式。
不以 full 的优势挑样本，不调整其他模型的预测，不保证每个样本 full 都更好。

```bash
export PRETRAIN_WEIGHT_ROOT=/data2/lizuolei/weights/pretrained
export BERT_MODEL_PATH="$PRETRAIN_WEIGHT_ROOT/_dependencies/google-bert--bert-base-uncased"
export EVA_VIT_PATH="$PRETRAIN_WEIGHT_ROOT/eva_vit_g.pth"
python visualize_ablations.py \
    --weights_root /data2/lizuolei/weights/mm_sam_weights \
    --refer_data_root /data2/lizuolei/data/coco \
    --output ../ablation_visualizations/refcoco_val_seed20261107 \
    --dataset refcoco --split val --samples 12 --sample_seed 20261107
```

输出目录必须是新目录。生成 `overview.png/pdf`（所有样本统一排列）、
`comparisons.pdf`（每页一个样本）、逐样本 `comparison.png`、原图与 GT，
以及每个配置的原始 float32 `probability.npy`、概率 PNG 和二值 mask。
总图仅顶部一行列名：Image / GT / Baseline / MMA only / TMFM only / Full；
每行下方显示表达式，预测图右下角显示 IoU。GT 使用原图上的绿色掩码叠加
（alpha=0.45，仅掩码区域着色），原始 `gt.png` 仍保留二值掩码以便复核。
`samples.json` 保存样本、表达式、checkpoint 路径/epoch、训练配置和绘图协议；
`results.json` 保存各样本 IoU 与子集 mIoU/oIoU，不能将子集指标当成全数据集结果。
复现指定样本可传 `--sample_manifest /previous/output/samples.json`，
新输出目录仍需不同；样本划分、图像 ID 和表达式会再次核对。
RefCOCO+ 用 `--dataset refcoco+`，RefCOCOg 默认 UMD，亦可显式 `--split_by umd`。

空间响应定义与当前验证一致：低分辨率 mask logits 转 FP32，经 bilinear
插值恢复原图尺寸（`align_corners=False`），再 sigmoid，mask 阈值为 `>0.5`。
所有样本/配置使用固定 `[0,1]` viridis 色标，叠加系数 0.45，无逐图 min-max
归一化，无 head/token 聚合。它是 **输出概率响应，不是内部 attention**；
不能据此单独声称证明了逐层图文对齐机制。默认关闭 AMP，`--amp` 对四组统一启用。
保留现有验证的 SAM2 stability-based multimask fallback，并在协议中记录。
不同 epoch 的 best checkpoint 会告警：此时比较的是所选模型，不能声称完成了
相同轮数；若要等轮数比较，应先提供对应 checkpoint，使用 `--checkpoint_name` 指定。

如需为论文选择 full 改善明显的**成功案例**，先生成独立的候选集
（如上述命令改为 `--samples 100 --no_render`，另设新输出目录），再运行：

```bash
python select_ablation_examples.py \
    --report ../ablation_visualizations/refcoco_val_candidates100_seed20261107/results.json \
    --output ../ablation_visualizations/refcoco_val_full_advantage5pp \
    --min_gap 0.05 --top 5
```

差距定义为 `full IoU - max(baseline, mma_only, tmfm_only IoU)`，0.05 是
**5 个百分点**而非相对提升 5%。按差距从大到小选择，无符合样本则明确退出；
不修改预测，不在无符合样本时偷偷降低门槛。保留完整候选集（包括失败案例），
所选目录记录候选来源、样本数、阈值和实际差距。
人工检查后可使用 `--sample_keys REF1:CAP1 REF2:CAP2 ...` 指定样本和顺序，
替代自动 top 排序；CAP 为从 0 开始的表达式索引。所选样本仍必须满足
`--min_gap`，人工选择会写入报告。不应为了预设
“MMA 只负责定位、TMFM 只负责完整性”的叙述修改预测或把不符合的案例称为符合。
本次按空间响应现象补查了 600 个固定随机候选及 43 条原始表达式，
与原 100 个候选合计 743 次评估、738 个不同图像/表达式对。完整来源保留在
`ablation_visualizations/refcoco_val_spatial_pattern_pool/`，第一版紧凑五例在
`ablation_visualizations/refcoco_val_spatial_patterns5/overview.png` 和同名 PDF。
五例为三明治、米饭碗、中间长颈鹿、抱玩具狗的男子及左侧马，
逐例匹配情况和不符合预期的地方见 `selection_audit.json`。
这不是五例完全吻合预设角色的证据：baseline 不总是选错对象，TMFM 有时会同时响应
正确对象与干扰对象。人物例中 full 相对 MMA 仅提升 0.39 个百分点；
其余四例均超过 5 个百分点。为优先保留空间响应现象，显式使用 `--min_gap 0`：

```bash
python select_ablation_examples.py \
    --report ../ablation_visualizations/refcoco_val_spatial_pattern_pool/results.json \
    --output ../ablation_visualizations/refcoco_val_spatial_patterns5_reproduced \
    --min_gap 0 --sample_keys 37940:2 8607:1 30687:0 40844:1 36723:0
```

第一版第 4 例的 MMA/full 差异过小，已补跑 RefCOCO+、RefCOCOg 的固定随机
val 候选各 300 例。新版五例在
`ablation_visualizations/spatial_patterns5_cross_dataset_v2/overview.png/pdf`，
仅用 RefCOCOg 的 “The sandwich behind the pickle” 替换第 4 例，其余四例不变。
新例 baseline / MMA / TMFM / full 的 IoU 分别为 20.35 / 33.09 / 47.66 / 76.82%，
full 比 MMA 高 43.73 个百分点，比最强其他配置高 29.16 个百分点。
它展示的是更完整的目标覆盖，**不是 TMFM 选错目标**；逐例解释仍保存在
`selection_audit.json`。新版五例的 full 相对最强其他配置均超过 5 个百分点。
第一版图像未被覆盖，全部候选及跨数据集来源也均保留。

混合候选报告中，每个样本保留 dataset 标识，图下显示来源数据集；
目录名也增加数据集前缀，避免不同数据集的 ref ID 冲突。
指定样本可使用 `--sample_keys DATASET:REF:CAP`；
不带 dataset 的键若匹配多个样本，会明确报错，不会静默选错：

```bash
python select_ablation_examples.py \
    --report ../ablation_visualizations/cross_dataset_spatial_pattern_pool/results.json \
    --output ../ablation_visualizations/spatial_patterns5_cross_dataset_reproduced \
    --min_gap 0.05 --sample_keys refcoco:37940:2 refcoco:8607:1 \
    refcoco:30687:0 refcocog:25607:1 refcoco:36723:0
```

图注必须注明这是按 full 优势选择的定性成功案例，不是随机代表性样本，
也不能用所选样本的均值证明总体性能最好；定量结论仍用全评估集，
建议同时展示失败案例或保留原随机样本图。

full epoch, epoch=40, img_size=480, sam2-large, all data, test on refcoco val
## Components Study
| Epoch | mIoU | oIoU | P@0.5 | P@0.6 | P@0.7 | P@0.8 | P@0.9 |
|-------|---------|------------|---------------|---------------|---------------|---------------|---------------|
|   WO-Adapter   | 71.49 | 68.32 | 79.44% | 75.69% | 71.62% | 63.20% | 34.42% |
| WO-BLIP2 (replace it with CLIP)   | 78.38 | 75.39 | 87.75% | 85.50% | 82.42% | 74.20% | 44.82% |
|   Full: WO-CNN   | 79.44 | 77.49 | 88.90% | 86.58% | 83.25% | 75.24% | 45.24% |
<!-- |   Full   | 79.10 | 76.63 | 88.40% | 86.35% | 83.36% | 75.05% | 45.83% | -->
## Complexity and Effectiveness
| Method | Params | Flops | mIoU | oIoU |
|-------|---------|------------|---------------|---------------|


## Text-MultiModal Fusion Module Study
| Epoch | mIoU | oIoU | P@0.5 | P@0.6 | P@0.7 | P@0.8 | P@0.9 |
|-------|---------|------------|---------------|---------------|---------------|---------------|---------------|
|   All-Token   | 78.65 | 76.64 | 87.97% | 85.68% | 82.65% | 74.39% | 44.74% |
|   Text Cls Token   | 77.29 | 74.79 | 86.50% | 84.16% | 81.11% | 72.84% | 44.30% |
|   Use-Text-token   | 79.44 | 77.49 | 88.90% | 86.58% | 83.25% | 75.24% | 45.24% |

Multi-Modal Token, is running

## Supp: Query Num
| Epoch | mIoU | oIoU | P@0.5 | P@0.6 | P@0.7 | P@0.8 | P@0.9 |
|-------|---------|------------|---------------|---------------|---------------|---------------|---------------|
|   N=4   | 77.76 | 75.29 | 86.75% | 84.46% | 80.96% | 72.94% | 43.72% |
|   N=8   | 77.64 | 74.83 | 86.90% | 84.76% | 81.25% | 72.76% | 44.39% |
|   N=16   | 78.05 | 75.51 | 86.93% | 84.59% | 81.24% | 73.05% | 43.89% |
|   N=32   | 79.44 | 77.49 | 88.90% | 86.58% | 83.25% | 75.24% | 45.24% |
|   N=4, v2_ln   | 77.57 | 74.19 | 86.58% | 84.08% | 80.68% | 72.45% | 43.90% |
N=24， is running

## Supp: Gate Module
| Epoch | mIoU | oIoU | P@0.5 | P@0.6 | P@0.7 | P@0.8 | P@0.9 |
|-------|---------|------------|---------------|---------------|---------------|---------------|---------------|
|   WO-Gate   | 78.75 | 76.74 | 88.07% | 85.81% | 82.45% | 74.23% | 45.55% |
| Full   | 79.44 | 77.49 | 88.90% | 86.58% | 83.25% | 75.24% | 45.24% |

## Supp: Different SAM2
| Epoch | mIoU | oIoU | P@0.5 | P@0.6 | P@0.7 | P@0.8 | P@0.9 |
|-------|---------|------------|---------------|---------------|---------------|---------------|---------------|
| SAM2-S   | 77.67 | 75.63 | 87.10% | 84.69% | 81.26% | 72.23% | 42.39% |
| SAM2-B   | 78.39 | 76.87 | 87.45% | 83.79% | 82.03% | 69.90% | 43.28% |
| SAM2-L   | 79.44 | 77.49 | 88.90% | 86.58% | 83.25% | 75.24% | 45.24% |