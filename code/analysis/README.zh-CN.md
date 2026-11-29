# 树麻雀声学数据工具

原创代码采用 [MIT 许可](LICENSE)，配套数值输入采用 [CC BY 4.0](ASSET_LICENSE.md)。
科学环境按 Python 3.10 与 `requirements-observed.txt` 安装；采集和绘图组件分别使用自己的环境。

在 `code/analysis/` 中运行：

```bash
python -m pip install -r requirements-observed.txt
python -m pip install --no-deps .
sparrow-data inspect --package ../../data
sparrow-data reconstruct --package ../../data
sparrow-data export-raven --package ../../data --output-dir ../../outputs/raven
sparrow-data assessment inspect
```

示例假设 `data/` 与 `code/` 同级；数据位于其他位置时更换路径。
工具核对七表、源身份、27个family／41个叶类别和138份Raven表；按整数帧验证
2,556音节的精确重切。`reconstruct` 可用 `--syllable-id` 选单条，增加新
`--output-dir` 导出FLOAT WAV。Raven原行号与Selection序号含义不同。
精确重切使用分析WAV中的局部整数帧，归档来源MP3中的裁剪偏移未核实。

主要功能：

- `features`：声学参数、105维特征或log-mel；默认输出计划，`--run`才计算。
- `assessment taxonomy/songiness`：使用匹配数值输入运行内部标签评估和鸣唱排序；默认输出计划。
- `python -m sparrow_dataset.cluster ... --dry-run`：检查UMAP/HDBSCAN参数和2,893行输入；去掉`--dry-run`才聚类。
- `python -m sparrow_dataset.assessments.mp3_assessment ... --dry-run`：核对11组固定WAV/MP3及参考结果。
  编码试验使用以研究所用设备、麦克风和采集设置获得的10段野外WAV及1段合成白噪声。
  配对MP3用于这项独立试验。去掉`--dry-run`后，直接从已提供的配对文件复算频谱测量。
- `process`／`stage-help`：库存、QC、Raven规范化、数据装配与录音级特征。装配所需额外输入见 [INPUTS.md](INPUTS.md)。

计算均使用新输出目录。标签评估输入边界与公开边界的对应关系见
`data/validation/label_assessment/assessment_input_bounds.csv`（边界标识为
`released_integer_frames`）；评估配置为`canonical2556`，不能直接用不同边界新提特征替换评估数组。
鸣唱排序输入中的辅助八类词表与最终family标签不同；已审阅正负样本不代表公开录音的鸣唱流行率。
已处理WAV不应再次带通，公开子集也不能还原缺失的原录音或人工决策。

完整参数和可直接修改路径的示例见 [English README](README.md)。
回归检查：`python -m unittest discover -s tests -q`。

标签评估使用与配套提取区间匹配的数值输入及现行标签，并包含127对结构内family比较。
`retry-seed`只处理训练折类别覆盖的可行性，完整记录尝试种子和训练／测试成员，
不按预测成绩选择分折。

聚类从`assets/clustering/candidate_inputs/`读取2,893行特征及配套RMS、来源身份。
这套候选特征与RMS必须成套使用，不能与标签评估特征库互换；
聚类结果用于人工比较，不直接代表最终family标签。
