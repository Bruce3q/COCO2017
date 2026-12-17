# 团队分工与复测记录

## 第 5 组成员分工

[第 5 组汇报 PPT](../PPT/第5组.pptx) 第 8 页列出了四位成员的职责。延长 Mosaic 和扩大随机缩放范围均按小组方案记录，技术实现见 [README 第 9 节](../README.md#9-各成员改进方案与代码修改说明)。

| 成员 | 分工与交付内容 | 对应材料 |
| --- | --- | --- |
| 陈世铨 | 实验。准备环境与数据，完成训练和消融，保存权重、配置与日志。 | [训练配置](../configs/)、[训练记录](../experiments/)、[权重](../weights/) |
| 虞王煜 | 复测。使用完整 val2017 评估检查点，保留 COCOeval 指标及运行日志。 | [复测入口](../scripts/verify_peer.py)、[复测归档](../experiments/retests/) |
| 陈添龙 | 资料整理。汇总配置、日志和复测表，核对数据来源、指标及差值。 | [实验总表](../experiments/experiment_records.csv)、[复测差值](../experiments/retests/retest_comparison.json) |
| 古帅 | PPT 制作与演讲。制作幻灯片、撰写讲稿并负责现场汇报。 | [第 5 组汇报与演讲者备注](../PPT/第5组.pptx) |

## 复测记录的适用范围

PPT 第 10 页的四组复测结果可逐项对照[复测差值文件](../experiments/retests/retest_comparison.json)。该文件保留了原工作簿的 SHA-256 和四组对应数值，原始工作簿未随仓库发布。[四组同机复测](../experiments/retests/fullval_retest_summary.json)和[旧包 CPU 与 GPU 测试](../experiments/retests/local_checks.json)分别记录了不同的核对过程。上表说明团队职责，各次运行的实际署名以对应回执为准。

## 跨人员复测

由实际复测人按照 [README](../README.md) 准备环境和两份验证归档。在已激活的 Python 环境中，从仓库根目录运行下方命令，将引号内容替换为实际署名。

```sh
python scripts/verify_peer.py --device auto --operator "姓名或缩写"
```

保留本次 `reproduction_runs/<运行编号>/summary.json` 和各子目录中的 `validation.log`、`cocoeval.log`、`metrics.json`。汇总包含设备、软件版本、权重摘要、验证图像数及六项指标差值。将回执归档到 `experiments/retests/` 下的独立子目录，并记录实际人员和使用的提交号。若只复测一组，应注明限定范围。
