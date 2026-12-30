# 电商评论诊断与商品优化平台

本项目将中文商品评论情感分类与商家差评诊断结合。商家可以批量筛查评论，根据原声证据定位问题、安排整改优先级，并将建议和明细导出给运营团队。项目基于 Streamlit，默认在本地运行。

## 核心功能

| 页面 | 功能 |
| --- | --- |
| 商家诊断看板 | 支持内置品类样本和商家 CSV、XLSX 上传。多项式朴素贝叶斯、逻辑回归和线性 SVM 对评论投票，区分高危差评、分歧待复核、正向好评及无有效预测的评论。可导出 Markdown 整改报告和 CSV 明细。 |
| 问题拆解与整改方案 | 以评论证据定位主图与图片、标题与标注、详情页版面、商品品质、物流与售后五类问题。展示优先级、建议责任角色、整改步骤、改前与改后示范。 |
| 单条评论深度诊断 | 支持快捷示例和自定义评论，对照三模型概率、分歧提示及词项贡献。未命中词表的模型票不参与共识。 |
| 算法底座与模型评估 | 查看独立测试集指标、混淆矩阵、三折交叉验证、McNemar 检验、稳定性评估及系统性错误分析。 |

如需大模型辅助，可在页面输入兼容接口的 Base URL、模型名和 API Key，主动提交当前批次的风险评论。请求失败或输出校验不通过时沿用本地结果。使用此功能前请移除评论中的个人信息。

## 离线测试结果

独立测试集共 10,504 条评论。数值取自 `results/metrics.json`。

| 模型 | 准确率 | Macro-F1 |
| --- | ---: | ---: |
| 多项式朴素贝叶斯（NB） | 93.74% | 0.9374 |
| L2 正则逻辑回归（LR） | 93.69% | 0.9369 |
| 校准线性支持向量机（SVM） | 93.74% | 0.9373 |

清洗后共 52,522 条评论，以情感标签分层、相似文本组为划分单位，得到 42,018 条训练样本和 10,504 条测试样本。训练集内逐折独立拟合 TF-IDF 并调参。离线字符特征使用去空格的清洗文本，在线字符特征保留清洗后内部空格，因此在线重算概率可能与离线结果有差异。

## 安装与启动

推荐使用已验证的 64 位 Python 3.12。克隆后在仓库根目录打开 PowerShell，创建环境、安装依赖并启动。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8510
```

访问 [本地系统](http://127.0.0.1:8510)。仓库包含预训练模型、评估产物和演示用评论，首次启动无需训练。再次启动只需执行最后一条命令。

若要复现训练，从 [ChineseNlpCorpus 数据说明](https://github.com/SophonPlus/ChineseNlpCorpus) 获取 `online_shopping_10_cats.csv` 并放在项目根目录，然后执行训练命令。训练将重新生成 `results/` 中的模型和评估文件。

```powershell
.\.venv\Scripts\python.exe train.py
```

原始语料和本地 `predictions.csv` 可能含联系方式，只用于本地实验。仓库中的 `predictions_demo.csv` 对匹配到的邮箱和中国大陆手机号格式进行了遮盖，保留标签和离线预测。程序有本地 `predictions.csv` 时优先读取；否则读取演示版。

## 目录结构

```text
app.py                       Streamlit 页面和文件导入
diagnosis.py                 批量筛查、问题归因、整改方案与报告生成
sentiment.py                 文本清洗与中文分词
train.py                     分组划分、训练调参与评估
requirements.txt             Python 依赖
.streamlit/config.toml       界面主题配置
results/
  models.joblib              向量化器与三个预训练模型
  predictions_demo.csv       发布版演示样本与离线预测
  samples.csv                品类、标签、长度及划分统计
  metrics.json               清洗计数、测试指标和混淆矩阵
  folds.csv、cv.csv           分折得分和交叉验证汇总
  mcnemar.json               模型配对检验
  stability.csv、stability.json  多次划分稳定性结果
  error_analysis.json        误判分析及代表性样例
```
