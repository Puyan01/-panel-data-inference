# 河北省县域数字普惠金融效应研究

## Digital Financial Inclusion and Urban-Rural Income Gap in Hebei Province

### 项目简介

基于 2014–2022 年河北省 118 个县域面板数据，构建递进式因果推断框架，探究数字普惠金融对城乡收入差距的影响。

### 技术栈

- Python（pandas, linearmodels, statsmodels）
- 计量方法：双向固定效应 / IV-2SLS / Hansen 面板门槛模型 / 系统 GMM

### 核心发现

- 数字普惠金融显著缩小城乡收入差距（基准回归系数 -0.0483, p < 0.05）
- 存在显著门槛效应（门槛值 = 106.70, Bootstrap p < 0.001）
- 异质性：环京县收敛效应最强（-0.0985, p < 0.001），贫困县出现“马太效应”（+0.0719, p < 0.05）

### 文件说明

- `data_cleaning.py`：数据清洗与面板结构处理
- `panel_regression.py`：双向固定效应、IV-2SLS 估计、Hansen 门槛效应检验

### 数据来源

- 北京大学数字普惠金融指数（县级版）
- 河北省统计年鉴（2015–2023）

### 参赛信息

本作品为 **2026 年（第十二届）全国大学生统计建模大赛** 参赛作品。
