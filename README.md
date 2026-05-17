河北省县域数字普惠金融效应研究

Digital Financial Inclusion and Urban-Rural Income Gap in Hebei Province

项目简介 

基于2014-2022年河北省118个县域面板数据，构建递进式因果推断框架，探究数字普惠金融对城乡收入差距的影响。

技术栈：

·Python (pandas, linearmodels, statsmodels)
·计量方法: 双向固定效应, IV-2SLS, Hansen门槛模型, 系统GMM

核心发现

·数字普惠金融显著缩小城乡收入差距（基准回归系数 -0.0483, p<0.05）

·存在显著门槛效应（门槛值 = 106.70, Bootstrap p<0.001）

·异质性：环京县收敛效应最强（-0.0985, *），贫困县出现"马太效应"

文件说明

·data_cleaning.py: 数据清洗与面板结构处理

·panel_regression.py: 双向固定效应与IV-2SLS估计

·threshold_test.py: Hansen门槛效应检验

·results/: 回归结果表与可视化图表

数据来源

·北京大学数字普惠金融指数

·河北省统计年鉴

全国大学生统计建模大赛参赛作品
