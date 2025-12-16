## Data Mining 实验报告--金融风险预测学习赛

组员：张茂政、邱询、徐逸杰

团队ID: 1319386 

排行榜 ID：aliyun6388333682-34389 / 鲨鱼辣椒炒蛋

分数：0.7361

排名：132

#### 算法介绍

**预处理**

1.训练集测试集合并为一个数据框处理，最后再分离

2.处理非数字、转换格式等，比如：employmentLength转换为整数（<1→0, 10+→10）;日期格式转换

3.计算信用历史年限、信用年龄分组、月份循环编码sin/cos；对匿名n 系列聚合：sum, mean, std, max, min, median, 非零计数, 变异系数；做一些对数变换；计算类似月度债务负担、总债收比、循环额度利用率等；定义风险标志，通过高DTI、低FICO、高循环使用率等

4.收入为0替换为中位数、DTI负值清零、和revolUtil 一起限制到 0-100%

5.对金融比率做PCA 降维

6.用IQR 做异常值移除

7.对一些高基数特征类似employmentTitle做频率编码；对grade 之类做有序编码

8.缺失值处理：employmentLength 缺失填-1；revolUtil 缺失填0；其他数值特征：中位数填充

**模型选择**

lightGBM,XGBoost,CatBoost

单个使用微调结果XGBoost>lightGBM>CatBoost,差距不大；尝试过加权融合，最终使用stacking 融合

**结果**

![image-20251213010320786](/Users/ineo/Library/Application Support/typora-user-images/image-20251213010320786.png)

![image-20251213015320754](/Users/ineo/Library/Application Support/typora-user-images/image-20251213015320754.png)