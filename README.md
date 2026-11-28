# 带权分位数归约与异常门限的在线夹带

rows 列为 id、lane、t、lo、hi、weight、source_block。lo/hi 是闭区间，饱和端以字符串 inf 表示。有效权为正整数。p 分位数指最小使累计权重大于或等于 p 乘总权重的值，p 属于 (0,1]，无权重返回空。request 里的 lane '*' 表示全体选定产线。观察窗口是 [now-width,now)。probe 给出待截尾工件区间，严格高于阈值判超限，接触阈值归在未超限的一侧。 refinements 是数据源能在单次额外读取时提供的准确值。同一 id 的新权重替代旧权重。对软截尾输出，区间数据保留所有可能的 min(响应,分位点) 的范围。  probe_batch 的两个分位数分别取该 lane 的 check_profiles 两项，第一项查本线，第二项查全局。需同时满足响应不高于两者才通过，精化后仍不可判则保持待核。同一潜在观测在所有查询中必须取相同值。  工位的混线准入差值区间由 drift_band 给出，两端含，差用本线分位值减全局分位值，同一潜在观测的赋值在两者里一致。

samples/capture.json 记录离线合成采集的布局、参数和到达顺序。其 tensors 字段列出了可读张量，张量文件按形状保存数值和负载摘要。

运行使用 Python 3.11 和 requirements.txt 锁定的 NumPy。若使用新环境，可先安装依赖。

```sh
python3 -m pip install -r requirements.txt
python3 -m materials
python3 -m unittest discover -s tests -v
```

materials 可读取这些输入，打印张量类型、维度、字节数。测试检查同一批样本的协议约定。
