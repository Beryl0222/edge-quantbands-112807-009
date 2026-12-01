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

## wqops：推理期加权分位数算子与截尾判定

`wqops.py` 交付可直接嵌入模型推理的算子与随同运行的判定，只依赖标准库：

- `weighted_quantile(pairs, p)` / `quantile_bounds(rows, p)`：按协议的加权逆分布含义
  取分位点；区间数据给出可证明上下界（分位点关于各潜在观测单调不减，全体取下端得
  下界、取上端得上界）。绝不把区间中点当已观察——那会在截尾后翻转工件顺序。
- `judge_workpiece(work, own, glob)`：严格高于阈值判超限，接触阈值归未超限；本线与
  混线门限任一有超限证据即进复检，都证明未超限才通过，否则待核。
- `soft_clip(rows, bounds)`：软截尾输出保留所有可能的 min(响应, 分位点) 范围。
- `check_drift(...)`：本线分位 − 混线分位 的差值区间由同一份（可能已补读的）记录
  推出；整段落在 drift_band 内（两端含）才允许按混线规则自动分流。
- `Engine`：校准版本、公共补读额度、待核档案与只追加事件日志。`evaluate_batch`
  让同批在等工件共享一次补读额度（按源块计费，依赖同块的工件共享读取）；
  `correct_weight` 以新权替代旧权（同权幂等，不把一份观测扣两次）；`expire` 淘汰
  滑窗行并回收槽位；`rejudge` / `reprobe` 只允许在证据进一步缩窄后把待核改成通过
  或超限，自动复检事件不会被撤掉。
- 校准批可带配方权重（`recipe_weights`，正整数倍率）与至多两个量程声明
  （`ranges`，准确值按声明退化为区间，超程按明确饱和处理为半无限区间）。

```sh
python3 -m wqops samples/capture.json   # 重放采集时间线，输出判定报告 JSON
```

报告与引擎查询接口：

- `request_log` / `explain(lane, p, now)`：各时间窗重放的分位界及越线证据
  （越线值、累计权、目标、取到该值的行）。
- `consumption()`：补读消费状态（批额度、累计读取、块到行的对应）。
- `index_space()`：索引活性空间（容量、在用、回收槽、水位、维护次数）。
- `debug_full_read(now, specs)` + `verify_consistent(a, b)`：调试用的全量可读档，
  核对相同补样下本线、混线和工件结论的对应关系。
