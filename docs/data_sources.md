# 数据源增强方案

## 推荐数据源

### 1. efinance（主力数据源）
**优势：**
- 完全免费，无API调用限制
- 数据来自东方财富网，质量高
- 支持实时行情、历史数据、龙虎榜、北向资金

**安装：**
```bash
uv add efinance
```

**可获取数据：**
- 北向资金流向（市场情绪）
- 龙虎榜数据（游资动向）
- 行业指数（行业轮动）
- 实时行情

### 2. Tushare Pro（补充数据源）
**优势：**
- 财务数据最全面
- 指数成分股、行业分类
- 限售解禁、股东变动

**限制：**
- 需要注册获取token（免费）
- 有积分和频率限制（免费版每分钟10次）

**安装：**
```bash
uv add tushare
```

**配置：**
1. 注册账号：https://tushare.pro/register
2. 获取token
3. 添加到 `.env`：
```
TUSHARE_TOKEN=your_token_here
```

## 数据增强计划

### Phase 1：市场情绪指标
- ✅ 北向资金流向（efinance）
- ✅ 行业指数动量（efinance）
- 龙虎榜数据（efinance）

### Phase 2：基本面补全
- 财务数据修复（Tushare Pro）
- 业绩预告（Tushare Pro）
- 股东变动（Tushare Pro）

### Phase 3：行业分析
- 申万行业分类（Tushare Pro）
- 行业轮动因子
- 行业中性化

## 使用示例

```python
from data.multi_source import MultiSourceFetcher

fetcher = MultiSourceFetcher()

# 获取北向资金
north_flow = fetcher.fetch_north_flow('2025-12-31')

# 获取龙虎榜
longhu = fetcher.fetch_longhu('sh.600000', '2025-12-31')

# 获取行业指数
industry = fetcher.fetch_industry_index('BK0001')  # 申万行业代码
```

## 数据源对比

| 功能 | baostock | akshare | efinance | Tushare Pro |
|------|----------|---------|----------|-------------|
| 日线数据 | ✅ | ✅ | ✅ | ✅ |
| 分钟数据 | ❌ | ✅ | ✅ | ✅ |
| 财务数据 | ✅ | ✅ | ❌ | ✅✅ |
| 北向资金 | ❌ | ✅ | ✅ | ✅ |
| 龙虎榜 | ❌ | ✅ | ✅ | ✅ |
| 稳定性 | ✅✅ | ⚠️ | ✅ | ✅✅ |
| 频率限制 | 无 | 有 | 无 | 有 |

## 参考资料

- [efinance GitHub](https://github.com/Micro-sheep/efinance)
- [Tushare Pro文档](https://tushare.pro/document/2)
- [qstock GitHub](https://github.com/tkfy920/qstock)
- [iTick官网](https://itick.com)
