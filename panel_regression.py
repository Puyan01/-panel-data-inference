import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from linearmodels.panel import PanelOLS, RandomEffects, PooledOLS
from linearmodels.iv import IV2SLS
import warnings
warnings.filterwarnings('ignore')

# ==================== 设置中文字体 ====================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 函数定义 ====================
def threshold_test_v2(y_series, x_series, controls_df, thresh_series, n_boot=500, trim=0.05):
    """
    面板门槛检验（Hansen 1999）
    返回: 门槛值, F统计量, Bootstrap p值
    """
    data = pd.concat([y_series, x_series, controls_df, thresh_series], axis=1).dropna()
    y_arr = data[y_series.name].values
    x_arr = data[x_series.name].values
    q = data[thresh_series.name].values
    Z = data[controls_df.columns].values

    q_sorted = np.sort(np.unique(q))
    trim_n = int(len(q_sorted) * trim)
    gamma_candidates = q_sorted[trim_n:-trim_n]

    if len(gamma_candidates) == 0:
        print("候选门槛值不足，无法进行门槛检验")
        return None, None, None

    def compute_sse(gamma):
        I1 = (q <= gamma).astype(float)
        I2 = (q > gamma).astype(float)
        x1 = x_arr * I1
        x2 = x_arr * I2
        X = np.column_stack([np.ones(len(y_arr)), x1, x2, Z])
        beta = np.linalg.lstsq(X, y_arr, rcond=None)[0]
        resid = y_arr - X @ beta
        return np.sum(resid**2)

    sse_list = [compute_sse(g) for g in gamma_candidates]
    opt_idx = np.argmin(sse_list)
    gamma_hat = gamma_candidates[opt_idx]
    sse_min = sse_list[opt_idx]

    X_no = np.column_stack([np.ones(len(y_arr)), x_arr, Z])
    beta_no = np.linalg.lstsq(X_no, y_arr, rcond=None)[0]
    resid_no = y_arr - X_no @ beta_no
    sse_no = np.sum(resid_no**2)

    n = len(y_arr)
    k = Z.shape[1] + 3
    F_stat = ((sse_no - sse_min) / 1) / (sse_min / (n - k))

    np.random.seed(42)
    F_boot = []
    for _ in range(n_boot):
        y_boot = X_no @ beta_no + np.random.normal(0, np.std(resid_no), n)
        sse_boot = [compute_sse(g) for g in gamma_candidates]
        sse_min_boot = min(sse_boot)
        F_boot_val = ((sse_no - sse_min_boot) / 1) / (sse_min_boot / (n - k))
        F_boot.append(max(0, F_boot_val))

    p_val = np.mean(np.array(F_boot) > F_stat)

    print(f"门槛值估计: {gamma_hat:.4f} (原始DIFI: {np.exp(gamma_hat):.2f})")
    print(f"SSE(无门槛): {sse_no:.4f}, SSE(有门槛): {sse_min:.4f}")
    print(f"F统计量: {F_stat:.4f}")
    print(f"Bootstrap P值: {p_val:.4f} (基于{n_boot}次抽样)")

    if p_val < 0.1:
        print("✓ 在10%显著性水平下拒绝无门槛原假设 → 存在门槛效应")
    else:
        print("✗ 未发现显著的门槛效应")

    return gamma_hat, F_stat, p_val


# ==================== 一、读取已处理的面板数据 ====================
df = pd.read_csv('hebei_panel_final.csv', encoding='utf-8-sig')
print("数据维度:", df.shape)
print("变量列表:", df.columns.tolist())

# ==================== 二、生成分析变量 ====================
if 'ln_income_ratio' not in df.columns:
    df['ln_income_ratio'] = np.log(df['income_ratio'])
if 'ln_difi' not in df.columns:
    df['ln_difi'] = np.log(df['difi_index'])
if 'ln_gdp' not in df.columns:
    df['ln_gdp'] = np.log(df['gdp_percap'])
if 'ln_fiscal' not in df.columns:
    df['ln_fiscal'] = np.log(df['fiscal_exp'])
if 'primary_share' not in df.columns:
    total_gdp = df['gdp_primary'] + df['gdp_secondary'] + df['gdp_tertiary']
    df['primary_share'] = df['gdp_primary'] / total_gdp
    df['tertiary_share'] = df['gdp_tertiary'] / total_gdp
if 'ln_difi_coverage' not in df.columns:
    df['ln_difi_coverage'] = np.log(df['difi_coverage'])
    df['ln_difi_usage'] = np.log(df['difi_usage'])
    df['ln_difi_digi'] = np.log(df['difi_digi'])

# 生成城乡收入差（绝对差距）及其对数
df['income_gap'] = df['urban_income'] - df['rural_income']
df['ln_income_gap'] = np.log(df['income_gap'])

# 设置面板索引
df = df.set_index(['county_std', 'year'])
y = df['ln_income_ratio']

# ==================== 三、基准回归 ====================
print("\n" + "="*60)
print("基准回归结果")
print("="*60)

# 模型1：混合OLS（仅核心变量）
X1 = sm.add_constant(df[['ln_difi']])
mod1 = PooledOLS(y, X1)
res1 = mod1.fit(cov_type='clustered', cluster_entity=True)
print("\n【模型1】混合OLS（仅核心变量）:")
print(res1.summary.tables[1])

# 模型2：双向固定效应（基准模型）
X2 = df[['ln_difi', 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']]
X2 = sm.add_constant(X2)
data2 = pd.concat([y, X2], axis=1).dropna()
y2 = data2['ln_income_ratio']
X2_clean = data2.drop('ln_income_ratio', axis=1)

mod2 = PanelOLS(y2, X2_clean, entity_effects=True, time_effects=True)
res2 = mod2.fit(cov_type='clustered', cluster_entity=True)
print("\n【模型2】双向固定效应（FE）:")
print(res2.summary.tables[1])
print(f"\nR-squared: {res2.rsquared:.4f}, Within R-squared: {res2.rsquared_within:.4f}")

# 模型3：随机效应
mod3 = RandomEffects(y2, X2_clean)
res3 = mod3.fit(cov_type='clustered', cluster_entity=True)
print("\n【模型3】随机效应（RE）:")
print(res3.summary.tables[1])

# ==================== 四、分维度检验 ====================
print("\n" + "="*60)
print("分维度检验")
print("="*60)

dimensions = {
    '覆盖广度': 'ln_difi_coverage',
    '使用深度': 'ln_difi_usage',
    '数字化程度': 'ln_difi_digi'
}
for name, var in dimensions.items():
    if var in df.columns:
        X_dim = df[[var, 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']]
        X_dim = sm.add_constant(X_dim)
        data_dim = pd.concat([y, X_dim], axis=1).dropna()
        mod_dim = PanelOLS(data_dim['ln_income_ratio'],
                           data_dim.drop('ln_income_ratio', axis=1),
                           entity_effects=True, time_effects=True)
        res_dim = mod_dim.fit(cov_type='clustered', cluster_entity=True)
        coef = res_dim.params[var]
        pval = res_dim.pvalues[var]
        sig = '***' if pval < 0.01 else '**' if pval < 0.05 else '*' if pval < 0.1 else ''
        print(f"\n【{name}】系数: {coef:.4f}, P值: {pval:.4f} {sig}")

# ==================== 五、门槛效应检验 ====================
print("\n" + "="*60)
print("门槛效应检验（改进版，Bootstrap 500次）")
print("="*60)

df_reset = df.reset_index()
y_th = df_reset['ln_income_ratio']
x_th = df_reset['ln_difi']
controls_th = df_reset[['ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']]
q_th = df_reset['ln_difi']

gamma_new, F_new, p_new = threshold_test_v2(y_th, x_th, controls_th, q_th, n_boot=500)

if gamma_new is not None:
    df_reset['high_difi'] = (df_reset['ln_difi'] > gamma_new).astype(int)
    df_reset['ln_difi_low'] = df_reset['ln_difi'] * (1 - df_reset['high_difi'])
    df_reset['ln_difi_high'] = df_reset['ln_difi'] * df_reset['high_difi']
    df_thresh = df_reset.set_index(['county_std', 'year'])
    y_t = df_thresh['ln_income_ratio']
    X_t = df_thresh[['ln_difi_low', 'ln_difi_high', 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']]
    X_t = sm.add_constant(X_t)
    data_t = pd.concat([y_t, X_t], axis=1).dropna()
    mod_t = PanelOLS(data_t['ln_income_ratio'],
                     data_t.drop('ln_income_ratio', axis=1),
                     entity_effects=True, time_effects=True)
    res_t = mod_t.fit(cov_type='clustered', cluster_entity=True)
    print("\n门槛回归系数:")
    print(res_t.summary.tables[1])
    print(f"低区制系数: {res_t.params['ln_difi_low']:.4f} (P={res_t.pvalues['ln_difi_low']:.4f})")
    print(f"高区制系数: {res_t.params['ln_difi_high']:.4f} (P={res_t.pvalues['ln_difi_high']:.4f})")

# ==================== 六、内生性处理 ====================
# 6.1 工具变量法（2SLS）
print("\n" + "="*60)
print("六、内生性处理")
print("6.1 工具变量法（2SLS）")
print("="*60)

df_iv = df.reset_index()
df_iv = df_iv.sort_values(['county_std', 'year'])
df_iv['L1_ln_difi'] = df_iv.groupby('county_std')['ln_difi'].shift(1)

data_iv = df_iv.dropna(subset=['ln_income_ratio', 'ln_difi', 'L1_ln_difi', 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share'])
y_iv = data_iv['ln_income_ratio']
endo = data_iv['ln_difi']
instr = data_iv['L1_ln_difi']
exog = data_iv[['ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']]
exog_const = sm.add_constant(exog)

stage1 = sm.OLS(endo, exog_const.assign(iv=instr)).fit()
print("\n=== 第一阶段回归（工具变量：L1.ln_difi）===")
print(stage1.summary().tables[1])
print(f"第一阶段F统计量: {stage1.fvalue:.2f}")
if stage1.fvalue > 10:
    print("✓ 工具变量有效（F > 10，拒绝弱工具变量假设）")
else:
    print("⚠️ 可能弱工具变量（F < 10）")

data_iv['ln_difi_hat'] = stage1.fittedvalues
X_2nd = sm.add_constant(data_iv[['ln_difi_hat', 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']])
stage2 = sm.OLS(y_iv, X_2nd).fit(cov_type='HC3')
print("\n=== 第二阶段回归（手动2SLS）===")
print(stage2.summary().tables[1])

# 6.2 系统GMM动态面板估计
print("\n" + "="*60)
print("6.2 系统GMM动态面板估计")
print("="*60)

# 准备动态面板数据
df_gmm = df.reset_index().sort_values(['county_std', 'year'])
df_gmm = df_gmm.set_index(['county_std', 'year'])
# 创建因变量滞后项
df_gmm['L1_ln_income_ratio'] = df_gmm.groupby('county_std')['ln_income_ratio'].shift(1)
df_gmm = df_gmm.dropna(subset=['L1_ln_income_ratio'])

y_gmm = df_gmm['ln_income_ratio']
X_gmm = df_gmm[['L1_ln_income_ratio', 'ln_difi', 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']]
X_gmm = sm.add_constant(X_gmm)

# 使用两阶段最小二乘工具变量法近似系统GMM（以滞后2期变量作为工具变量）
# 构造工具变量：ln_difi的二阶滞后
df_gmm_reset = df_gmm.reset_index()
df_gmm_reset['L2_ln_difi'] = df_gmm_reset.groupby('county_std')['ln_difi'].shift(2)
df_gmm_reset['L2_ln_income_ratio'] = df_gmm_reset.groupby('county_std')['ln_income_ratio'].shift(2)
df_gmm_iv = df_gmm_reset.dropna(subset=['L2_ln_difi', 'L2_ln_income_ratio']).set_index(['county_std', 'year'])

# 定义内生变量和工具变量
endog = df_gmm_iv['ln_difi']
instruments = df_gmm_iv[['L2_ln_difi', 'L2_ln_income_ratio']]
exog_gmm = df_gmm_iv[['L1_ln_income_ratio', 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']]
exog_gmm_const = sm.add_constant(exog_gmm)

try:
    iv_model = IV2SLS(df_gmm_iv['ln_income_ratio'], exog_gmm_const, endog, instruments)
    iv_res = iv_model.fit(cov_type='robust')
    print("\n动态面板IV估计（类似系统GMM思路）:")
    print(iv_res.summary)
except Exception as e:
    print(f"IV2SLS估计失败: {e}")
    # 备选：简单FE with lag
    try:
        from linearmodels.panel import DynamicPanelOLS
        dynamic_ols = DynamicPanelOLS(df_gmm['ln_income_ratio'],
                                      df_gmm[['ln_difi', 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']],
                                      entity_effects=True, time_effects=True, lags=1).fit()
        print("\nDynamicPanelOLS结果:")
        print(dynamic_ols)
    except:
        print("DynamicPanelOLS不可用，跳过系统GMM部分")

# ==================== 七、稳健性检验（第七章） ====================
print("\n" + "="*60)
print("第七章 稳健性检验")
print("="*60)

df_rob = df.reset_index()
results_robust = {}

# 稳健性1：剔除11个不完整县份
print("\n【稳健性1】剔除11个不完整县份")
incomplete_counties = ['邢台县', '邯郸县', '肥乡县', '永年县', '抚宁县',
                       '冀州市', '宣化区', '任县', '南和县', '崇礼县', '万全县']
df_rob1 = df_rob[~df_rob['county_std'].isin(incomplete_counties)]
if len(df_rob1) > 0:
    df_rob1 = df_rob1.set_index(['county_std', 'year'])
    y_r1 = df_rob1['ln_income_ratio']
    X_r1 = df_rob1[['ln_difi', 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']]
    X_r1 = sm.add_constant(X_r1)
    data_r1 = pd.concat([y_r1, X_r1], axis=1).dropna()
    mod_r1 = PanelOLS(data_r1['ln_income_ratio'],
                      data_r1.drop('ln_income_ratio', axis=1),
                      entity_effects=True, time_effects=True)
    res_r1 = mod_r1.fit(cov_type='clustered', cluster_entity=True)
    coef_r1 = res_r1.params['ln_difi']
    pval_r1 = res_r1.pvalues['ln_difi']
    print(f" ln_difi系数: {coef_r1:.4f}, P值: {pval_r1:.4f}, 样本量: {len(data_r1)}")
    results_robust['剔除缺失县'] = (coef_r1, pval_r1, len(data_r1))

# ==================== 诊断：稳健性2 (2016-2022) 符号反转原因 ====================
print("\n" + "="*60)
print("诊断：2016-2022年子样本数据检查")
print("="*60)

# 1. 检查子样本的基本统计量
df_check = df_rob[df_rob['year'] >= 2016].copy()
print(f"子样本年份范围：{df_check['year'].min()} - {df_check['year'].max()}")
print(f"子样本观测值数量：{len(df_check)}")
print(f"\n关键变量均值（2016-2022）vs 全样本（2014-2022）：")
print(f"  因变量 ln_income_ratio: 子样本均值 = {df_check['ln_income_ratio'].mean():.4f}, 全样本均值 = {df_rob['ln_income_ratio'].mean():.4f}")
print(f"  核心自变量 ln_difi:     子样本均值 = {df_check['ln_difi'].mean():.4f}, 全样本均值 = {df_rob['ln_difi'].mean():.4f}")

# 2. 检查变量相关性（子样本内）
corr_check = df_check[['ln_income_ratio', 'ln_difi', 'ln_gdp', 'ln_fiscal']].corr()
print("\n子样本内变量相关系数矩阵：")
print(corr_check.round(4))

# 3. 快速运行一个简单OLS（不加固定效应）看符号
import statsmodels.formula.api as smf
ols_simple = smf.ols('ln_income_ratio ~ ln_difi', data=df_check).fit()
print(f"\n简单OLS (2016-2022): ln_difi系数 = {ols_simple.params['ln_difi']:.4f}, P值 = {ols_simple.pvalues['ln_difi']:.4f}")

# 4. 检查是否存在极端异常值（如 ln_income_ratio 或 ln_difi 的分布）
print("\n变量分位数（子样本）：")
for var in ['ln_income_ratio', 'ln_difi']:
    q = df_check[var].quantile([0.01, 0.25, 0.5, 0.75, 0.99])
    print(f"  {var}: 1%={q.iloc[0]:.4f}, 25%={q.iloc[1]:.4f}, 50%={q.iloc[2]:.4f}, 75%={q.iloc[3]:.4f}, 99%={q.iloc[4]:.4f}")

# 5. 检查时间趋势：分别看2016年和2022年的均值差异
y2016 = df_check[df_check['year']==2016]['ln_income_ratio'].mean()
y2022 = df_check[df_check['year']==2022]['ln_income_ratio'].mean()
difi2016 = df_check[df_check['year']==2016]['ln_difi'].mean()
difi2022 = df_check[df_check['year']==2022]['ln_difi'].mean()
print(f"\n2016 vs 2022 对比：")
print(f"  ln_income_ratio: 2016年={y2016:.4f}, 2022年={y2022:.4f}, 变化 = {y2022-y2016:.4f}")
print(f"  ln_difi:         2016年={difi2016:.4f}, 2022年={difi2022:.4f}, 变化 = {difi2022-difi2016:.4f}")

# 6. 重要检查：是否因为 `df_rob2` 在后续处理中索引错误导致变量错位？
# 这里直接演示用PanelOLS重新跑一次，输出系数
df_panel = df_check.set_index(['county_std', 'year'])
y_panel = df_panel['ln_income_ratio']
X_panel = df_panel[['ln_difi', 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']]
X_panel = sm.add_constant(X_panel)
try:
    from linearmodels.panel import PanelOLS
    mod_panel = PanelOLS(y_panel, X_panel, entity_effects=True, time_effects=True)
    res_panel = mod_panel.fit(cov_type='clustered', cluster_entity=True)
    print(f"\n【直接使用PanelOLS重新估计2016-2022子样本】")
    print(f"ln_difi系数 = {res_panel.params['ln_difi']:.4f}, P值 = {res_panel.pvalues['ln_difi']:.4f}")
except Exception as e:
    print(f"PanelOLS重新估计失败：{e}")

print("="*60 + "\n")


# 稳健性2：缩短时间窗口至2016-2022年
print("\n【稳健性2】缩短时间窗口至2016-2022年")
df_rob2 = df_rob[df_rob['year'] >= 2016]
if len(df_rob2) > 0:
    df_rob2 = df_rob2.set_index(['county_std', 'year'])
    y_r2 = df_rob2['ln_income_ratio']
    X_r2 = df_rob2[['ln_difi', 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']]
    X_r2 = sm.add_constant(X_r2)
    data_r2 = pd.concat([y_r2, X_r2], axis=1).dropna()
    mod_r2 = PanelOLS(data_r2['ln_income_ratio'],
                      data_r2.drop('ln_income_ratio', axis=1),
                      entity_effects=True, time_effects=True)
    res_r2 = mod_r2.fit(cov_type='clustered', cluster_entity=True)
    coef_r2 = res_r2.params['ln_difi']
    pval_r2 = res_r2.pvalues['ln_difi']
    print(f" ln_difi系数: {coef_r2:.4f}, P值: {pval_r2:.4f}, 样本量: {len(data_r2)}")
    results_robust['2016-2022年'] = (coef_r2, pval_r2, len(data_r2))

# 稳健性3：替换被解释变量（使用收入差）
print("\n【稳健性3】替换被解释变量（城乡收入差对数）")
df_rob3 = df.reset_index()
if 'ln_income_gap' not in df_rob3.columns:
    df_rob3['income_gap'] = df_rob3['urban_income'] - df_rob3['rural_income']
    df_rob3['ln_income_gap'] = np.log(df_rob3['income_gap'])
df_rob3 = df_rob3.set_index(['county_std', 'year'])
y_r3 = df_rob3['ln_income_gap']
X_r3 = df_rob3[['ln_difi', 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']]
X_r3 = sm.add_constant(X_r3)
data_r3 = pd.concat([y_r3, X_r3], axis=1).dropna()
mod_r3 = PanelOLS(data_r3['ln_income_gap'],
                  data_r3.drop('ln_income_gap', axis=1),
                  entity_effects=True, time_effects=True)
res_r3 = mod_r3.fit(cov_type='clustered', cluster_entity=True)
coef_r3 = res_r3.params['ln_difi']
pval_r3 = res_r3.pvalues['ln_difi']
print(f" ln_difi系数: {coef_r3:.4f}, P值: {pval_r3:.4f}, 样本量: {len(data_r3)}")
results_robust['收入差替代'] = (coef_r3, pval_r3, len(data_r3))

print("\n【稳健性检验汇总】")
print("-" * 55)
print(f"{'检验方法':<20} {'系数':<10} {'P值':<10} {'样本量':<10}")
print("-" * 55)
for name, (coef, pval, n) in results_robust.items():
    stars = '***' if pval < 0.01 else '**' if pval < 0.05 else '*' if pval < 0.1 else ''
    print(f"{name:<20} {coef:<10.4f} {pval:<10.4f} {n:<10}")
print("-" * 55)

# ==================== 诊断：贫困县匹配情况 ====================
print("\n" + "="*60)
print("贫困县匹配诊断")
print("="*60)

# 取出未设置索引的数据框（df_het 还未定义的话，用 df_reset 或直接从 df 重置索引）
df_diag = df.reset_index()

# 显示数据中的县名样例（前20个），以便对比格式
print("数据中的县名样例（前20个）：")
print(df_diag['county_std'].unique()[:20])

# 显示您代码中定义的贫困县列表（前10个）
poverty_counties = [
    '阜平县', '涞源县', '顺平县', '唐县', '望都县', '易县',
    '张北县', '康保县', '沽源县', '尚义县', '蔚县', '阳原县', '怀安县', '万全县', '赤城县', '崇礼县',
    '丰宁', '围场', '隆化县', '平泉县', '滦平县',
    '行唐县', '灵寿县', '赞皇县', '平山县',
    '大名县', '魏县', '广宗县', '威县', '新河县', '巨鹿县', '临城县', '南和县',
    '海兴县', '盐山县', '南皮县', '献县', '孟村', '东光县',
    '武强县', '武邑县', '饶阳县', '阜城县', '景县', '故城县'
]
print("\n贫困县列表样例（前10个）：")
print(poverty_counties[:10])

# 使用您原来的匹配规则（子串包含）诊断匹配结果
df_diag['is_poverty_original'] = df_diag['county_std'].apply(
    lambda x: 1 if any(p in str(x) for p in poverty_counties) else 0
)
matched_original = df_diag[df_diag['is_poverty_original'] == 1]['county_std'].unique()
print(f"\n【原始匹配规则】匹配到的贫困县数量：{len(matched_original)}")
print(f"匹配到的县名单：{sorted(matched_original)}")

# 检查哪些贫困县在数据中真实存在但未被匹配
unique_counties = set(df_diag['county_std'].unique())
expected_in_data = [p for p in poverty_counties if p in unique_counties]
print(f"\n贫困县列表在数据中真实存在的县数量：{len(expected_in_data)}")
print(f"存在但未匹配上的县：{set(expected_in_data) - set(matched_original)}")

# 检查是否匹配了过多的非贫困县（误匹配）
false_positive = [c for c in matched_original if c not in expected_in_data]
print(f"\n误匹配的非贫困县（不应在贫困县列表中的）：{false_positive[:10]}")


# ==================== 八、异质性分析（第八章） ====================
print("\n" + "="*60)
print("第八章 异质性分析")
print("="*60)

df_het = df.reset_index()

# 8.1 贫困县 vs 非贫困县
print("\n【异质性1】贫困县 vs 非贫困县分组回归")
poverty_counties = [
    '阜平县', '涞源县', '顺平县', '唐县', '望都县', '易县',
    '张北县', '康保县', '沽源县', '尚义县', '蔚县', '阳原县', '怀安县', '万全县', '赤城县', '崇礼县',
    '丰宁', '围场', '隆化县', '平泉县', '滦平县',
    '行唐县', '灵寿县', '赞皇县', '平山县',
    '大名县', '魏县', '广宗县', '威县', '新河县', '巨鹿县', '临城县', '南和县',
    '海兴县', '盐山县', '南皮县', '献县', '孟村', '东光县',
    '武强县', '武邑县', '饶阳县', '阜城县', '景县', '故城县'
]
df_het['is_poverty'] = df_het['county_std'].apply(
    lambda x: 1 if any(p in str(x) for p in poverty_counties) else 0
)

df_pov = df_het[df_het['is_poverty'] == 1].set_index(['county_std', 'year'])
if len(df_pov) > 0:
    y_pov = df_pov['ln_income_ratio']
    X_pov = df_pov[['ln_difi', 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']]
    X_pov = sm.add_constant(X_pov)
    data_pov = pd.concat([y_pov, X_pov], axis=1).dropna()
    mod_pov = PanelOLS(data_pov['ln_income_ratio'],
                       data_pov.drop('ln_income_ratio', axis=1),
                       entity_effects=True, time_effects=True)
    res_pov = mod_pov.fit(cov_type='clustered', cluster_entity=True)
    coef_pov = res_pov.params['ln_difi']
    pval_pov = res_pov.pvalues['ln_difi']
    print(f"贫困县样本: {len(data_pov)}个观测值, ln_difi系数: {coef_pov:.4f}, P值: {pval_pov:.4f}")

df_nonpov = df_het[df_het['is_poverty'] == 0].set_index(['county_std', 'year'])
if len(df_nonpov) > 0:
    y_nonpov = df_nonpov['ln_income_ratio']
    X_nonpov = df_nonpov[['ln_difi', 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']]
    X_nonpov = sm.add_constant(X_nonpov)
    data_nonpov = pd.concat([y_nonpov, X_nonpov], axis=1).dropna()
    mod_nonpov = PanelOLS(data_nonpov['ln_income_ratio'],
                          data_nonpov.drop('ln_income_ratio', axis=1),
                          entity_effects=True, time_effects=True)
    res_nonpov = mod_nonpov.fit(cov_type='clustered', cluster_entity=True)
    coef_nonpov = res_nonpov.params['ln_difi']
    pval_nonpov = res_nonpov.pvalues['ln_difi']
    print(f"非贫困县样本: {len(data_nonpov)}个观测值, ln_difi系数: {coef_nonpov:.4f}, P值: {pval_nonpov:.4f}")

# 8.2 环京县 vs 非环京县
print("\n【异质性2】环京县 vs 非环京县分组回归")
beijing_ring_counties = [
    '三河市', '大厂', '香河县', '固安县', '永清县', '涿鹿县', '赤城县',
    '怀来县', '涞水县', '易县', '涞源县', '宣化区', '万全区'
]
df_het['is_ring'] = df_het['county_std'].apply(
    lambda x: 1 if any(r in str(x) for r in beijing_ring_counties) else 0
)

df_ring = df_het[df_het['is_ring'] == 1].set_index(['county_std', 'year'])
if len(df_ring) > 0:
    y_ring = df_ring['ln_income_ratio']
    X_ring = df_ring[['ln_difi', 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']]
    X_ring = sm.add_constant(X_ring)
    data_ring = pd.concat([y_ring, X_ring], axis=1).dropna()
    mod_ring = PanelOLS(data_ring['ln_income_ratio'],
                        data_ring.drop('ln_income_ratio', axis=1),
                        entity_effects=True, time_effects=True)
    res_ring = mod_ring.fit(cov_type='clustered', cluster_entity=True)
    coef_ring = res_ring.params['ln_difi']
    pval_ring = res_ring.pvalues['ln_difi']
    print(f"环京县样本: {len(data_ring)}个观测值, ln_difi系数: {coef_ring:.4f}, P值: {pval_ring:.4f}")

df_nonring = df_het[df_het['is_ring'] == 0].set_index(['county_std', 'year'])
if len(df_nonring) > 0:
    y_nonring = df_nonring['ln_income_ratio']
    X_nonring = df_nonring[['ln_difi', 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']]
    X_nonring = sm.add_constant(X_nonring)
    data_nonring = pd.concat([y_nonring, X_nonring], axis=1).dropna()
    mod_nonring = PanelOLS(data_nonring['ln_income_ratio'],
                           data_nonring.drop('ln_income_ratio', axis=1),
                           entity_effects=True, time_effects=True)
    res_nonring = mod_nonring.fit(cov_type='clustered', cluster_entity=True)
    coef_nonring = res_nonring.params['ln_difi']
    pval_nonring = res_nonring.pvalues['ln_difi']
    print(f"非环京县样本: {len(data_nonring)}个观测值, ln_difi系数: {coef_nonring:.4f}, P值: {pval_nonring:.4f}")

# 8.3 农业主导县 vs 非农主导县
print("\n【异质性3】农业主导县 vs 非农主导县分组回归")
median_primary = df_het['primary_share'].median()
df_het['is_agri'] = (df_het['primary_share'] > median_primary).astype(int)

df_agri = df_het[df_het['is_agri'] == 1].set_index(['county_std', 'year'])
if len(df_agri) > 0:
    y_agri = df_agri['ln_income_ratio']
    X_agri = df_agri[['ln_difi', 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']]
    X_agri = sm.add_constant(X_agri)
    data_agri = pd.concat([y_agri, X_agri], axis=1).dropna()
    mod_agri = PanelOLS(data_agri['ln_income_ratio'],
                        data_agri.drop('ln_income_ratio', axis=1),
                        entity_effects=True, time_effects=True)
    res_agri = mod_agri.fit(cov_type='clustered', cluster_entity=True)
    coef_agri = res_agri.params['ln_difi']
    pval_agri = res_agri.pvalues['ln_difi']
    print(f"农业主导县样本: {len(data_agri)}个观测值, ln_difi系数: {coef_agri:.4f}, P值: {pval_agri:.4f}")

df_nonagri = df_het[df_het['is_agri'] == 0].set_index(['county_std', 'year'])
if len(df_nonagri) > 0:
    y_nonagri = df_nonagri['ln_income_ratio']
    X_nonagri = df_nonagri[['ln_difi', 'ln_gdp', 'ln_fiscal', 'primary_share', 'tertiary_share']]
    X_nonagri = sm.add_constant(X_nonagri)
    data_nonagri = pd.concat([y_nonagri, X_nonagri], axis=1).dropna()
    mod_nonagri = PanelOLS(data_nonagri['ln_income_ratio'],
                           data_nonagri.drop('ln_income_ratio', axis=1),
                           entity_effects=True, time_effects=True)
    res_nonagri = mod_nonagri.fit(cov_type='clustered', cluster_entity=True)
    coef_nonagri = res_nonagri.params['ln_difi']
    pval_nonagri = res_nonagri.pvalues['ln_difi']
    print(f"非农主导县样本: {len(data_nonagri)}个观测值, ln_difi系数: {coef_nonagri:.4f}, P值: {pval_nonagri:.4f}")

print("\n所有回归分析完成。")