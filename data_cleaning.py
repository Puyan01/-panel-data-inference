import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ===================== 解决中文显示问题 =====================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ========================== 一、数据读取 ==========================
stats_path = "河北统计年鉴数据.xlsx"
pku_path = "北大县域数据.xlsx"

df_stats = pd.read_excel(stats_path, sheet_name="Sheet1", header=1)
df_pku = pd.read_excel(pku_path, sheet_name="Sheet1", header=0)

# ========================== 二、列名标准化 ==========================
df_stats.rename(columns={
    '年份': 'year',
    '区县': 'county',
    '城镇居民人均可支配收入(元)': 'urban_income',
    '农村居民人均可支配收入(元)': 'rural_income',
    '城乡收入比': 'income_ratio',
    '人均地区生产总值(元/人)': 'gdp_percap',
    '地方财政一般预算支出(万元)': 'fiscal_exp',
    '第一产业增加值(万元)': 'gdp_primary',
    '第二产业增加值(万元)': 'gdp_secondary',
    '第三产业增加值(万元)': 'gdp_tertiary',
    '常住人口(万人)': 'population'
}, inplace=True)

df_pku.rename(columns={
    'year': 'year',
    'county_name_year14': 'county',
    'index_aggregate': 'difi_index',
    'coverage_breadth': 'difi_coverage',
    'usage_depth': 'difi_usage',
    'digitization_level': 'difi_digi'
}, inplace=True)

# ========================== 三、县名标准化函数 ==========================
def standardize_county_name(name):
    """统一县名，解决撤县设市/撤县设区导致的名称不一致"""
    city_to_county = {
        '平泉市': '平泉县',
        '滦州市': '滦县',
        '肥乡区': '肥乡县',
        '永年区': '永年县',
        '抚宁区': '抚宁县',
        '冀州区': '冀州市',
        '崇礼区': '崇礼县',
        '万全区': '万全县',
        '任泽区': '任县',
        '南和区': '南和县',
    }
    return city_to_county.get(name, name)

# 应用标准化
df_stats['county_std'] = df_stats['county'].apply(standardize_county_name)
df_pku['county_std'] = df_pku['county'].apply(standardize_county_name)

# ========================== 四、数据清洗 ==========================
print("=== 数据质量检查 ===")

# 检查收入比一致性
df_stats['income_ratio_calc'] = df_stats['urban_income'] / df_stats['rural_income']
ratio_diff = abs(df_stats['income_ratio'] - df_stats['income_ratio_calc'])
outliers = df_stats[ratio_diff > 0.5]
if len(outliers) > 0:
    print(f"⚠️ 发现{len(outliers)}条收入比异常记录")
    print(outliers[['year', 'county', 'income_ratio', 'income_ratio_calc']].head())

print(f"合并前：年鉴缺失值总数 = {df_stats.isnull().sum().sum()}")
print(f"合并前：北大缺失值总数 = {df_pku.isnull().sum().sum()}")

# 保留有效样本
df_stats = df_stats[df_stats['income_ratio'] > 0].copy()
df_pku = df_pku[df_pku['difi_index'].notna()].copy()

# ========================== 五、合并数据 ==========================
df_stats = df_stats[(df_stats['year'] >= 2014) & (df_stats['year'] <= 2022)]
df_pku = df_pku[(df_pku['year'] >= 2014) & (df_pku['year'] <= 2022)]

df = pd.merge(
    df_stats, df_pku,
    on=['year', 'county_std'],
    how='inner',
    suffixes=('_stats', '_pku')
)

# 匹配情况诊断
full_2014 = set(df_pku[df_pku['year'] == 2014]['county_std'])
actual_2014 = set(df[df['year'] == 2014]['county_std'])
missing_2014 = full_2014 - actual_2014
print(f"北大2014年县数：{len(full_2014)}，合并后2014年县数：{len(actual_2014)}")
print(f"2014年缺失的县：{missing_2014}")

print(f"\n合并后记录数: {len(df)}")
print(f"涉及县数量: {df['county_std'].nunique()}")
print(f"年份范围: {df['year'].min()}-{df['year'].max()}")

# ========================== 六、生成分析变量 ==========================
df['ln_income_ratio'] = np.log(df['income_ratio'])
df['ln_difi'] = np.log(df['difi_index'])
df['ln_gdp'] = np.log(df['gdp_percap'])
df['ln_fiscal'] = np.log(df['fiscal_exp'])

total_gdp = df['gdp_primary'] + df['gdp_secondary'] + df['gdp_tertiary']
df['primary_share'] = df['gdp_primary'] / total_gdp
df['tertiary_share'] = df['gdp_tertiary'] / total_gdp

# 滞后变量
df = df.sort_values(['county_std', 'year'])
df['L1_difi'] = df.groupby('county_std')['difi_index'].shift(1)
df['L2_difi'] = df.groupby('county_std')['difi_index'].shift(2)

# ========================== 七、描述性统计表 ==========================
print("\n=== 主要变量描述性统计 ===")
desc_vars = ['income_ratio', 'difi_index', 'difi_coverage', 'difi_usage',
             'gdp_percap', 'primary_share', 'tertiary_share']
desc_df = df[desc_vars].describe().round(2)
print(desc_df)

# ========================== 八、描述性统计图（第四章图4-1、4-2、4-3） ==========================
print("\n" + "="*60)
print("生成描述性统计图（图4-1、4-2、4-3）")
print("="*60)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 图4-1：城乡收入比核密度估计图
df['income_ratio'].dropna().plot.density(ax=axes[0], color='steelblue', linewidth=2)
axes[0].axvline(df['income_ratio'].mean(), color='red', linestyle='--',
                label=f'均值={df["income_ratio"].mean():.2f}')
axes[0].axvline(df['income_ratio'].median(), color='green', linestyle='--',
                label=f'中位数={df["income_ratio"].median():.2f}')
axes[0].set_xlabel('城乡收入比', fontsize=11)
axes[0].set_ylabel('密度', fontsize=11)
axes[0].set_title('图4-1 河北省县域城乡收入比分布（核密度）', fontsize=12)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 图4-2：DIFI指数及各维度时间趋势
yearly_difi = df.groupby('year')['difi_index'].mean()
yearly_coverage = df.groupby('year')['difi_coverage'].mean()
yearly_usage = df.groupby('year')['difi_usage'].mean()
yearly_digi = df.groupby('year')['difi_digi'].mean()

axes[1].plot(yearly_difi.index, yearly_difi.values, marker='o',
             linewidth=2, label='总指数', color='navy')
axes[1].plot(yearly_coverage.index, yearly_coverage.values,
             marker='s', label='覆盖广度', linestyle='--')
axes[1].plot(yearly_usage.index, yearly_usage.values,
             marker='^', label='使用深度', linestyle=':')
axes[1].plot(yearly_digi.index, yearly_digi.values,
             marker='d', label='数字化程度', linestyle='-.')
axes[1].set_xlabel('年份', fontsize=11)
axes[1].set_ylabel('DIFI指数', fontsize=11)
axes[1].set_title('图4-2 数字普惠金融指数时间趋势（2014-2022）', fontsize=12)
axes[1].legend(fontsize=9)
axes[1].grid(True, alpha=0.3)

# 图4-3：城乡收入比时间趋势
yearly_ratio = df.groupby('year')['income_ratio'].mean()
axes[2].plot(yearly_ratio.index, yearly_ratio.values, marker='o',
             linewidth=2.5, color='darkred', markersize=8)
axes[2].fill_between(yearly_ratio.index, yearly_ratio.values, alpha=0.3, color='lightcoral')
axes[2].set_xlabel('年份', fontsize=11)
axes[2].set_ylabel('城乡收入比', fontsize=11)
axes[2].set_title('图4-3 河北省县域城乡收入比时间趋势（2014-2022）', fontsize=12)
axes[2].grid(True, alpha=0.3)

# 添加趋势注释
axes[2].annotate(f'2014年: {yearly_ratio.iloc[0]:.2f}\n2022年: {yearly_ratio.iloc[-1]:.2f}\n降幅: {((yearly_ratio.iloc[-1]-yearly_ratio.iloc[0])/yearly_ratio.iloc[0]*100):.1f}%',
                 xy=(2022, yearly_ratio.iloc[-1]), xytext=(2020, 2.35),
                 arrowprops=dict(arrowstyle='->', color='black'),
                 fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('描述性统计图_图4.png', dpi=300, bbox_inches='tight')
print("\n✓ 图4-1、4-2、4-3已保存至: 描述性统计图_图4.png")
plt.close()

# ========================== 九、导出数据 ==========================
df.to_csv('hebei_panel_final.csv', index=False, encoding='utf-8-sig')
df.to_excel('hebei_panel_final.xlsx', index=False)
print("数据已导出：hebei_panel_final.csv 和 hebei_panel_final.xlsx")

print("\n✅ 数据处理完成！")
print(f"最终样本: {len(df)}条观测，{df['county_std'].nunique()}个县，{df['year'].nunique()}个年份")
print(f"变量数: {len(df.columns)}个")


