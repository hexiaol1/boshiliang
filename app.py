import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# 设置 Matplotlib 支持中文和负号
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans', 'Trebuchet MS']
plt.rcParams['axes.unicode_minus'] = False

# =========================================================================
# 0. 基础物理常数与计算核心
# =========================================================================
DT_F = 189.0  # 流体声波时差 (μs/ft)

def compaction_model(z, dt_ma, phi0, c):
    """指数压实模型 (Wyllie + Athy 耦合)"""
    return dt_ma + (DT_F - dt_ma) * phi0 * np.exp(-c * z)

@st.cache_data
def generate_sample_data():
    """生成符合物理规律的演示数据集 (供无上传文件时测试)"""
    np.random.seed(42)
    dt_ma_sh, phi0_sh, c_sh = 55.0, 0.45, 0.00075
    dt_ma_an, phi0_an, c_an = 46.1, 0.28, 0.00065
    
    # 标准井 (Z_UNC=1500m, 已知 ΔH=450m)
    z_std = np.linspace(1550, 3100, 100)
    dt_std_sh = compaction_model(z_std - 600, dt_ma_sh, phi0_sh, c_sh) + np.random.normal(0, 0.5, len(z_std))
    dt_std_an = compaction_model(z_std + 450, dt_ma_an, phi0_an, c_an) + np.random.normal(0, 0.4, len(z_std))
    df_std = pd.DataFrame({'Depth': z_std, 'DT_Shale': dt_std_sh, 'DT_Andesite': dt_std_an})
    
    # 目标井A (Z_UNC=1850m, 待求 ΔH_true=820m)
    z_unk = np.linspace(1900, 3200, 100)
    dt_unk_sh = compaction_model(z_unk - 500, dt_ma_sh, phi0_sh, c_sh) + np.random.normal(0, 0.5, len(z_unk))
    dt_unk_an = compaction_model(z_unk + 820, dt_ma_an, phi0_an, c_an) + np.random.normal(0, 0.4, len(z_unk))
    df_unk = pd.DataFrame({'Depth': z_unk, 'DT_Shale': dt_unk_sh, 'DT_Andesite': dt_unk_an})
    
    return df_std, df_unk

# =========================================================================
# 1. 软件界面构建
# =========================================================================
st.set_page_config(page_title="火山岩区剥蚀量恢复系统", layout="wide")

st.title("🌋 基于稳定溢流相安山岩等效骨架反算的剥蚀量恢复系统")
st.markdown("""
通过稳定溢流相安山岩（打包原生基质、均一微裂缝和轻微蚀变为“等效骨架”）替代缺失泥岩，实现剥蚀不整合面（Erosion Unconformity）剥蚀厚度（$\Delta H$）的精确恢复。
*   **阶段一**：标准井 (已知剥蚀量) 👉 反算标定安山岩等效骨架 $\Delta t_{ma,an}$ 与正常压实斜率 $c$。
*   **阶段二**：目标井 (未知剥蚀量) 👉 引入标定参数，将下伏安山岩向右“靠拢归位”至泥岩基准，向上延伸至不整合面交点垂线，计算正值 $\Delta H$。
""")

# =========================================================================
# 2. 侧边栏：数据输入
# =========================================================================
st.sidebar.header("📁 数据载入与配置")
data_mode = st.sidebar.radio("选择数据源", ["使用系统内置演示数据", "上传自定义数据 (CSV/Excel)"])

if data_mode == "使用系统内置演示数据":
    df_std_raw, df_unk_raw = generate_sample_data()
    st.sidebar.success("已加载内置演示数据。")
else:
    uploaded_std = st.sidebar.file_uploader("1. 上传标准井数据", type=["csv", "xlsx"])
    uploaded_unk = st.sidebar.file_uploader("2. 上传未知目标井数据", type=["csv", "xlsx"])
    
    if uploaded_std and uploaded_unk:
        df_std_raw = pd.read_csv(uploaded_std) if uploaded_std.name.endswith('.csv') else pd.read_excel(uploaded_std)
        df_unk_raw = pd.read_csv(uploaded_unk) if uploaded_unk.name.endswith('.csv') else pd.read_excel(uploaded_unk)
    else:
        st.sidebar.warning("请上传标准井和未知井文件。已暂用演示数据：")
        df_std_raw, df_unk_raw = generate_sample_data()

# 侧边栏全局地质参数
st.sidebar.header("⛰️ 地质参数设置")
Z_UNC_STD = st.sidebar.number_input("标准井不整合面深度 (m)", value=1500.0, step=50.0)
KNOWN_DH_STD = st.sidebar.number_input("标准井已知剥蚀量 ΔH_std (m)", value=450.0, step=10.0)
Z_UNC_UNK = st.sidebar.number_input("目标未知井不整合面深度 (m)", value=1850.0, step=50.0)

# 数据预览与列名映射
st.subheader("📊 1. 数据对齐与检验")
col1, col2 = st.columns(2)
with col1:
    st.write("**标准井 (预览)**")
    st.dataframe(df_std_raw.head(3), use_container_width=True)
with col2:
    st.write("**未知目标井 (预览)**")
    st.dataframe(df_unk_raw.head(3), use_container_width=True)

# =========================================================================
# 3. 阶段一：标准井多参数反演与参数标定
# =========================================================================
st.subheader("🎯 2. 标准井 (Known Well) 压实参数反算与标定")

# 数据选择与预处理（标准井）
try:
    z_std_all = df_std_raw['Depth'].values
    dt_sh_std = df_std_raw['DT_Shale'].values
    dt_an_std = df_std_raw['DT_Andesite'].values
except KeyError:
    st.error("数据表必须包含 Depth, DT_Shale, DT_Andesite 列！请检查输入。")
    st.stop()

# 剔除不整合面上覆，仅用下伏安山岩段进行骨架和压实反演 (确保 z > Z_UNC)
valid_idx = (z_std_all > Z_UNC_STD) & (~np.isnan(dt_an_std))
z_std_sub = z_std_all[valid_idx]
dt_std_sub = dt_an_std[valid_idx]

# 定义标准井已知 ΔH 的反演目标函数
def std_well_fit(z, dt_ma, phi0, c):
    # z_paleo = z_現今 + 已知剥蚀量
    return compaction_model(z + KNOWN_DH_STD, dt_ma, phi0, c)

popt_std, pcov_std = curve_fit(
    std_well_fit, z_std_sub, dt_std_sub, 
    p0=[48.0, 0.30, 0.0006], 
    bounds=([40.0, 0.05, 1e-5], [62.0, 0.60, 2e-3])
)
dt_ma_an_est, phi0_an_est, c_an_est = popt_std

# 上覆泥岩拟合 (确定基准)
sh_idx_std = (z_std_all < Z_UNC_STD) & (~np.isnan(dt_sh_std))
popt_sh_std, _ = curve_fit(
    lambda z, phi0, c: compaction_model(z, 55.0, phi0, c),
    z_std_all[sh_idx_std], dt_sh_std[sh_idx_std],
    p0=[0.45, 0.00075], bounds=([0.1, 1e-5], [0.65, 2e-3])
)
phi0_sh_std, c_sh_std = popt_sh_std

# 指标展示
stat1, stat2, stat3 = st.columns(3)
stat1.metric("反算安山岩等效骨架 Δt_ma,an (μs/ft)", f"{dt_ma_an_est:.2f}", "标定参考值: 46.1")
stat2.metric("反算安山岩初始等效孔隙度 φ0", f"{phi0_an_est:.4f}")
stat3.metric("反算安山岩压实速率 c (m⁻¹)", f"{c_an_est:.6f}")

# =========================================================================
# 4. 阶段二：应用标定参数反演目标井剥蚀量 ΔH
# =========================================================================
st.subheader("🧭 3. 目标井 (Target Well) 岩性归位与剥蚀量 ΔH 恢复")

try:
    z_unk_all = df_unk_raw['Depth'].values
    dt_sh_unk = df_unk_raw['DT_Shale'].values
    dt_an_unk = df_unk_raw['DT_Andesite'].values
except KeyError:
    st.error("目标井数据表不完整！")
    st.stop()

# (1) 目标井上覆泥岩趋势拟合 (求交点 C)
sh_idx_unk = (z_unk_all < Z_UNC_UNK) & (~np.isnan(dt_sh_unk))
popt_sh_unk, _ = curve_fit(
    lambda z, phi0: compaction_model(z, 55.0, phi0, c_sh_std),  # 继承标准井泥岩压实斜率
    z_unk_all[sh_idx_unk], dt_sh_unk[sh_idx_unk],
    p0=[0.45], bounds=([0.1], [0.65])
)
phi0_sh_unk = popt_sh_unk[0]

def shale_trend_unk(z):
    return compaction_model(z, 55.0, phi0_sh_unk, c_sh_std)

dt_C = shale_trend_unk(Z_UNC_UNK)  # 交点 C 处的声波时差

# (2) 目标井下伏安山岩段拟合
an_idx_unk = (z_unk_all > Z_UNC_UNK) & (~np.isnan(dt_an_unk))
z_an_unk_sub = z_unk_all[an_idx_unk]
dt_an_unk_sub = dt_an_unk[an_idx_unk]

popt_an_unk, _ = curve_fit(
    lambda z, A_an: dt_ma_an_est + A_an * np.exp(-c_an_est * z), # 固定标准井反算的骨架与斜率
    z_an_unk_sub, dt_an_unk_sub,
    p0=[40.0], bounds=([5.0], [150.0])
)
A_an_unk_est = popt_an_unk[0]

# (3) 物理等效向泥岩靠拢平移 + 求解 D 深度与正值 ΔH_unk
# 确定在剥蚀面处安山岩等效向右平移量，控制红虚线向上延伸
# 利用标定常数比例进行向右“归位”，求取向上外推截止的深度 z_D
z_D_guess = Z_UNC_UNK - 100.0
dt_shift_const = dt_C - (dt_ma_an_est + A_an_unk_est * np.exp(-c_an_est * z_D_guess))

def an_shifted_trend_unk(z, dh):
    # 将剥蚀面下安山岩归位，并外推
    dt_an_raw = dt_ma_an_est + A_an_unk_est * np.exp(-c_an_est * (z + dh))
    return dt_an_raw + (dt_C - (dt_ma_an_est + A_an_unk_est * np.exp(-c_an_est * Z_UNC_UNK)))

# 计算剥蚀量 (红虚线向上平行延伸直到撞上 C 的垂直截止线 D 处截止)
z_D_calc = -(1.0 / c_an_est) * np.log((dt_C - dt_shift_const - dt_ma_an_est) / A_an_unk_est)
dh_unk_calc = Z_UNC_UNK - z_D_calc

# 确保剥蚀量不为负且正常呈现
if dh_unk_calc < 0:
    st.warning("⚠️ 计算所得剥蚀厚度为负值，可能为地质无剥蚀或不整合深度设定有误。")
    dh_unk_calc = 0.0

# 结果高亮卡片
col_res1, col_res2, col_res3 = st.columns(3)
col_res1.metric("交点 C 处时差 Δt_C (μs/ft)", f"{dt_C:.2f}")
col_res2.metric("恢复延伸终点 D 深度 (m)", f"{z_D_calc:.1f}", f"古埋深: {z_D_calc:.1f} m")
col_res3.markdown(
    f"<div style='background-color:#edf8e9; padding: 10px; border-radius: 5px; border-left: 5px solid #2ca25f'>"
    f"<span style='color:#006d2c; font-weight:bold;'>🎯 求得目标井剥蚀厚度 ΔH</span><br>"
    f"<span style='font-size: 24px; font-weight:bold; color:#00441b;'>+{dh_unk_calc:.1f} m</span>"
    f"</div>", unsafe_allow_html=True
)

# =========================================================================
# 5. 可视化模块 (模式图)
# =========================================================================
st.subheader("📈 4. 双井压实趋势与几何交会恢复对比图")

# 用户可调节绘图选项
col_opt1, col_opt2 = st.columns(2)
with col_opt1:
    view_mode = st.radio("选择横轴坐标系", ["原始声波时差 (μs/ft) - 线性尺度", "孔隙声波时差 (Δt - Δt_ma) - 半对数平行直线尺度"])
with col_opt2:
    depth_limit = st.slider("自定义深度显示范围 (m)", int(np.min(z_std_all)-100), int(np.max(z_unk_all)+100), (1050, 2600))

fig = plt.figure(figsize=(14.5, 6.8))
gs = gridspec.GridSpec(1, 5, width_ratios=[0.18, 0.90, 0.06, 0.18, 1.25], wspace=0.12)

def draw_lith_col(ax, z_unc, title, show_dh=False, z_top_band=None):
    ax.set_xlim(0, 1)
    ax.set_ylim(depth_limit[1], depth_limit[0])
    ax.set_xticks([])
    ax.set_title(title, fontsize=9.5, fontweight='bold', pad=8)
    
    # 上覆泥岩段
    ax.add_patch(Rectangle((0, depth_limit[0]), 1, z_unc - depth_limit[0], fc='#d9d9d9', ec='#444', hatch='--', lw=0.8))
    ax.text(0.5, (depth_limit[0] + z_unc)/2 - 30, '上覆\n泥岩段', ha='center', va='center', fontsize=8, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.12', fc='white', alpha=0.85, ec='none'))
    
    # 下伏安山岩段
    ax.add_patch(Rectangle((0, z_unc), 1, depth_limit[1] - z_unc, fc='#ccebc5', ec='#444', hatch='++', lw=0.8))
    ax.text(0.5, (z_unc + depth_limit[1])/2, '下伏溢流相\n安山岩段', ha='center', va='center', fontsize=8, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.12', fc='white', alpha=0.85, ec='none'))
    
    # 被剥蚀部分高亮
    if show_dh and z_top_band is not None and z_top_band < z_unc:
        ax.add_patch(Rectangle((0, z_top_band), 1, z_unc - z_top_band, fc='#2ca25f', alpha=0.35, ec='#006d2c', ls='--', lw=1.2))
        ax.text(0.5, (z_top_band + z_unc)/2, f'恢复剥蚀\n+{dh_unk_calc:.0f}m', ha='center', va='center',
                fontsize=7.5, fontweight='bold', color='#00441b')
        
    xw = np.linspace(0, 1, 40)
    ax.plot(xw, z_unc + 10 * np.sin(6 * np.pi * xw), color='#e31a1c', lw=2.0)

# L1: 标准井岩性柱 & C1: 标准井分析图
ax1_lith = fig.add_subplot(gs[0, 0])
ax1 = fig.add_subplot(gs[0, 1])
draw_lith_col(ax1_lith, Z_UNC_STD, "标准井岩性")
ax1_lith.set_ylabel("现今埋深 Depth (m)", fontsize=11, fontweight='bold')

# L2: 目标井岩性柱 & C2: 目标井分析图
ax2_lith = fig.add_subplot(gs[0, 3])
ax2 = fig.add_subplot(gs[0, 4])
draw_lith_col(ax2_lith, Z_UNC_UNK, "目标井岩性", show_dh=True, z_top_band=z_D_calc)

# 中间隔离
ax_mid = fig.add_subplot(gs[0, 2])
ax_mid.axis('off')

# ----------------- 绘图计算 -----------------
z_plot = np.linspace(depth_limit[0], depth_limit[1], 300)
z_u_sh = z_plot[z_plot <= Z_UNC_UNK]
z_d_an = z_plot[z_plot >= Z_UNC_UNK]
z_ext_unk = np.linspace(z_D_calc, Z_UNC_UNK, 100)

if view_mode == "原始声波时差 (μs/ft) - 线性尺度":
    # --- 左图：标准井 (演示/原始) ---
    ax1.scatter(dt_sh_std[z_std_all <= Z_UNC_STD], z_std_all[z_std_all <= Z_UNC_STD], c='#2b5c8f', s=15, alpha=0.5, label='上覆泥岩点')
    ax1.scatter(dt_an_std[z_std_all > Z_UNC_STD], z_std_all[z_std_all > Z_UNC_STD], c='#756bb1', s=18, alpha=0.6, label='安山岩实测点')
    ax1.plot(compaction_model(z_u_sh, DT_MA_SH, phi0_sh_std, c_sh_std), z_u_sh, c='#2b5c8f', lw=2.0)
    ax1.plot(compaction_model(z_d_an + KNOWN_DH_STD, dt_ma_an_est, phi0_an_est, c_an_est), z_d_an, c='#1f78b4', lw=2.2, label='安山岩拟合(已知ΔH_std)')
    ax1.axvline(dt_ma_an_est, color='#756bb1', ls='--', lw=1.5, label=f'等效骨架 Δt_ma,an={dt_ma_an_est:.1f}')
    ax1.axhline(Z_UNC_STD, color='k', ls='-.', lw=1.2)
    ax1.set_xlim(42, 115)
    ax1.set_xlabel("声波时差 AC (μs/ft)", fontsize=10)
    
    # --- 右图：目标井 ---
    ax2.scatter(dt_sh_unk[z_unk_all <= Z_UNC_UNK], z_unk_all[z_unk_all <= Z_UNC_UNK], c='#2b5c8f', s=15, alpha=0.5)
    ax2.plot(shale_trend_unk(z_u_sh), z_u_sh, c='#2b5c8f', lw=2.3, label='① 上覆泥岩拟合线')
    
    ax2.scatter(dt_an_unk[z_unk_all > Z_UNC_UNK], z_unk_all[z_unk_all > Z_UNC_UNK], c='#756bb1', s=18, alpha=0.6, label='下伏安山岩')
    ax2.plot(dt_ma_an_est + A_an_unk_est*np.exp(-c_an_est*z_d_an), z_d_an, c='#756bb1', lw=2.0, label='② 安山岩拟合线')
    
    # 靠拢归位线与延伸线
    dt_shifted_p = an_shifted_trend_unk(z_d_an, 0.0)
    ax2.plot(dt_shifted_p, z_d_an, c='#e31a1c', lw=2.4, label='③ 安山岩靠拢归位线')
    dt_ext_p = an_shifted_trend_unk(z_ext_unk, 0.0)
    ax2.plot(dt_ext_p, z_ext_unk, c='#e31a1c', ls='--', lw=2.0, label='④ 向上平行延伸')
    
    # 平移箭头
    for y_arrow in [2000, 2250, 2480]:
        x0 = dt_ma_an_est + A_an_unk_est * np.exp(-c_an_est * y_arrow)
        x1 = an_shifted_trend_unk(y_arrow, 0.0)
        ax2.annotate('', xy=(x1, y_arrow), xytext=(x0, y_arrow), arrowprops=dict(arrowstyle='->', color='#ff7f00', lw=1.5))
    
    # 截止交会点几何标注
    ax2.axhline(Z_UNC_UNK, color='k', ls='-.', lw=1.2)
    ax2.axhline(z_D_calc, color='#006d2c', ls=':', lw=1.4)
    ax2.plot([dt_C, dt_C], [Z_UNC_UNK, z_D_calc - 40], color='#2b5c8f', ls='--', lw=1.8, label='⑤ 交点 C 垂直截止线')
    ax2.scatter([dt_C, dt_C], [Z_UNC_UNK, z_D_calc], c=['#2b5c8f', '#ff0000'], s=50, zorder=12, edgecolors='k')
    ax2.text(dt_C + 1.2, Z_UNC_UNK + 35, "交点 C", fontsize=8.5, color='#2b5c8f', fontweight='bold')
    ax2.text(dt_C - 1.2, z_D_calc - 20, "延伸终点 D", fontsize=8.5, color='#b30000', fontweight='bold', ha='right')
    
    ax2.annotate('', xy=(dt_C + 1.2, z_D_calc), xytext=(dt_C + 1.2, Z_UNC_UNK), arrowprops=dict(arrowstyle='<->', color='#006d2c', lw=2.2))
    ax2.text(dt_C + 2.2, (Z_UNC_UNK + z_D_calc)/2, f"剥蚀量 ΔH = +{dh_unk_calc:.0f} m", color='#00441b', fontsize=9.2, fontweight='bold', va='center',
             bbox=dict(boxstyle='round,pad=0.2', fc='#edf8e9', ec='#2ca25f', lw=1.0))
    
    ax2.set_xlim(42, 115)
    ax2.set_xlabel("声波时差 AC (μs/ft)", fontsize=10)

else:
    # --- 左图：半对数 (Δt - Δt_ma) ---
    ddt_sh_std = dt_sh_std - 55.0
    ddt_an_std = dt_an_std - dt_ma_an_est
    ax1.scatter(ddt_sh_std[z_std_all <= Z_UNC_STD], z_std_all[z_std_all <= Z_UNC_STD], c='#2b5c8f', s=15, alpha=0.4, label='上覆泥岩孔隙AC')
    ax1.scatter(ddt_an_std[z_std_all > Z_UNC_STD], z_std_all[z_std_all > Z_UNC_STD], c='#756bb1', s=18, alpha=0.5, label='安山岩等效孔隙AC')
    
    # 绘制严格平行直线
    ax1.plot((DT_F - 55.0) * phi0_sh_std * np.exp(-c_sh_std * z_u_sh), z_u_sh, c='#2b5c8f', lw=2.0)
    ax1.plot(phi0_an_est * (DT_F - dt_ma_an_est) * np.exp(-c_an_est * (z_d_an + KNOWN_DH_STD)), z_d_an, c='#1f78b4', lw=2.2, label='正常平行压实(标准井)')
    ax1.axhline(Z_UNC_STD, color='k', ls='-.', lw=1.2)
    ax1.set_xscale('log')
    ax1.set_xlim(4.5, 36.0)
    ax1.set_xlabel("孔隙声波时差 Δt - Δt_ma (对数尺度)", fontsize=10)
    
    # --- 右图：半对数 ---
    ddt_sh_unk = dt_sh_unk - 55.0
    ddt_an_unk = dt_an_unk - dt_ma_an_est
    ax2.scatter(ddt_sh_unk[z_unk_all <= Z_UNC_UNK], z_unk_all[z_unk_all <= Z_UNC_UNK], c='#2b5c8f', s=15, alpha=0.4)
    ax2.plot(ddt_shale_trend_val := (DT_F - 55.0) * phi0_sh_unk * np.exp(-c_sh_std * z_u_sh), z_u_sh, c='#2b5c8f', lw=2.4, label='① 上覆泥岩直线')
    
    ax2.scatter(ddt_an_unk[z_unk_all > Z_UNC_UNK], z_unk_all[z_unk_all > Z_UNC_UNK], c='#756bb1', s=18, alpha=0.5)
    ddt_an_fit_curve = A_an_unk_est * np.exp(-c_an_est * z_d_an)
    ax2.plot(ddt_an_fit_curve, z_d_an, c='#756bb1', lw=2.0, label='② 安山岩平行直线')
    
    # 等效对数等距靠拢与延伸
    ddt_C_val = (DT_F - 55.0) * phi0_sh_unk * np.exp(-c_sh_std * Z_UNC_UNK)
    ddt_shifted_val = ddt_an_fit_curve * (ddt_C_val / (A_an_unk_est * np.exp(-c_an_est * z_D_calc)))
    ax2.plot(ddt_shifted_val, z_d_an, c='#e31a1c', lw=2.5, label='③ 靠拢归位线(直线化)')
    
    ddt_ext_val = A_an_unk_est * np.exp(-c_an_est * z_ext_unk) * (ddt_C_val / (A_an_unk_est * np.exp(-c_an_est * z_D_calc)))
    ax2.plot(ddt_ext_val, z_ext_unk, c='#e31a1c', ls='--', lw=2.2)
    
    # 靠拢平移标注
    for y_arr in [2050, 2260, 2450]:
        x0 = A_an_unk_est * np.exp(-c_an_est * y_arr)
        x1 = x0 * (ddt_C_val / (A_an_unk_est * np.exp(-c_an_est * z_D_calc)))
        ax2.annotate('', xy=(x1, y_arr), xytext=(x0, y_arr), arrowprops=dict(arrowstyle='->', color='#ff7f00', lw=1.5))
        
    ax2.axhline(Z_UNC_UNK, color='k', ls='-.', lw=1.2)
    ax2.axhline(z_D_calc, color='#006d2c', ls=':', lw=1.4)
    ax2.plot([ddt_C_val, ddt_C_val], [Z_UNC_UNK, z_D_calc - 40], color='#2b5c8f', ls='--', lw=1.8)
    ax2.scatter([ddt_C_val, ddt_C_val], [Z_UNC_UNK, z_D_calc], c=['#2b5c8f', '#ff0000'], s=50, zorder=12, edgecolors='k')
    
    ax2.annotate('', xy=(ddt_C_val * 1.05, z_D_calc), xytext=(ddt_C_val * 1.05, Z_UNC_UNK), arrowprops=dict(arrowstyle='<->', color='#006d2c', lw=2.2))
    ax2.text(ddt_C_val * 1.12, (Z_UNC_UNK + z_D_calc)/2, f"剥蚀量 ΔH = +{dh_unk_calc:.0f} m", color='#00441b', fontsize=9.2, fontweight='bold', va='center',
             bbox=dict(boxstyle='round,pad=0.2', fc='#edf8e9', ec='#2ca25f', lw=1.0))
    
    ax2.set_xscale('log')
    ax2.set_xlim(4.5, 36.0)
    ax2.set_xlabel("孔隙声波时差 Δt - Δt_ma (对数尺度)", fontsize=10)

# 公共美化
for ax, name in [(ax1, "标准井 (已知 ΔH_std=450m) 反算标定"), (ax2, "未知井 (待求 ΔH) 交会求取")]:
    ax.set_ylim(depth_limit[1], depth_limit[0])
    ax.set_title(name, fontsize=11, fontweight='bold')
    ax.grid(True, which="both", ls='--', alpha=0.3)
    ax.legend(loc='lower right', fontsize=8, framealpha=0.9)

st.pyplot(fig)

# =========================================================================
# 6. 地质报告说明
# =========================================================================
st.markdown("---")
st.markdown("""
### 📘 报告生成与地质解释
1.  **宏观等效与物理可靠性验证**：该靶区稳定溢流相安山岩（岩相席状延伸）通过标准井反算得出等效骨架为 **`{dt_ma_an_est:.2f} μs/ft`**。这一标定值将原生基质、均一微裂缝及微蚀变统一打包，消除了传统的火山岩非均质性难题，使安山岩退化为与泥岩等效的“骨架+压实孔隙”二元模型。
2.  **目标井剥蚀解析**：由于压实规律的共性（斜率一致），将目标井下伏安山岩向泥岩归位（对数等距平移）后，向上平行延伸撞击由“不整合面与泥岩交点 C”确定的声波时差截止线。由此算得目标井剥蚀量为 **`{dh_calc:.1f} m`**。
""".format(dt_ma_an_est=dt_ma_an_est, dh_calc=dh_unk_calc))
