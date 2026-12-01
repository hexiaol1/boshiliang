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
    """生成包含上覆泥岩 + 下伏安山岩的完整演示数据集"""
    np.random.seed(42)
    dt_ma_sh, phi0_sh, c_sh = 55.0, 0.45, 0.00075
    dt_ma_an, phi0_an, c_an = 46.1, 0.28, 0.00065
    
    # --- 1. 标准井 (不整合面 Z_UNC=1500m, 已知剥蚀量 ΔH=450m) ---
    z_std_up = np.linspace(800, 1480, 45)    # 剥蚀面上覆泥岩段
    z_std_dn = np.linspace(1520, 3100, 90)   # 剥蚀面下伏安山岩段
    z_std_all = np.concatenate([z_std_up, z_std_dn])
    
    dt_std_sh = np.concatenate([
        compaction_model(z_std_up, dt_ma_sh, phi0_sh, c_sh) + np.random.normal(0, 0.5, len(z_std_up)),
        np.full(len(z_std_dn), np.nan)
    ])
    dt_std_an = np.concatenate([
        np.full(len(z_std_up), np.nan),
        compaction_model(z_std_dn + 450.0, dt_ma_an, phi0_an, c_an) + np.random.normal(0, 0.4, len(z_std_dn))
    ])
    df_std = pd.DataFrame({'Depth': z_std_all, 'DT_Shale': dt_std_sh, 'DT_Andesite': dt_std_an})
    
    # --- 2. 未知目标井 (不整合面 Z_UNC=1850m, 待求剥蚀量 ΔH_true=820m) ---
    z_unk_up = np.linspace(1000, 1830, 50)   # 剥蚀面上覆泥岩段
    z_unk_dn = np.linspace(1870, 3200, 90)   # 剥蚀面下伏安山岩段
    z_unk_all = np.concatenate([z_unk_up, z_unk_dn])
    
    dt_unk_sh = np.concatenate([
        compaction_model(z_unk_up, dt_ma_sh, phi0_sh, c_sh) + np.random.normal(0, 0.5, len(z_unk_up)),
        np.full(len(z_unk_dn), np.nan)
    ])
    dt_unk_an = np.concatenate([
        np.full(len(z_unk_up), np.nan),
        compaction_model(z_unk_dn + 820.0, dt_ma_an, phi0_an, c_an) + np.random.normal(0, 0.4, len(z_unk_dn))
    ])
    df_unk = pd.DataFrame({'Depth': z_unk_all, 'DT_Shale': dt_unk_sh, 'DT_Andesite': dt_unk_an})
    
    return df_std, df_unk

# =========================================================================
# 1. 软件界面构建
# =========================================================================
st.set_page_config(page_title="火山岩区剥蚀量恢复系统", layout="wide")

st.title("🌋 基于稳定溢流相安山岩等效骨架反算的剥蚀量恢复系统")
st.markdown("""
通过稳定溢流相安山岩（打包原生基质、均一微裂缝和轻微蚀变为“等效骨架”）替代缺失泥岩，实现剥蚀不整合面剥蚀厚度（$\Delta H$）的精确恢复。
*   **阶段一**：标准井（已知剥蚀量）👉 反算标定安山岩等效骨架 $\Delta t_{ma,an}$ 与正常压实斜率 $c$。
*   **阶段二**：目标井（未知剥蚀量）👉 引入标定参数，将下伏安山岩向右“靠拢归位”至泥岩基准，向上延伸至不整合面交点垂线，计算正值 $\Delta H$。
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

# 提供模板下载方便用户准备真实数据
st.sidebar.download_button(
    label="📥 下载标准井数据模板 (CSV)",
    data=generate_sample_data()[0].to_csv(index=False).encode('utf-8-sig'),
    file_name="standard_well_template.csv",
    mime="text/csv"
)

# 侧边栏全局地质参数
st.sidebar.header("⛰️ 地质参数设置")
Z_UNC_STD = st.sidebar.number_input("标准井不整合面深度 (m)", value=1500.0, step=50.0)
KNOWN_DH_STD = st.sidebar.number_input("标准井已知剥蚀量 ΔH_std (m)", value=450.0, step=10.0)
Z_UNC_UNK = st.sidebar.number_input("目标未知井不整合面深度 (m)", value=1850.0, step=50.0)
DT_MA_SH_DEFAULT = st.sidebar.number_input("泥岩骨架时差 Δt_ma,sh (μs/ft)", value=55.0, step=1.0)

# 数据预览与列名校验
st.subheader("📊 1. 数据对齐与检验")
col1, col2 = st.columns(2)
with col1:
    st.write("**标准井 (预览)**")
    st.dataframe(df_std_raw.head(4), use_container_width=True)
with col2:
    st.write("**未知目标井 (预览)**")
    st.dataframe(df_unk_raw.head(4), use_container_width=True)

# =========================================================================
# 3. 阶段一：标准井多参数反演与参数标定
# =========================================================================
st.subheader("🎯 2. 标准井 (Known Well) 压实参数反算与标定")

required_cols = {'Depth', 'DT_Shale', 'DT_Andesite'}
if not required_cols.issubset(df_std_raw.columns) or not required_cols.issubset(df_unk_raw.columns):
    st.error("数据表必须包含 `Depth`、`DT_Shale`、`DT_Andesite` 三列！请下载左侧模板核对列名。")
    st.stop()

z_std_all = df_std_raw['Depth'].values
dt_sh_std = df_std_raw['DT_Shale'].values
dt_an_std = df_std_raw['DT_Andesite'].values

# 筛选标准井下伏安山岩段 (z > Z_UNC_STD)
valid_an_std = (z_std_all > Z_UNC_STD) & (~np.isnan(dt_an_std))
if np.sum(valid_an_std) < 5:
    st.error(f"标准井在剥蚀面 ({Z_UNC_STD} m) 以下的有效安山岩数据点不足 5 个，请检查不整合面深度设置或数据！")
    st.stop()

z_std_sub = z_std_all[valid_an_std]
dt_std_sub = dt_an_std[valid_an_std]

def std_well_fit(z, dt_ma, phi0, c):
    return compaction_model(z + KNOWN_DH_STD, dt_ma, phi0, c)

popt_std, _ = curve_fit(
    std_well_fit, z_std_sub, dt_std_sub, 
    p0=[48.0, 0.30, 0.00065], 
    bounds=([40.0, 0.05, 1e-5], [62.0, 0.65, 3e-3])
)
dt_ma_an_est, phi0_an_est, c_an_est = popt_std

# 容错处理：标准井上覆泥岩拟合（若标准井无上覆泥岩点，使用默认值避免报错）
sh_idx_std = (z_std_all < Z_UNC_STD) & (~np.isnan(dt_sh_std))
if np.sum(sh_idx_std) >= 3:
    popt_sh_std, _ = curve_fit(
        lambda z, phi0, c: compaction_model(z, DT_MA_SH_DEFAULT, phi0, c),
        z_std_all[sh_idx_std], dt_sh_std[sh_idx_std],
        p0=[0.45, 0.00075], bounds=([0.1, 1e-5], [0.70, 3e-3])
    )
    phi0_sh_std, c_sh_std = popt_sh_std
else:
    phi0_sh_std, c_sh_std = 0.45, c_an_est
    st.info("ℹ️ 标准井剥蚀面之上未检测到有效泥岩点，已自动继承安山岩压实速率作为基准斜率。")

stat1, stat2, stat3 = st.columns(3)
stat1.metric("反算安山岩等效骨架 Δt_ma,an (μs/ft)", f"{dt_ma_an_est:.2f}", "理论标定值: 46.1")
stat2.metric("反算安山岩初始等效孔隙度 φ0", f"{phi0_an_est:.4f}")
stat3.metric("反算安山岩压实速率 c (m⁻¹)", f"{c_an_est:.6f}")

# =========================================================================
# 4. 阶段二：应用标定参数反演目标井剥蚀量 ΔH
# =========================================================================
st.subheader("🧭 3. 目标井 (Target Well) 岩性归位与剥蚀量 ΔH 恢复")

z_unk_all = df_unk_raw['Depth'].values
dt_sh_unk = df_unk_raw['DT_Shale'].values
dt_an_unk = df_unk_raw['DT_Andesite'].values

sh_idx_unk = (z_unk_all < Z_UNC_UNK) & (~np.isnan(dt_sh_unk))
an_idx_unk = (z_unk_all > Z_UNC_UNK) & (~np.isnan(dt_an_unk))

if np.sum(sh_idx_unk) < 3 or np.sum(an_idx_unk) < 5:
    st.error("目标井在剥蚀面之上的有效泥岩点（需 ≥3 个）或之下的有效安山岩点（需 ≥5 个）不足，请检查深度设置！")
    st.stop()

# (1) 目标井上覆泥岩趋势拟合 (求交点 C)
popt_sh_unk, _ = curve_fit(
    lambda z, phi0: compaction_model(z, DT_MA_SH_DEFAULT, phi0, c_sh_std),
    z_unk_all[sh_idx_unk], dt_sh_unk[sh_idx_unk],
    p0=[0.45], bounds=([0.05], [0.75])
)
phi0_sh_unk = popt_sh_unk[0]

def shale_trend_unk(z):
    return compaction_model(z, DT_MA_SH_DEFAULT, phi0_sh_unk, c_sh_std)

dt_C = shale_trend_unk(Z_UNC_UNK)  # 交点 C 处的声波时差

# (2) 目标井下伏安山岩段拟合（固定标准井标定的骨架与压实速率）
z_an_unk_sub = z_unk_all[an_idx_unk]
dt_an_unk_sub = dt_an_unk[an_idx_unk]

popt_an_unk, _ = curve_fit(
    lambda z, A_an: dt_ma_an_est + A_an * np.exp(-c_an_est * z),
    z_an_unk_sub, dt_an_unk_sub,
    p0=[40.0], bounds=([1.0], [200.0])
)
A_an_unk_est = popt_an_unk[0]

# (3) 反推目标井古最大埋深与剥蚀量 ΔH_unk（保证同一压实状态下的岩性归位）
dt_an_at_unc = dt_ma_an_est + A_an_unk_est * np.exp(-c_an_est * Z_UNC_UNK)
z_paleo_unk = -(1.0 / c_an_est) * np.log((dt_an_at_unc - dt_ma_an_est) / ((DT_F - dt_ma_an_est) * phi0_an_est))
dh_unk_calc = max(0.0, z_paleo_unk - Z_UNC_UNK)

# 延伸终点 D 深度（向上平行延伸 dh_unk_calc 后撞击交点 C 垂直截止线）
z_D_calc = Z_UNC_UNK - dh_unk_calc
dt_shift_const = dt_C - (dt_ma_an_est + A_an_unk_est * np.exp(-c_an_est * z_D_calc))

def an_shifted_trend_unk(z):
    return (dt_ma_an_est + A_an_unk_est * np.exp(-c_an_est * z)) + dt_shift_const

col_res1, col_res2, col_res3 = st.columns(3)
col_res1.metric("交点 C 处时差 Δt_C (μs/ft)", f"{dt_C:.2f}")
col_res2.metric("恢复延伸终点 D 深度 (m)", f"{z_D_calc:.1f}")
col_res3.markdown(
    f"<div style='background-color:#edf8e9; padding: 10px; border-radius: 5px; border-left: 5px solid #2ca25f'>"
    f"<span style='color:#006d2c; font-weight:bold;'>🎯 求得目标井剥蚀厚度 ΔH</span><br>"
    f"<span style='font-size: 24px; font-weight:bold; color:#00441b;'>+{dh_unk_calc:.1f} m</span>"
    f"</div>", unsafe_allow_html=True
)

# =========================================================================
# 5. 可视化模块 (双视角模式图)
# =========================================================================
st.subheader("📈 4. 双井压实趋势与几何交会恢复对比图")

col_opt1, col_opt2 = st.columns(2)
with col_opt1:
    view_mode = st.radio("选择横轴坐标系", ["原始声波时差 (μs/ft) - 线性尺度", "孔隙声波时差 (Δt - Δt_ma) - 半对数平行直线尺度"])
with col_opt2:
    z_min_plot = int(min(np.min(z_std_all), np.min(z_unk_all), z_D_calc) - 100)
    z_max_plot = int(max(np.max(z_std_all), np.max(z_unk_all)) + 100)
    depth_limit = st.slider("自定义深度显示范围 (m)", z_min_plot, z_max_plot, (z_min_plot, z_max_plot))

fig = plt.figure(figsize=(14.5, 6.8))
gs = plt.GridSpec(1, 5, width_ratios=[0.18, 0.90, 0.06, 0.18, 1.25], wspace=0.12)

def draw_lith_col(ax, z_unc, title, show_dh=False, z_top_band=None):
    ax.set_xlim(0, 1)
    ax.set_ylim(depth_limit[1], depth_limit[0])
    ax.set_xticks([])
    ax.set_title(title, fontsize=9.5, fontweight='bold', pad=8)
    
    ax.add_patch(plt.Rectangle((0, depth_limit[0]), 1, z_unc - depth_limit[0], fc='#d9d9d9', ec='#444', hatch='--', lw=0.8))
    ax.text(0.5, (depth_limit[0] + z_unc)/2 - 30, '上覆\n泥岩段', ha='center', va='center', fontsize=8, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.12', fc='white', alpha=0.85, ec='none'))
    
    ax.add_patch(plt.Rectangle((0, z_unc), 1, depth_limit[1] - z_unc, fc='#ccebc5', ec='#444', hatch='++', lw=0.8))
    ax.text(0.5, (z_unc + depth_limit[1])/2, '下伏溢流相\n安山岩段', ha='center', va='center', fontsize=8, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.12', fc='white', alpha=0.85, ec='none'))
    
    if show_dh and z_top_band is not None and z_top_band < z_unc:
        ax.add_patch(plt.Rectangle((0, z_top_band), 1, z_unc - z_top_band, fc='#2ca25f', alpha=0.35, ec='#006d2c', ls='--', lw=1.2))
        ax.text(0.5, (z_top_band + z_unc)/2, f'恢复剥蚀\n+{dh_unk_calc:.0f}m', ha='center', va='center',
                fontsize=7.5, fontweight='bold', color='#00441b')
        
    xw = np.linspace(0, 1, 40)
    ax.plot(xw, z_unc + 12 * np.sin(6 * np.pi * xw), color='#e31a1c', lw=2.0)

ax1_lith = fig.add_subplot(gs[0, 0])
ax1 = fig.add_subplot(gs[0, 1])
draw_lith_col(ax1_lith, Z_UNC_STD, "标准井岩性")
ax1_lith.set_ylabel("现今埋深 Depth (m)", fontsize=11, fontweight='bold')

ax2_lith = fig.add_subplot(gs[0, 3])
ax2 = fig.add_subplot(gs[0, 4])
draw_lith_col(ax2_lith, Z_UNC_UNK, "目标井岩性", show_dh=True, z_top_band=z_D_calc)

ax_mid = fig.add_subplot(gs[0, 2])
ax_mid.axis('off')

z_plot = np.linspace(depth_limit[0], depth_limit[1], 300)
z_u_std = z_plot[z_plot <= Z_UNC_STD]
z_d_std = z_plot[z_plot >= Z_UNC_STD]
z_u_unk = z_plot[z_plot <= Z_UNC_UNK]
z_d_unk = z_plot[z_plot >= Z_UNC_UNK]
z_ext_unk = np.linspace(z_D_calc, Z_UNC_UNK, 100)

if view_mode == "原始声波时差 (μs/ft) - 线性尺度":
    # --- 左图：标准井 ---
    if np.sum(sh_idx_std) > 0:
        ax1.scatter(dt_sh_std[sh_idx_std], z_std_all[sh_idx_std], c='#2b5c8f', s=15, alpha=0.5, label='上覆泥岩点')
        ax1.plot(compaction_model(z_u_std, DT_MA_SH_DEFAULT, phi0_sh_std, c_sh_std), z_u_std, c='#2b5c8f', lw=2.0)
    ax1.scatter(dt_an_std[valid_an_std], z_std_all[valid_an_std], c='#756bb1', s=18, alpha=0.6, label='安山岩实测点')
    ax1.plot(compaction_model(z_d_std + KNOWN_DH_STD, dt_ma_an_est, phi0_an_est, c_an_est), z_d_std, c='#1f78b4', lw=2.2, label='安山岩拟合(已知ΔH_std)')
    ax1.axvline(dt_ma_an_est, color='#756bb1', ls='--', lw=1.5, label=f'等效骨架 Δt_ma,an={dt_ma_an_est:.1f}')
    ax1.axhline(Z_UNC_STD, color='k', ls='-.', lw=1.2)
    ax1.set_xlim(42, 115)
    ax1.set_xlabel("声波时差 AC (μs/ft)", fontsize=10)
    
    # --- 右图：目标井 ---
    ax2.scatter(dt_sh_unk[sh_idx_unk], z_unk_all[sh_idx_unk], c='#2b5c8f', s=15, alpha=0.5)
    ax2.plot(shale_trend_unk(z_u_unk), z_u_unk, c='#2b5c8f', lw=2.3, label='① 上覆泥岩拟合线')
    
    ax2.scatter(dt_an_unk[an_idx_unk], z_unk_all[an_idx_unk], c='#756bb1', s=18, alpha=0.6, label='下伏安山岩')
    ax2.plot(dt_ma_an_est + A_an_unk_est*np.exp(-c_an_est*z_d_unk), z_d_unk, c='#756bb1', lw=2.0, label='② 安山岩拟合线')
    
    dt_shifted_p = an_shifted_trend_unk(z_d_unk)
    ax2.plot(dt_shifted_p, z_d_unk, c='#e31a1c', lw=2.4, label='③ 安山岩靠拢归位线')
    dt_ext_p = an_shifted_trend_unk(z_ext_unk)
    ax2.plot(dt_ext_p, z_ext_unk, c='#e31a1c', ls='--', lw=2.0, label='④ 向上平行延伸')
    
    for y_arrow in np.linspace(Z_UNC_UNK + 150, depth_limit[1] - 150, 3):
        x0 = dt_ma_an_est + A_an_unk_est * np.exp(-c_an_est * y_arrow)
        x1 = an_shifted_trend_unk(y_arrow)
        ax2.annotate('', xy=(x1, y_arrow), xytext=(x0, y_arrow), arrowprops=dict(arrowstyle='->', color='#ff7f00', lw=1.5))
    
    ax2.axhline(Z_UNC_UNK, color='k', ls='-.', lw=1.2)
    ax2.axhline(z_D_calc, color='#006d2c', ls=':', lw=1.4)
    ax2.plot([dt_C, dt_C], [Z_UNC_UNK, z_D_calc - 40], color='#2b5c8f', ls='--', lw=1.8, label='⑤ 交点 C 垂直截止线')
    ax2.scatter([dt_C, dt_C], [Z_UNC_UNK, z_D_calc], c=['#2b5c8f', '#ff0000'], s=50, zorder=12, edgecolors='k')
    ax2.text(dt_C + 1.2, Z_UNC_UNK + 45, "交点 C", fontsize=8.5, color='#2b5c8f', fontweight='bold')
    ax2.text(dt_C - 1.2, z_D_calc - 25, "延伸终点 D", fontsize=8.5, color='#b30000', fontweight='bold', ha='right')
    
    ax2.annotate('', xy=(dt_C + 1.2, z_D_calc), xytext=(dt_C + 1.2, Z_UNC_UNK), arrowprops=dict(arrowstyle='<->', color='#006d2c', lw=2.2))
    ax2.text(dt_C + 2.2, (Z_UNC_UNK + z_D_calc)/2, f"剥蚀量 ΔH = +{dh_unk_calc:.0f} m", color='#00441b', fontsize=9.2, fontweight='bold', va='center',
             bbox=dict(boxstyle='round,pad=0.2', fc='#edf8e9', ec='#2ca25f', lw=1.0))
    
    ax2.set_xlim(42, 115)
    ax2.set_xlabel("声波时差 AC (μs/ft)", fontsize=10)

else:
    # --- 左图：半对数 (Δt - Δt_ma) ---
    if np.sum(sh_idx_std) > 0:
        ddt_sh_std = np.clip(dt_sh_std[sh_idx_std] - DT_MA_SH_DEFAULT, 1.0, None)
        ax1.scatter(ddt_sh_std, z_std_all[sh_idx_std], c='#2b5c8f', s=15, alpha=0.4, label='上覆泥岩孔隙AC')
        ax1.plot((DT_F - DT_MA_SH_DEFAULT) * phi0_sh_std * np.exp(-c_sh_std * z_u_std), z_u_std, c='#2b5c8f', lw=2.0)
    ddt_an_std = np.clip(dt_an_std[valid_an_std] - dt_ma_an_est, 1.0, None)
    ax1.scatter(ddt_an_std, z_std_all[valid_an_std], c='#756bb1', s=18, alpha=0.5, label='安山岩等效孔隙AC')
    ax1.plot(phi0_an_est * (DT_F - dt_ma_an_est) * np.exp(-c_an_est * (z_d_std + KNOWN_DH_STD)), z_d_std, c='#1f78b4', lw=2.2, label='正常平行压实(标准井)')
    ax1.axhline(Z_UNC_STD, color='k', ls='-.', lw=1.2)
    ax1.set_xscale('log')
    ax1.set_xlim(3.5, 45.0)
    ax1.set_xlabel("孔隙声波时差 Δt - Δt_ma (对数尺度)", fontsize=10)
    
    # --- 右图：半对数 ---
    ddt_sh_unk = np.clip(dt_sh_unk[sh_idx_unk] - DT_MA_SH_DEFAULT, 1.0, None)
    ddt_an_unk = np.clip(dt_an_unk[an_idx_unk] - dt_ma_an_est, 1.0, None)
    ax2.scatter(ddt_sh_unk, z_unk_all[sh_idx_unk], c='#2b5c8f', s=15, alpha=0.4)
    ax2.plot((DT_F - DT_MA_SH_DEFAULT) * phi0_sh_unk * np.exp(-c_sh_std * z_u_unk), z_u_unk, c='#2b5c8f', lw=2.4, label='① 上覆泥岩直线')
    
    ax2.scatter(ddt_an_unk, z_unk_all[an_idx_unk], c='#756bb1', s=18, alpha=0.5)
    ddt_an_fit_curve = A_an_unk_est * np.exp(-c_an_est * z_d_unk)
    ax2.plot(ddt_an_fit_curve, z_d_unk, c='#756bb1', lw=2.0, label='② 安山岩平行直线')
    
    ddt_C_val = (DT_F - DT_MA_SH_DEFAULT) * phi0_sh_unk * np.exp(-c_sh_std * Z_UNC_UNK)
    scale_fac = ddt_C_val / (A_an_unk_est * np.exp(-c_an_est * z_D_calc))
    ax2.plot(ddt_an_fit_curve * scale_fac, z_d_unk, c='#e31a1c', lw=2.5, label='③ 靠拢归位线(直线化)')
    ax2.plot(A_an_unk_est * np.exp(-c_an_est * z_ext_unk) * scale_fac, z_ext_unk, c='#e31a1c', ls='--', lw=2.2)
    
    for y_arr in np.linspace(Z_UNC_UNK + 150, depth_limit[1] - 150, 3):
        x0 = A_an_unk_est * np.exp(-c_an_est * y_arr)
        x1 = x0 * scale_fac
        ax2.annotate('', xy=(x1, y_arr), xytext=(x0, y_arr), arrowprops=dict(arrowstyle='->', color='#ff7f00', lw=1.5))
        
    ax2.axhline(Z_UNC_UNK, color='k', ls='-.', lw=1.2)
    ax2.axhline(z_D_calc, color='#006d2c', ls=':', lw=1.4)
    ax2.plot([ddt_C_val, ddt_C_val], [Z_UNC_UNK, z_D_calc - 40], color='#2b5c8f', ls='--', lw=1.8)
    ax2.scatter([ddt_C_val, ddt_C_val], [Z_UNC_UNK, z_D_calc], c=['#2b5c8f', '#ff0000'], s=50, zorder=12, edgecolors='k')
    
    ax2.annotate('', xy=(ddt_C_val * 1.05, z_D_calc), xytext=(ddt_C_val * 1.05, Z_UNC_UNK), arrowprops=dict(arrowstyle='<->', color='#006d2c', lw=2.2))
    ax2.text(ddt_C_val * 1.12, (Z_UNC_UNK + z_D_calc)/2, f"剥蚀量 ΔH = +{dh_unk_calc:.0f} m", color='#00441b', fontsize=9.2, fontweight='bold', va='center',
             bbox=dict(boxstyle='round,pad=0.2', fc='#edf8e9', ec='#2ca25f', lw=1.0))
    
    ax2.set_xscale('log')
    ax2.set_xlim(3.5, 45.0)
    ax2.set_xlabel("孔隙声波时差 Δt - Δt_ma (对数尺度)", fontsize=10)

for ax, name in [(ax1, f"标准井 (已知 ΔH_std={KNOWN_DH_STD:.0f}m) 反算标定"), (ax2, "未知井 (待求 ΔH) 交会求取")]:
    ax.set_ylim(depth_limit[1], depth_limit[0])
    ax.set_title(name, fontsize=11, fontweight='bold')
    ax.grid(True, which="both", ls='--', alpha=0.3)
    ax.legend(loc='lower right', fontsize=8, framealpha=0.9)

st.pyplot(fig)
