import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import ScalarFormatter, FixedLocator
from scipy.optimize import curve_fit

# =========================================================================
# 0. 云端与本地中文字体配置
# =========================================================================
def setup_chinese_font():
    font_candidates = [
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
        'C:/Windows/Fonts/simhei.ttf',
        '/System/Library/Fonts/PingFang.ttc'
    ]
    for path in font_candidates:
        if os.path.exists(path):
            fm.fontManager.addfont(path)
            font_prop = fm.FontProperties(fname=path)
            plt.rcParams['font.sans-serif'] = [font_prop.get_name()]
            break
    else:
        plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['mathtext.fontset'] = 'stix'

setup_chinese_font()

DT_F = 189.0  # 孔隙流体声波时差 (μs/ft)

def compaction_model(z, dt_ma, phi0, c):
    """指数压实模型 (Wyllie + Athy)"""
    return dt_ma + (DT_F - dt_ma) * phi0 * np.exp(-c * z)

@st.cache_data
def generate_sample_data():
    """
    生成物理自洽的标准井与目标井演示数据：
    - 统一压实斜率 c = 0.00075 m⁻¹
    - 泥岩骨架 Δt_ma,sh = 55.0 μs/ft, 安山岩等效骨架 Δt_ma,an = 46.1 μs/ft
    - 标准井：Z_unc = 1500 m, 已知剥蚀量 ΔH_std = 450 m
    - 目标井：Z_unc = 1850 m, 真实剥蚀量 ΔH_unk = 150 m
    """
    np.random.seed(42)
    c_true = 0.00075
    dt_ma_sh, phi0_sh = 55.0, 0.45
    dt_ma_an, phi0_an = 46.1, 0.28

    # 1. 标准井 (Z_UNC = 1500m, ΔH_std = 450m)
    z_std_up = np.linspace(900, 1480, 45)
    z_std_dn = np.linspace(1520, 2900, 85)
    z_std_all = np.concatenate([z_std_up, z_std_dn])
    dt_std_sh = np.concatenate([
        compaction_model(z_std_up, dt_ma_sh, phi0_sh, c_true) + np.random.normal(0, 0.35, len(z_std_up)),
        np.full(len(z_std_dn), np.nan)
    ])
    dt_std_an = np.concatenate([
        np.full(len(z_std_up), np.nan),
        compaction_model(z_std_dn + 450.0, dt_ma_an, phi0_an, c_true) + np.random.normal(0, 0.30, len(z_std_dn))
    ])
    df_std = pd.DataFrame({'Depth': z_std_all, 'DT_Shale': dt_std_sh, 'DT_Andesite': dt_std_an})

    # 2. 目标井 (Z_UNC = 1850m, 真实剥蚀量 ΔH_unk = 150m)
    z_unk_up = np.linspace(1350, 1830, 45)
    z_unk_dn = np.linspace(1870, 2600, 75)
    z_unk_all = np.concatenate([z_unk_up, z_unk_dn])
    dt_unk_sh = np.concatenate([
        compaction_model(z_unk_up, dt_ma_sh, phi0_sh, c_true) + np.random.normal(0, 0.35, len(z_unk_up)),
        np.full(len(z_unk_dn), np.nan)
    ])
    dt_unk_an = np.concatenate([
        np.full(len(z_unk_up), np.nan),
        compaction_model(z_unk_dn + 150.0, dt_ma_an, phi0_an, c_true) + np.random.normal(0, 0.30, len(z_unk_dn))
    ])
    df_unk = pd.DataFrame({'Depth': z_unk_all, 'DT_Shale': dt_unk_sh, 'DT_Andesite': dt_unk_an})

    return df_std, df_unk

# =========================================================================
# 1. 页面布局与标题
# =========================================================================
st.set_page_config(page_title="安山岩等效骨架标定与剥蚀量恢复系统", layout="wide")

st.title("🌋 基于稳定溢流相安山岩替代泥岩的声波时差法剥蚀量恢复系统")
st.markdown("""
**核心工作流：**
1. **第一步（标准井建立与参数标定）：** 输入已知剥蚀量 $\Delta H_{std}$ 的标准井，消除参数共线性，精准反算安山岩等效骨架 $\Delta t_{ma,an}$、压实速率 $c$ 及标准岩性归位因子。
2. **第二步（目标井应用与剥蚀量求取）：** 将标定参数迁移至未知井，在**半对数坐标系（$\Delta t - \Delta t_{ma}$）**中把下伏安山岩拟合直线向泥岩靠拢归位，并向上平行延伸至交点 $C$ 垂线（点 $D$），直接求取剥蚀厚度 $\Delta H$。
""")

# =========================================================================
# 2. 侧边栏：数据源配置
# =========================================================================
st.sidebar.header("📁 1. 数据源选择")
data_mode = st.sidebar.radio("选择数据输入方式", ["使用系统内置演示数据", "上传自定义测井数据 (CSV/Excel)"])

df_std_demo, df_unk_demo = generate_sample_data()

if data_mode == "使用系统内置演示数据":
    df_std_raw, df_unk_raw = df_std_demo, df_unk_demo
    st.sidebar.success("✅ 已加载内置自洽演示数据（标准井剥蚀 450m，目标井剥蚀 150m）")
else:
    up_std = st.sidebar.file_uploader("① 上传标准井数据 (Depth, DT_Shale, DT_Andesite)", type=["csv", "xlsx"])
    up_unk = st.sidebar.file_uploader("② 上传目标井数据 (Depth, DT_Shale, DT_Andesite)", type=["csv", "xlsx"])
    df_std_raw = (pd.read_csv(up_std) if up_std.name.endswith('.csv') else pd.read_excel(up_std)) if up_std else df_std_demo
    df_unk_raw = (pd.read_csv(up_unk) if up_unk.name.endswith('.csv') else pd.read_excel(up_unk)) if up_unk else df_unk_demo
    if not (up_std and up_unk):
        st.sidebar.info("请上传两口井的测井数据，当前暂用演示数据预览。")

st.sidebar.markdown("---")
st.sidebar.subheader("📥 数据模板下载")
st.sidebar.download_button(
    "下载标准井模板 (CSV)",
    data=df_std_demo.to_csv(index=False).encode('utf-8-sig'),
    file_name="standard_well_template.csv", mime="text/csv"
)
st.sidebar.download_button(
    "下载目标井模板 (CSV)",
    data=df_unk_demo.to_csv(index=False).encode('utf-8-sig'),
    file_name="target_well_template.csv", mime="text/csv"
)

# =========================================================================
# 3. 第一步：标准井建立与等效骨架参数反算
# =========================================================================
st.header("🎯 第一步：标准井建立与等效骨架参数标定")

col_s1, col_s2, col_s3 = st.columns(3)
with col_s1:
    Z_UNC_STD = st.number_input("标准井不整合面埋深 Z_unc,std (m)", value=1500.0, step=10.0)
with col_s2:
    KNOWN_DH_STD = st.number_input("标准井已知剥蚀量 ΔH_std (m)", value=450.0, step=10.0)
with col_s3:
    DT_MA_SH = st.number_input("区域泥岩骨架时差 Δt_ma,sh (μs/ft)", value=55.0, step=0.5)

required_cols = {'Depth', 'DT_Shale', 'DT_Andesite'}
if not required_cols.issubset(df_std_raw.columns) or not required_cols.issubset(df_unk_raw.columns):
    st.error("数据表必须包含 `Depth`、`DT_Shale`、`DT_Andesite` 三列！请下载左侧模板核对列名。")
    st.stop()

z_std_all = df_std_raw['Depth'].values
dt_sh_std = df_std_raw['DT_Shale'].values
dt_an_std = df_std_raw['DT_Andesite'].values

valid_an_std = (z_std_all > Z_UNC_STD) & (~np.isnan(dt_an_std))
if np.sum(valid_an_std) < 5:
    st.error(f"标准井在不整合面 ({Z_UNC_STD} m) 以下的有效安山岩点不足 5 个！")
    st.stop()

# (1) 先拟合标准井下伏安山岩的指数衰减曲线：Δt(z) = Δt_ma,an + A_std * exp(-c * z)
# 消除了 φ0 与 ΔH_std 的共线性，直接得到精确的等效骨架 Δt_ma,an 和斜率 c
popt_an_std, _ = curve_fit(
    lambda z, dt_ma, A_std, c: dt_ma + A_std * np.exp(-c * z),
    z_std_all[valid_an_std], dt_an_std[valid_an_std],
    p0=[46.0, 35.0, 0.00075],
    bounds=([38.0, 2.0, 1e-5], [62.0, 200.0, 3e-3]),
    maxfev=10000
)
dt_ma_an_est, A_an_std_est, c_an_est = popt_an_std

# 结合已知剥蚀量 KNOWN_DH_STD 反算未剥蚀状态下的标准初始孔隙度 φ0,an
phi0_an_est = (A_an_std_est * np.exp(c_an_est * KNOWN_DH_STD)) / (DT_F - dt_ma_an_est)

# (2) 拟合标准井上覆泥岩段
sh_idx_std = (z_std_all < Z_UNC_STD) & (~np.isnan(dt_sh_std))
if np.sum(sh_idx_std) >= 3:
    popt_sh_std, _ = curve_fit(
        lambda z, phi0, c: compaction_model(z, DT_MA_SH, phi0, c),
        z_std_all[sh_idx_std], dt_sh_std[sh_idx_std],
        p0=[0.45, c_an_est], bounds=([0.05, 1e-5], [0.80, 3e-3])
    )
    phi0_sh_std, c_sh_std = popt_sh_std
else:
    phi0_sh_std, c_sh_std = 0.45, c_an_est

# 计算标准井标定出的“同深度岩性孔隙时差比例因子 K_lith = (Δt_sh - Δt_ma,sh) / (Δt_an - Δt_ma,an)”
# 用于将任意目标井的安山岩孔隙声波时差等价转换（向右平移靠拢）到泥岩基准体系！
K_lith_std = ((DT_F - DT_MA_SH) * phi0_sh_std) / ((DT_F - dt_ma_an_est) * phi0_an_est)

m1, m2, m3, m4 = st.columns(4)
m1.metric("反算安山岩等效骨架 Δt_ma,an", f"{dt_ma_an_est:.2f} μs/ft")
m2.metric("反算压实斜率 c", f"{c_an_est:.6f} m⁻¹")
m3.metric("标准初始孔隙度 φ0,an", f"{phi0_an_est:.4f}")
m4.metric("标定岩性靠拢比例因子 K_lith", f"{K_lith_std:.3f}")

with st.expander("查看标准井原始数据表"):
    st.dataframe(df_std_raw, use_container_width=True, height=160)

# =========================================================================
# 4. 第二步：应用标定参数至目标井求取未知剥蚀量
# =========================================================================
st.markdown("---")
st.header("🧭 第二步：目标井应用与剥蚀厚度求取")

col_u1, col_u2 = st.columns(2)
with col_u1:
    Z_UNC_UNK = st.number_input("目标井不整合面埋深 Z_unc (m)", value=1850.0, step=10.0)
with col_u2:
    inherit_slope = st.checkbox("采用标准井标定的统一压实斜率 c（保证半对数直线严格平行）", value=True)

z_unk_all = df_unk_raw['Depth'].values
dt_sh_unk = df_unk_raw['DT_Shale'].values
dt_an_unk = df_unk_raw['DT_Andesite'].values

sh_idx_unk = (z_unk_all < Z_UNC_UNK) & (~np.isnan(dt_sh_unk))
an_idx_unk = (z_unk_all > Z_UNC_UNK) & (~np.isnan(dt_an_unk))

if np.sum(sh_idx_unk) < 3 or np.sum(an_idx_unk) < 5:
    st.error("目标井在剥蚀面之上的有效泥岩点（需 ≥3 个）或之下的有效安山岩点（需 ≥5 个）不足！")
    st.stop()

c_use = c_an_est if inherit_slope else c_sh_std

# (1) 拟合目标井上覆泥岩正常压实直线，求与剥蚀面交点 C 的孔隙声波时差 ddt_C
popt_sh_unk, _ = curve_fit(
    lambda z, phi0: compaction_model(z, DT_MA_SH, phi0, c_use),
    z_unk_all[sh_idx_unk], dt_sh_unk[sh_idx_unk],
    p0=[0.45], bounds=([0.05], [0.85])
)
phi0_sh_unk = popt_sh_unk[0]
ddt_C = (DT_F - DT_MA_SH) * phi0_sh_unk * np.exp(-c_use * Z_UNC_UNK)

# (2) 拟合目标井下伏安山岩直线（固定标准井标定出的 Δt_ma,an 和斜率 c）
popt_an_unk, _ = curve_fit(
    lambda z, A_unk: dt_ma_an_est + A_unk * np.exp(-c_an_est * z),
    z_unk_all[an_idx_unk], dt_an_unk[an_idx_unk],
    p0=[35.0], bounds=([1.0], [250.0])
)
A_an_unk_est = popt_an_unk[0]

# (3) 运用标准井标定的岩性靠拢比例因子 K_lith_std 将下伏安山岩归位到泥岩体系
# 归位后的趋势线：ddt_shifted(z) = K_lith_std * A_an_unk_est * exp(-c_an_est * z)
# 令 ddt_shifted(z_D) == ddt_C，求得向上延伸终点 D 的深度 z_D，进而得到剥蚀厚度 ΔH = Z_UNC_UNK - z_D！
z_D_calc = -(1.0 / c_an_est) * np.log(ddt_C / (K_lith_std * A_an_unk_est))
dh_unk_calc = max(0.0, Z_UNC_UNK - z_D_calc)

r1, r2, r3 = st.columns(3)
r1.metric("交点 C 孔隙声波时差 (Δt - Δt_ma)", f"{ddt_C:.2f} μs/ft")
r2.metric("归位线向上延伸截止点 D 深度", f"{z_D_calc:.1f} m")
r3.markdown(
    f"<div style='background-color:#edf8e9; padding: 10px; border-radius: 6px; border-left: 5px solid #2ca25f'>"
    f"<span style='color:#006d2c; font-weight:bold;'>🎯 目标井恢复剥蚀厚度 ΔH</span><br>"
    f"<span style='font-size: 24px; font-weight:bold; color:#00441b;'>+{dh_unk_calc:.1f} m</span>"
    f"</div>", unsafe_allow_html=True
)

# =========================================================================
# 5. 半对数平行直线对比图
# =========================================================================
st.subheader("📊 第三步：标准井标定与目标井半对数平行直线剥蚀恢复图")

z_min_auto = int(min(np.min(z_std_all), np.min(z_unk_all), z_D_calc) - 60)
z_max_auto = int(max(np.max(z_std_all), np.max(z_unk_all)) + 60)
depth_limit = st.slider("调节纵轴深度显示范围 (m)", z_min_auto, z_max_auto, (z_min_auto, z_max_auto))

fig = plt.figure(figsize=(14.2, 6.6), dpi=150)
gs = plt.GridSpec(1, 5, width_ratios=[0.18, 0.90, 0.06, 0.18, 1.25], wspace=0.11)

def draw_lith_col(ax, z_unc, title, show_dh=False, z_top_band=None):
    ax.set_xlim(0, 1)
    ax.set_ylim(depth_limit[1], depth_limit[0])
    ax.set_xticks([])
    ax.set_title(title, fontsize=9.5, fontweight='bold', pad=8)

    ax.add_patch(plt.Rectangle((0, depth_limit[0]), 1, z_unc - depth_limit[0], fc='#d9d9d9', ec='#444', hatch='--', lw=0.8))
    ax.text(0.5, (depth_limit[0] + z_unc)/2 - 25, '上覆\n泥岩段', ha='center', va='center', fontsize=8, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.12', fc='white', alpha=0.85, ec='none'))

    ax.add_patch(plt.Rectangle((0, z_unc), 1, depth_limit[1] - z_unc, fc='#ccebc5', ec='#444', hatch='++', lw=0.8))
    ax.text(0.5, (z_unc + depth_limit[1])/2, '下伏溢流相\n安山岩段', ha='center', va='center', fontsize=8, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.12', fc='white', alpha=0.85, ec='none'))

    if show_dh and z_top_band is not None and z_top_band < z_unc:
        ax.add_patch(plt.Rectangle((0, z_top_band), 1, z_unc - z_top_band, fc='#2ca25f', alpha=0.35, ec='#006d2c', ls='--', lw=1.2))
        ax.text(0.5, (z_top_band + z_unc)/2, f'ΔH={dh_unk_calc:.0f}m', ha='center', va='center',
                fontsize=7.5, fontweight='bold', color='#00441b')

    xw = np.linspace(0, 1, 40)
    ax.plot(xw, z_unc + 10 * np.sin(6 * np.pi * xw), color='#e31a1c', lw=2.0)

def format_semilog_x(ax, x_min, x_max):
    ax.set_xscale('log')
    ax.set_xlim(x_min, x_max)
    ticks = [t for t in [3, 4, 5, 7, 10, 15, 20, 30, 40] if x_min <= t <= x_max]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.tick_params(axis='x', which='minor', bottom=False)
    ax.set_xlabel("孔隙声波时差 Δt - Δt_ma (μs/ft，对数刻度)", fontsize=10.5, fontweight='bold')

# --- 左图：标准井标定图 ---
ax1_lith = fig.add_subplot(gs[0, 0])
ax1 = fig.add_subplot(gs[0, 1])
draw_lith_col(ax1_lith, Z_UNC_STD, "标准井岩性")
ax1_lith.set_ylabel("现今埋深 Depth (m)", fontsize=11, fontweight='bold')

z_u_std = np.linspace(depth_limit[0], Z_UNC_STD, 80)
z_d_std = np.linspace(Z_UNC_STD, depth_limit[1], 100)

if np.sum(sh_idx_std) > 0:
    ddt_sh_std_pts = np.clip(dt_sh_std[sh_idx_std] - DT_MA_SH, 1.5, None)
    ax1.scatter(ddt_sh_std_pts, z_std_all[sh_idx_std], c='#2b5c8f', s=18, alpha=0.55, label='上覆泥岩孔隙时差')
    ax1.plot((DT_F - DT_MA_SH) * phi0_sh_std * np.exp(-c_use * z_u_std), z_u_std, c='#2b5c8f', lw=2.3, label='上覆泥岩正常压实直线')

ddt_an_std_pts = np.clip(dt_an_std[valid_an_std] - dt_ma_an_est, 1.5, None)
ax1.scatter(ddt_an_std_pts, z_std_all[valid_an_std], c='#756bb1', s=20, alpha=0.65, label='下伏安山岩等效孔隙时差')
ax1.plot(A_an_std_est * np.exp(-c_an_est * z_d_std), z_d_std, c='#756bb1', lw=2.4,
         label=f'标准井拟合直线 (Δt_ma,an={dt_ma_an_est:.1f})')

ax1.axhline(Z_UNC_STD, color='k', ls='-.', lw=1.3)
ax1.text(13.0, Z_UNC_STD + 280,
         f'已知剥蚀量 ΔH_std = {KNOWN_DH_STD:.0f} m\n反算等效骨架 Δt_ma,an = {dt_ma_an_est:.2f} μs/ft\n标定靠拢因子 K_lith = {K_lith_std:.3f}',
         ha='center', fontsize=8.3, fontweight='bold', color='#4a1486',
         bbox=dict(boxstyle='round,pad=0.28', fc='#f2f0f7', ec='#756bb1'))

format_semilog_x(ax1, 3.0, 38.0)
ax1.set_ylim(depth_limit[1], depth_limit[0])
ax1.set_title(f"(a) 标准井：已知 ΔH_std={KNOWN_DH_STD:.0f}m 反算标定参数", fontsize=10.8, fontweight='bold', color='#4a1486', pad=8)
ax1.grid(True, ls='--', alpha=0.3)
ax1.legend(loc='lower right', fontsize=7.5, framealpha=0.92)

# 中间隔离带
ax_mid = fig.add_subplot(gs[0, 2])
ax_mid.axis('off')

# --- 右图：目标井应用与剥蚀量求取 ---
ax2_lith = fig.add_subplot(gs[0, 3])
ax2 = fig.add_subplot(gs[0, 4])
draw_lith_col(ax2_lith, Z_UNC_UNK, "目标井恢复", show_dh=True, z_top_band=z_D_calc)

z_u_unk = np.linspace(depth_limit[0], Z_UNC_UNK, 80)
z_d_unk = np.linspace(Z_UNC_UNK, depth_limit[1], 100)
z_ext_unk = np.linspace(z_D_calc, Z_UNC_UNK, 60)

# ① 上覆泥岩拟合直线
ddt_sh_unk_pts = np.clip(dt_sh_unk[sh_idx_unk] - DT_MA_SH, 1.5, None)
ax2.scatter(ddt_sh_unk_pts, z_unk_all[sh_idx_unk], c='#2b5c8f', s=18, alpha=0.55)
ax2.plot((DT_F - DT_MA_SH) * phi0_sh_unk * np.exp(-c_use * z_u_unk), z_u_unk,
         c='#2b5c8f', lw=2.5, label='① 上覆泥岩拟合直线（交剥蚀面于 C）')

# ② 下伏安山岩原始拟合直线
ddt_an_unk_pts = np.clip(dt_an_unk[an_idx_unk] - dt_ma_an_est, 1.5, None)
ax2.scatter(ddt_an_unk_pts, z_unk_all[an_idx_unk], c='#756bb1', s=20, alpha=0.65)
ddt_an_raw_curve = A_an_unk_est * np.exp(-c_an_est * z_d_unk)
ax2.plot(ddt_an_raw_curve, z_d_unk, c='#756bb1', lw=2.3, label=f'② 下伏安山岩拟合直线 (Δt_ma,an={dt_ma_an_est:.1f})')

# ③ 向泥岩靠拢归位直线 + ④ 向上延伸至 C 垂线截止
ax2.plot(ddt_an_raw_curve * K_lith_std, z_d_unk, c='#e31a1c', lw=2.5, label='③ 安山岩向泥岩靠拢归位直线（平行）')
ax2.plot(A_an_unk_est * np.exp(-c_an_est * z_ext_unk) * K_lith_std, z_ext_unk,
         c='#e31a1c', ls='--', lw=2.4, label='④ 归位直线向上延伸（止于 C 垂线）')

# 横向对数等距平移箭头
for y_arr in np.linspace(Z_UNC_UNK + 140, depth_limit[1] - 120, 3):
    x0 = A_an_unk_est * np.exp(-c_an_est * y_arr)
    x1 = x0 * K_lith_std
    ax2.annotate('', xy=(x1, y_arr), xytext=(x0, y_arr),
                 arrowprops=dict(arrowstyle='->', color='#ff7f00', lw=1.7))

# ⑤ 交点 C 垂直截止线与剥蚀厚度标注
ax2.axhspan(z_D_calc, Z_UNC_UNK, color='#2ca25f', alpha=0.16)
ax2.axhline(Z_UNC_UNK, color='k', ls='-.', lw=1.4)
ax2.axhline(z_D_calc, color='#006d2c', ls=':', lw=1.4)
ax2.plot([ddt_C, ddt_C], [Z_UNC_UNK, z_D_calc - 50], color='#2b5c8f', ls='--', lw=2.0, label='⑤ 交点 C 垂线（确定延伸长度）')

ax2.scatter([ddt_C, ddt_C], [Z_UNC_UNK, z_D_calc], c=['#2b5c8f', '#ff0000'], s=60, zorder=15, edgecolor='k', lw=1.1)
ax2.text(ddt_C * 1.04, Z_UNC_UNK + 45, '交点 C', fontsize=8.8, fontweight='bold', color='#2b5c8f')
ax2.text(ddt_C * 0.96, z_D_calc - 22, '延伸终点 D', fontsize=8.8, fontweight='bold', color='#b30000', ha='right')

ax2.annotate('', xy=(ddt_C * 1.05, z_D_calc), xytext=(ddt_C * 1.05, Z_UNC_UNK),
             arrowprops=dict(arrowstyle='<->', color='#006d2c', lw=2.5))
ax2.text(ddt_C * 1.11, (Z_UNC_UNK + z_D_calc)/2, f'剥蚀量 ΔH = +{dh_unk_calc:.0f} m',
         color='#00441b', fontsize=9.2, fontweight='bold', va='center',
         bbox=dict(boxstyle='round,pad=0.22', fc='#e5f5e0', ec='#2ca25f', lw=1.1))

format_semilog_x(ax2, 3.0, 38.0)
ax2.set_ylim(depth_limit[1], depth_limit[0])
ax2.set_yticklabels([])
ax2.set_title("(b) 目标井：半对数平行直线延伸至 C 垂线定 ΔH", fontsize=10.8, fontweight='bold', color='#006d2c', pad=8)
ax2.grid(True, ls='--', alpha=0.3)
ax2.legend(loc='lower right', fontsize=7.4, framealpha=0.92)

plt.subplots_adjust(left=0.05, right=0.99, top=0.91, bottom=0.11)
st.pyplot(fig)
