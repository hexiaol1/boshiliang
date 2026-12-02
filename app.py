import os
import io
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import ScalarFormatter, FixedLocator
from scipy.optimize import brentq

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

@st.cache_data
def generate_sample_data():
    """
    严格按照截距公式生成物理自洽的演示数据：
    ln(Δt - Δt_ma) + C * z = b
    - 统一压实斜率 C = 0.00075 m⁻¹
    - 泥岩骨架 Δt_ma,sh = 55.0 μs/ft, 安山岩等效骨架 Δt_ma,an = 46.1 μs/ft
    - 标准井：Z_unc = 1500 m, 已知剥蚀量 H_std = 450 m
    - 目标井：Z_unc = 1850 m, 真实剥蚀量 H_unk = 150 m
    """
    np.random.seed(42)
    C_true = 0.00075
    dt_ma_sh = 55.0
    dt_ma_an = 46.1

    # 1. 标准井 (Z_UNC = 1500m, H_std = 450m, 正常压实截距 b_std = 4.10)
    b_std = 4.10
    z_std_up = np.linspace(900, 1480, 45)
    z_std_dn = np.linspace(1520, 2900, 85)
    z_std_all = np.concatenate([z_std_up, z_std_dn])
    dt_std_sh = np.concatenate([
        dt_ma_sh + np.exp(b_std - C_true * z_std_up) + np.random.normal(0, 0.25, len(z_std_up)),
        np.full(len(z_std_dn), np.nan)
    ])
    dt_std_an = np.concatenate([
        np.full(len(z_std_up), np.nan),
        dt_ma_an + np.exp(b_std - C_true * (z_std_dn + 450.0)) + np.random.normal(0, 0.20, len(z_std_dn))
    ])
    df_std = pd.DataFrame({'Depth': z_std_all, 'DT_Shale': dt_std_sh, 'DT_Andesite': dt_std_an})

    # 2. 目标井 (Z_UNC = 1850m, H_unk = 150m, 上覆泥岩截距 b_u = 4.25, 下伏截距 b_l = b_u - C * 150)
    b_u_true = 4.25
    H_unk_true = 150.0
    z_unk_up = np.linspace(1350, 1830, 45)
    z_unk_dn = np.linspace(1870, 2600, 75)
    z_unk_all = np.concatenate([z_unk_up, z_unk_dn])
    dt_unk_sh = np.concatenate([
        dt_ma_sh + np.exp(b_u_true - C_true * z_unk_up) + np.random.normal(0, 0.25, len(z_unk_up)),
        np.full(len(z_unk_dn), np.nan)
    ])
    dt_unk_an = np.concatenate([
        np.full(len(z_unk_up), np.nan),
        dt_ma_an + np.exp(b_u_true - C_true * (z_unk_dn + H_unk_true)) + np.random.normal(0, 0.20, len(z_unk_dn))
    ])
    df_unk = pd.DataFrame({'Depth': z_unk_all, 'DT_Shale': dt_unk_sh, 'DT_Andesite': dt_unk_an})

    return df_std, df_unk

# =========================================================================
# 1. 初始化状态机 (Session State)
# =========================================================================
st.set_page_config(page_title="安山岩等效骨架标定与剥蚀量恢复系统", layout="wide")

for key in ['step1_done', 'step2_done', 'step3_done', 'step4_done']:
    if key not in st.session_state:
        st.session_state[key] = False

st.title("🌋 基于稳定溢流相安山岩替代泥岩的声波时差法剥蚀量恢复系统")
st.caption("对数截距解析法工作流：第一步载入数据 ➔ 第二步标准井求根标定 Δt_ma,an ➔ 第三步目标井截距差求取 H ➔ 第四步半对数平行直线成图")

# =========================================================================
# 侧边栏（左侧区域）：放置解析公式原理流程图 + 模板下载 + 状态重置
# =========================================================================
st.sidebar.header("🧭 解析公式与原理流程图")
st.sidebar.markdown("""
<div style="background-color:#f8f9fa; border:1px solid #d0d7de; border-radius:8px; padding:10px; font-size:12.5px; line-height:1.48;">
  <div style="background:#f2f0f7; border-left:4px solid #756bb1; padding:6px 8px; border-radius:4px; margin-bottom:6px;">
    <b style="color:#4a1486;">【一、物理等效替代基础】</b><br>
    • <b>席状熔岩流：</b>宏观均一，替代缺失泥岩<br>
    • <b>压实线性化：</b>ln(Δt - Δt<sub>ma</sub>) + C·z = b<br>
    • <b>等效骨架：</b>微裂缝/蚀变统一打包为 <b>Δt<sub>ma,an</sub></b>
  </div>

  <div style="text-align:center; color:#666; font-weight:bold; margin:2px 0;">⬇️ 阶段一：标准井求根标定（已知 H<sub>std</sub>）</div>
  <div style="background:#eef6fc; border-left:4px solid #2b5c8f; padding:6px 8px; border-radius:4px; margin-bottom:6px;">
    <b style="color:#1f4e78;">【二、单调方程唯一解标定】</b><br>
    1. 拟合区域压实斜率 <b>C</b> 与泥岩截距 <b>b<sub>u,std</sub></b><br>
    2. 求解 <b>f(Δt<sub>ma,an</sub>) = 0</b> 得唯一等效骨架：<br>
    <code style="font-size:11px;">(1/N)∑ln(Δt<sub>i</sub>-Δt<sub>ma,an</sub>)+C(z̄+H<sub>std</sub>)-b<sub>u,std</sub>=0</code>
  </div>

  <div style="text-align:center; color:#666; font-weight:bold; margin:2px 0;">⬇️ 阶段二：跨井迁移至目标井</div>
  <div style="background:#edf8e9; border-left:4px solid #2ca25f; padding:6px 8px; border-radius:4px;">
    <b style="color:#005a32;">【三、截距差与交点 C 垂线定 H】</b><br>
    ① 上覆泥岩截距：<b>b<sub>u</sub> = ln(Δt - Δt<sub>ma,sh</sub>) + C·z<sub>u</sub></b><br>
    ② 下伏安山岩截距：<b>b<sub>l</sub> = ln(Δt - Δt<sub>ma,an</sub>) + C·z<sub>l</sub></b><br>
    ③ 剥蚀厚度解析解：<b>H = (b<sub>u</sub> - b<sub>l</sub>) / C</b><br>
    ④ 几何等价：归位线上延至 C 垂线 D 点
  </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.header("📥 标准数据模板")
df_std_demo, df_unk_demo = generate_sample_data()
st.sidebar.download_button(
    "下载标准井数据模板 (CSV)",
    data=df_std_demo.to_csv(index=False).encode('utf-8-sig'),
    file_name="standard_well_template.csv", mime="text/csv",
    use_container_width=True
)
st.sidebar.download_button(
    "下载目标井数据模板 (CSV)",
    data=df_unk_demo.to_csv(index=False).encode('utf-8-sig'),
    file_name="target_well_template.csv", mime="text/csv",
    use_container_width=True
)

st.sidebar.markdown("---")
st.sidebar.header("🔄 流程状态控制")
if st.sidebar.button("重置全部步骤状态", use_container_width=True):
    for key in ['step1_done', 'step2_done', 'step3_done', 'step4_done', 'df_std', 'df_unk', 'calib_res', 'target_res']:
        if key in st.session_state:
            del st.session_state[key]
    st.rerun()

# =========================================================================
# 第一步：测井数据载入与确认
# =========================================================================
st.header("📁 第一步：测井数据载入与校验")
data_mode = st.radio("选择数据来源", ["使用系统内置演示数据", "上传自定义测井数据 (CSV/Excel)"], horizontal=True)

if data_mode == "使用系统内置演示数据":
    df_std_candidate, df_unk_candidate = df_std_demo, df_unk_demo
else:
    c_up1, c_up2 = st.columns(2)
    with c_up1:
        up_std = st.file_uploader("上传标准井数据 (含 Depth, DT_Shale, DT_Andesite)", type=["csv", "xlsx"])
    with c_up2:
        up_unk = st.file_uploader("上传目标井数据 (含 Depth, DT_Shale, DT_Andesite)", type=["csv", "xlsx"])
    df_std_candidate = (pd.read_csv(up_std) if up_std.name.endswith('.csv') else pd.read_excel(up_std)) if up_std else None
    df_unk_candidate = (pd.read_csv(up_unk) if up_unk.name.endswith('.csv') else pd.read_excel(up_unk)) if up_unk else None

if st.button("🚀 1. 确认并载入测井数据", type="primary"):
    if df_std_candidate is None or df_unk_candidate is None:
        st.error("❌ 请先完整上传标准井和目标井的数据文件！")
    else:
        required_cols = {'Depth', 'DT_Shale', 'DT_Andesite'}
        if not required_cols.issubset(df_std_candidate.columns) or not required_cols.issubset(df_unk_candidate.columns):
            st.error("❌ 数据表必须包含 `Depth`、`DT_Shale`、`DT_Andesite` 三列！请下载左侧模板核对。")
        else:
            st.session_state['df_std'] = df_std_candidate
            st.session_state['df_unk'] = df_unk_candidate
            st.session_state['step1_done'] = True
            st.session_state['step2_done'] = False
            st.session_state['step3_done'] = False
            st.session_state['step4_done'] = False
            st.success("✅ 第一步完成：标准井与目标井数据已成功载入！")

if st.session_state['step1_done']:
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.caption(f"标准井数据预览（共 {len(st.session_state['df_std'])} 行）")
        st.dataframe(st.session_state['df_std'].head(4), use_container_width=True)
    with col_p2:
        st.caption(f"目标井数据预览（共 {len(st.session_state['df_unk'])} 行）")
        st.dataframe(st.session_state['df_unk'].head(4), use_container_width=True)

# =========================================================================
# 第二步：标准井建立与等效骨架参数反算（基于 f(Δt_ma,an) = 0 精确求根）
# =========================================================================
st.markdown("---")
st.header("🎯 第二步：标准井建立与等效骨架参数标定")

if not st.session_state['step1_done']:
    st.info("⏳ 请先点击上方的 **「🚀 1. 确认并载入测井数据」** 按钮。")
else:
    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        Z_UNC_STD = st.number_input("标准井不整合面埋深 Z_unc,std (m)", value=1500.0, step=10.0)
    with col_s2:
        KNOWN_H_STD = st.number_input("标准井已知剥蚀量 H_std (m)", value=450.0, step=10.0)
    with col_s3:
        DT_MA_SH = st.number_input("泥岩骨架时差 Δt_ma,sh (μs/ft)", value=55.0, step=0.5)

    if st.button("🎯 2. 执行标准井方程求根与参数标定", type="primary"):
        df_std = st.session_state['df_std']
        z_std_all = df_std['Depth'].values
        dt_sh_std = df_std['DT_Shale'].values
        dt_an_std = df_std['DT_Andesite'].values

        sh_idx_std = (z_std_all < Z_UNC_STD) & (~np.isnan(dt_sh_std)) & (dt_sh_std > DT_MA_SH + 0.5)
        an_idx_std = (z_std_all > Z_UNC_STD) & (~np.isnan(dt_an_std))

        if np.sum(sh_idx_std) < 3 or np.sum(an_idx_std) < 5:
            st.error("❌ 标准井在剥蚀面之上的有效泥岩点（需 ≥3 个）或之下的有效安山岩点（需 ≥5 个）不足！")
        else:
            # (1) 由标准井上覆泥岩段线性回归求区域压实斜率 C 与截距 b_u,std
            # ln(Δt_u - Δt_ma,sh) = b_u,std - C * z_u
            z_u_std = z_std_all[sh_idx_std]
            y_u_std = np.log(dt_sh_std[sh_idx_std] - DT_MA_SH)
            slope_neg, b_u_std = np.polyfit(z_u_std, y_u_std, 1)
            C_est = -slope_neg  # 压实斜率 C (>0)

            # 严格按公式 b_u = mean(ln(Δt - Δt_ma,sh) + C * z_u) 复核截距
            b_u_std = np.mean(y_u_std + C_est * z_u_std)

            # (2) 构造目标函数 f(Δt_ma,an) = (1/N) * sum(ln(Δt_i - Δt_ma,an)) + C * (z_mean + H_std) - b_u_std = 0
            z_l_std = z_std_all[an_idx_std]
            dt_l_std = dt_an_std[an_idx_std]
            z_l_mean = np.mean(z_l_std)
            dt_l_min = np.min(dt_l_std)

            def f_obj(dt_ma_an):
                return np.mean(np.log(dt_l_std - dt_ma_an)) + C_est * (z_l_mean + KNOWN_H_STD) - b_u_std

            # 在 [10.0, dt_l_min - 0.05] 区间内使用 Brent 法求唯一精确根
            low_bound, high_bound = 10.0, dt_l_min - 0.05
            if f_obj(low_bound) * f_obj(high_bound) > 0:
                st.error(f"❌ 在合理区间 [{low_bound:.1f}, {high_bound:.1f}] 内未找到 f(Δt_ma,an)=0 的实根，请检查 H_std 或泥岩骨架设置！")
            else:
                dt_ma_an_est = brentq(f_obj, low_bound, high_bound, xtol=1e-8)
                b_l_std = np.mean(np.log(dt_l_std - dt_ma_an_est) + C_est * z_l_std)

                st.session_state['calib_res'] = {
                    'Z_UNC_STD': Z_UNC_STD,
                    'KNOWN_H_STD': KNOWN_H_STD,
                    'DT_MA_SH': DT_MA_SH,
                    'C_est': C_est,
                    'b_u_std': b_u_std,
                    'b_l_std': b_l_std,
                    'dt_ma_an_est': dt_ma_an_est
                }
                st.session_state['step2_done'] = True
                st.session_state['step3_done'] = False
                st.session_state['step4_done'] = False
                st.success("✅ 第二步完成：标准井方程 f(Δt_ma,an) = 0 求解成功！")

if st.session_state['step2_done']:
    cal = st.session_state['calib_res']
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("反算安山岩等效骨架 Δt_ma,an", f"{cal['dt_ma_an_est']:.2f} μs/ft")
    m2.metric("标定压实斜率 C", f"{cal['C_est']:.6f} m⁻¹")
    m3.metric("标准井上覆泥岩截距 b_u,std", f"{cal['b_u_std']:.4f}")
    m4.metric("标准井下伏安山岩截距 b_l,std", f"{cal['b_l_std']:.4f}")

# =========================================================================
# 第三步：目标井应用与剥蚀厚度求取（基于 H = (b_u - b_l) / C）
# =========================================================================
st.markdown("---")
st.header("🧭 第三步：目标井应用与剥蚀厚度求取")

if not st.session_state['step2_done']:
    st.info("⏳ 请先点击第二步中的 **「🎯 2. 执行标准井方程求根与参数标定」** 按钮。")
else:
    Z_UNC_UNK = st.number_input("目标井不整合面埋深 Z_unc (m)", value=1850.0, step=10.0)

    if st.button("🧭 3. 计算目标井截距差与剥蚀厚度 H", type="primary"):
        df_unk = st.session_state['df_unk']
        cal = st.session_state['calib_res']
        C_est = cal['C_est']
        DT_MA_SH = cal['DT_MA_SH']
        dt_ma_an_est = cal['dt_ma_an_est']

        z_unk_all = df_unk['Depth'].values
        dt_sh_unk = df_unk['DT_Shale'].values
        dt_an_unk = df_unk['DT_Andesite'].values

        sh_idx_unk = (z_unk_all < Z_UNC_UNK) & (~np.isnan(dt_sh_unk)) & (dt_sh_unk > DT_MA_SH + 0.5)
        an_idx_unk = (z_unk_all > Z_UNC_UNK) & (~np.isnan(dt_an_unk)) & (dt_an_unk > dt_ma_an_est + 0.5)

        if np.sum(sh_idx_unk) < 3 or np.sum(an_idx_unk) < 5:
            st.error("❌ 目标井在剥蚀面之上的有效泥岩点（需 ≥3 个）或之下的有效安山岩点（需 ≥5 个）不足！")
        else:
            # 1. 上覆泥岩截距 b_u = mean(ln(Δt - Δt_ma,sh) + C * z_u)
            z_u_unk = z_unk_all[sh_idx_unk]
            dt_u_unk = dt_sh_unk[sh_idx_unk]
            b_u_unk = np.mean(np.log(dt_u_unk - DT_MA_SH) + C_est * z_u_unk)

            # 2. 下伏安山岩截距 b_l = mean(ln(Δt - Δt_ma,an) + C * z_l)
            z_l_unk = z_unk_all[an_idx_unk]
            dt_l_unk = dt_an_unk[an_idx_unk]
            b_l_unk = np.mean(np.log(dt_l_unk - dt_ma_an_est) + C_est * z_l_unk)

            # 3. 剥蚀厚度解析解 H = (b_u - b_l) / C
            H_unk_calc = max(0.0, (b_u_unk - b_l_unk) / C_est)

            # 几何交点 C 处的孔隙声波时差与延伸终点 D 深度
            ddt_C = np.exp(b_u_unk - C_est * Z_UNC_UNK)
            z_D_calc = Z_UNC_UNK - H_unk_calc

            st.session_state['target_res'] = {
                'Z_UNC_UNK': Z_UNC_UNK,
                'b_u_unk': b_u_unk,
                'b_l_unk': b_l_unk,
                'H_unk_calc': H_unk_calc,
                'ddt_C': ddt_C,
                'z_D_calc': z_D_calc
            }
            st.session_state['step3_done'] = True
            st.session_state['step4_done'] = False
            st.success("✅ 第三步完成：目标井剥蚀厚度 H = (b_u - b_l) / C 计算成功！")

if st.session_state['step3_done']:
    res = st.session_state['target_res']
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("目标井上覆泥岩截距 b_u", f"{res['b_u_unk']:.4f}")
    r2.metric("目标井下伏安山岩截距 b_l", f"{res['b_l_unk']:.4f}")
    r3.metric("延伸截止点 D 深度", f"{res['z_D_calc']:.1f} m")
    r4.markdown(
        f"<div style='background-color:#edf8e9; padding: 10px; border-radius: 6px; border-left: 5px solid #2ca25f'>"
        f"<span style='color:#006d2c; font-weight:bold;'>🎯 恢复剥蚀厚度 H = (b_u - b_l)/C</span><br>"
        f"<span style='font-size: 24px; font-weight:bold; color:#00441b;'>+{res['H_unk_calc']:.1f} m</span>"
        f"</div>", unsafe_allow_html=True
    )

# =========================================================================
# 第四步：生成半对数平行直线对比图与结果导出
# =========================================================================
st.markdown("---")
st.header("📊 第四步：半对数平行直线对比图生成与导出")

if not st.session_state['step3_done']:
    st.info("⏳ 请先点击第三步中的 **「🧭 3. 计算目标井截距差与剥蚀厚度 H」** 按钮。")
else:
    df_std = st.session_state['df_std']
    df_unk = st.session_state['df_unk']
    cal = st.session_state['calib_res']
    res = st.session_state['target_res']

    z_min_auto = int(min(np.min(df_std['Depth']), np.min(df_unk['Depth']), res['z_D_calc']) - 60)
    z_max_auto = int(max(np.max(df_std['Depth']), np.max(df_unk['Depth'])) + 60)
    depth_limit = st.slider("调节纵轴深度显示范围 (m)", z_min_auto, z_max_auto, (z_min_auto, z_max_auto))

    if st.button("📊 4. 生成半对数平行直线对比图", type="primary"):
        st.session_state['step4_done'] = True

    if st.session_state['step4_done']:
        Z_UNC_STD = cal['Z_UNC_STD']
        KNOWN_H_STD = cal['KNOWN_H_STD']
        DT_MA_SH = cal['DT_MA_SH']
        C_est = cal['C_est']
        b_u_std = cal['b_u_std']
        b_l_std = cal['b_l_std']
        dt_ma_an_est = cal['dt_ma_an_est']

        Z_UNC_UNK = res['Z_UNC_UNK']
        b_u_unk = res['b_u_unk']
        b_l_unk = res['b_l_unk']
        H_unk_calc = res['H_unk_calc']
        ddt_C = res['ddt_C']
        z_D_calc = res['z_D_calc']

        z_std_all = df_std['Depth'].values
        dt_sh_std = df_std['DT_Shale'].values
        dt_an_std = df_std['DT_Andesite'].values
        sh_idx_std = (z_std_all < Z_UNC_STD) & (~np.isnan(dt_sh_std)) & (dt_sh_std > DT_MA_SH + 0.5)
        an_idx_std = (z_std_all > Z_UNC_STD) & (~np.isnan(dt_an_std)) & (dt_an_std > dt_ma_an_est + 0.5)

        z_unk_all = df_unk['Depth'].values
        dt_sh_unk = df_unk['DT_Shale'].values
        dt_an_unk = df_unk['DT_Andesite'].values
        sh_idx_unk = (z_unk_all < Z_UNC_UNK) & (~np.isnan(dt_sh_unk)) & (dt_sh_unk > DT_MA_SH + 0.5)
        an_idx_unk = (z_unk_all > Z_UNC_UNK) & (~np.isnan(dt_an_unk)) & (dt_an_unk > dt_ma_an_est + 0.5)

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
                ax.text(0.5, (z_top_band + z_unc)/2, f'H={H_unk_calc:.0f}m', ha='center', va='center',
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

        # 左图：标准井标定图
        ax1_lith = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[0, 1])
        draw_lith_col(ax1_lith, Z_UNC_STD, "标准井岩性")
        ax1_lith.set_ylabel("现今埋深 Depth (m)", fontsize=11, fontweight='bold')

        z_u_std_line = np.linspace(depth_limit[0], Z_UNC_STD, 80)
        z_d_std_line = np.linspace(Z_UNC_STD, depth_limit[1], 100)

        ax1.scatter(dt_sh_std[sh_idx_std] - DT_MA_SH, z_std_all[sh_idx_std], c='#2b5c8f', s=18, alpha=0.55, label='上覆泥岩孔隙时差')
        ax1.plot(np.exp(b_u_std - C_est * z_u_std_line), z_u_std_line, c='#2b5c8f', lw=2.3, label=f'上覆泥岩直线 (b_u={b_u_std:.2f})')

        ax1.scatter(dt_an_std[an_idx_std] - dt_ma_an_est, z_std_all[an_idx_std], c='#756bb1', s=20, alpha=0.65, label='下伏安山岩等效孔隙时差')
        ax1.plot(np.exp(b_l_std - C_est * z_d_std_line), z_d_std_line, c='#756bb1', lw=2.4,
                 label=f'标准井安山岩直线 (Δt_ma,an={dt_ma_an_est:.1f})')

        ax1.axhline(Z_UNC_STD, color='k', ls='-.', lw=1.3)
        ax1.text(13.5, Z_UNC_STD + 280,
                 f'已知剥蚀量 H_std = {KNOWN_H_STD:.0f} m\nf(Δt_ma,an)=0 求解得：\nΔt_ma,an = {dt_ma_an_est:.2f} μs/ft',
                 ha='center', fontsize=8.3, fontweight='bold', color='#4a1486',
                 bbox=dict(boxstyle='round,pad=0.28', fc='#f2f0f7', ec='#756bb1'))

        format_semilog_x(ax1, 3.0, 38.0)
        ax1.set_ylim(depth_limit[1], depth_limit[0])
        ax1.set_title(f"(a) 标准井：已知 H_std={KNOWN_H_STD:.0f}m 求根标定 Δt_ma,an", fontsize=10.8, fontweight='bold', color='#4a1486', pad=8)
        ax1.grid(True, ls='--', alpha=0.3)
        ax1.legend(loc='lower right', fontsize=7.5, framealpha=0.92)

        ax_mid = fig.add_subplot(gs[0, 2])
        ax_mid.axis('off')

        # 右图：目标井应用与剥蚀量求取
        ax2_lith = fig.add_subplot(gs[0, 3])
        ax2 = fig.add_subplot(gs[0, 4])
        draw_lith_col(ax2_lith, Z_UNC_UNK, "目标井恢复", show_dh=True, z_top_band=z_D_calc)

        z_u_unk_line = np.linspace(depth_limit[0], Z_UNC_UNK, 80)
        z_d_unk_line = np.linspace(Z_UNC_UNK, depth_limit[1], 100)
        z_ext_unk_line = np.linspace(z_D_calc, Z_UNC_UNK, 60)

        # ① 上覆泥岩直线（截距 b_u）
        ax2.scatter(dt_sh_unk[sh_idx_unk] - DT_MA_SH, z_unk_all[sh_idx_unk], c='#2b5c8f', s=18, alpha=0.55)
        ax2.plot(np.exp(b_u_unk - C_est * z_u_unk_line), z_u_unk_line,
                 c='#2b5c8f', lw=2.5, label=f'① 上覆泥岩直线 (b_u={b_u_unk:.2f})')

        # ② 下伏安山岩原始拟合直线（截距 b_l）
        ax2.scatter(dt_an_unk[an_idx_unk] - dt_ma_an_est, z_unk_all[an_idx_unk], c='#756bb1', s=20, alpha=0.65)
        ax2.plot(np.exp(b_l_unk - C_est * z_d_unk_line), z_d_unk_line,
                 c='#756bb1', lw=2.3, label=f'② 下伏安山岩直线 (b_l={b_l_unk:.2f})')

        # ③ 归位直线向上平行延伸（从 z_D_calc 延伸至 Z_UNC_UNK，在 Z_UNC_UNK 处恰好等于 ddt_C）
        # 归位直线方程：ln(Δt - Δt_ma) = b_u_unk - C * (z + H_unk_calc) = b_l_unk - C * z
        # 在剥蚀面以上将下伏安山岩线按 b_u 基准平行延伸：np.exp(b_u_unk - C * (z + H_unk_calc)) 的向上恢复段为 np.exp(b_u_unk - C * z)
        # 几何示意：将下伏安山岩直线在剥蚀面以下段（红实线）与向上外推至 C 垂线（红虚线）展示
        # 为了直观呈现“靠拢泥岩并向上延伸至交点 C 垂线”，将归位线对齐至交点 C 垂线轨迹：
        shift_factor = ddt_C / np.exp(b_l_unk - C_est * z_D_calc)
        ax2.plot(np.exp(b_l_unk - C_est * z_d_unk_line) * shift_factor, z_d_unk_line,
                 c='#e31a1c', lw=2.5, label='③ 下伏线向泥岩靠拢归位线')
        ax2.plot(np.exp(b_l_unk - C_est * z_ext_unk_line) * shift_factor, z_ext_unk_line,
                 c='#e31a1c', ls='--', lw=2.4, label='④ 归位线向上延伸（止于 C 垂线）')

        for y_arr in np.linspace(Z_UNC_UNK + 140, depth_limit[1] - 120, 3):
            x0 = np.exp(b_l_unk - C_est * y_arr)
            x1 = x0 * shift_factor
            if abs(x1 - x0) > 0.3:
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
        ax2.text(ddt_C * 1.11, (Z_UNC_UNK + z_D_calc)/2, f'剥蚀量 H = +{H_unk_calc:.0f} m\n(H = (b_u - b_l) / C)',
                 color='#00441b', fontsize=9.0, fontweight='bold', va='center',
                 bbox=dict(boxstyle='round,pad=0.22', fc='#e5f5e0', ec='#2ca25f', lw=1.1))

        format_semilog_x(ax2, 3.0, 38.0)
        ax2.set_ylim(depth_limit[1], depth_limit[0])
        ax2.set_yticklabels([])
        ax2.set_title("(b) 目标井：截距差 H=(b_u-b_l)/C 与交点 C 垂线定剥蚀量", fontsize=10.8, fontweight='bold', color='#006d2c', pad=8)
        ax2.grid(True, ls='--', alpha=0.3)
        ax2.legend(loc='lower right', fontsize=7.4, framealpha=0.92)

        plt.subplots_adjust(left=0.05, right=0.99, top=0.91, bottom=0.11)
        st.pyplot(fig)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=300, bbox_inches='tight')
        st.download_button(
            label="💾 下载高清对比图 (300 DPI PNG)",
            data=buf.getvalue(),
            file_name=f"erosion_restoration_H_{H_unk_calc:.0f}m.png",
            mime="image/png"
        )
