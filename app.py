import os
import re
import json
import uuid
import tempfile
from copy import deepcopy

import pandas as pd
import streamlit as st
import streamlit_antd_components as sac


# =========================
# 1. 基础配置
# =========================
PROJECTS_DIR = "projects"
os.makedirs(PROJECTS_DIR, exist_ok=True)

SYSTEM_LABELS = {
    "base": "校区概况",
    "building": "建筑信息",
    "light": "照明系统",
    "water": "给排水系统",
}

SYSTEM_COLUMNS = {
    "base": ["区域", "功能", "面积(m²)", "备注"],
    "building": ["建筑名称", "建筑功能", "建筑面积(m²)", "层数", "备注"],
    "light": ["区域", "灯具类型", "功率(W)", "数量", "控制方式", "备注"],
    "water": ["区域", "设备名称", "流量", "数量", "备注"],
}

DEFAULT_COLUMNS = ["区域/设备", "详细参数", "数量", "备注"]


# =========================
# 2. 工具函数
# =========================
def safe_filename(name: str) -> str:
    name = str(name).strip()
    name = re.sub(r'[\\/*?:"<>|]', "_", name)
    return name


def project_path(project_key: str) -> str:
    return os.path.join(PROJECTS_DIR, f"{project_key}.json")


def atomic_write_json(path: str, data: dict):
    dir_name = os.path.dirname(path)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        delete=False,
        dir=dir_name,
        suffix=".tmp"
    ) as tmp:
        json.dump(data, tmp, indent=4, ensure_ascii=False)
        tmp_path = tmp.name
    os.replace(tmp_path, path)


def make_new_project(display_name: str) -> dict:
    default_id = str(uuid.uuid4())[:8]
    return {
        "schema_version": 2,
        "school_info": {
            "名称": display_name,
            "地址": "",
            "联系人": "",
            "备注": ""
        },
        "campuses": {
            default_id: "本部校区"
        },
        "systems_data": {},
        "archived_systems_data": {}
    }


def normalize_project(data: dict, fallback_name: str) -> dict:
    if not isinstance(data, dict):
        data = {}

    data.setdefault("schema_version", 2)

    if not isinstance(data.get("school_info"), dict):
        data["school_info"] = {}
    data["school_info"].setdefault("名称", fallback_name)
    data["school_info"].setdefault("地址", "")
    data["school_info"].setdefault("联系人", "")
    data["school_info"].setdefault("备注", "")

    campuses = data.get("campuses")
    if campuses is None:
        default_id = str(uuid.uuid4())[:8]
        data["campuses"] = {default_id: "本部校区"}
    elif isinstance(campuses, list):
        new_campuses = {}
        for cp_name in campuses:
            new_campuses[str(uuid.uuid4())[:8]] = str(cp_name)
        data["campuses"] = new_campuses
    elif not isinstance(campuses, dict):
        data["campuses"] = {}

    if not data["campuses"]:
        default_id = str(uuid.uuid4())[:8]
        data["campuses"] = {default_id: "本部校区"}

    if not isinstance(data.get("systems_data"), dict):
        data["systems_data"] = {}

    if not isinstance(data.get("archived_systems_data"), dict):
        data["archived_systems_data"] = {}

    return data


def load_project(project_key: str) -> dict:
    path = project_path(project_key)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return normalize_project(raw, project_key)
    return make_new_project(project_key)


def save_project(project_key: str, data: dict):
    atomic_write_json(project_path(project_key), data)


def list_projects():
    return sorted(
        [f[:-5] for f in os.listdir(PROJECTS_DIR) if f.endswith(".json")]
    )


def make_data_key(cp_id: str, sys_type: str) -> str:
    return f"{cp_id}_{sys_type}"


def clean_records(df: pd.DataFrame):
    if df is None or df.empty:
        return []

    cleaned = df.copy().fillna("")

    cleaned = cleaned[
        ~cleaned.apply(lambda row: all(str(v).strip() == "" for v in row), axis=1)
    ]

    return cleaned.to_dict("records")


def align_df_columns(df: pd.DataFrame, target_columns: list) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=target_columns)

    for col in target_columns:
        if col not in df.columns:
            df[col] = ""

    ordered = target_columns + [c for c in df.columns if c not in target_columns]
    return df[ordered]


# =========================
# 3. Tree 构建：方案 B
#    用 return_index=True
#    自己维护 index -> route
# =========================
def build_tree_and_routes(db: dict):
    """
    返回:
      tree_items: sac.tree 需要的树结构
      route_map: {index: route}

    route:
      ("school", "info")
      (cp_id, "base")
      (cp_id, "building")
      (cp_id, "light")
      (cp_id, "water")
      None   # 父节点，不对应具体页面
    """
    tree_items = []
    route_list = []

    # 0. 学校基本信息
    tree_items.append(sac.TreeItem("学校基本信息", icon="bank"))
    route_list.append(("school", "info"))

    # 1. 每个校区：父节点先占一个 index，再放 children
    for cp_id, cp_name in db["campuses"].items():
        children = [
            sac.TreeItem("校区概况", icon="card-list"),
            sac.TreeItem("建筑信息", icon="house"),
            sac.TreeItem("照明系统", icon="lightbulb"),
            sac.TreeItem("给排水系统", icon="droplet"),
        ]

        tree_items.append(
            sac.TreeItem(cp_name, icon="buildings", children=children)
        )

        # 注意：这里的顺序必须和树的显示顺序一致
        route_list.append(None)                  # 父节点 cp_name
        route_list.append((cp_id, "base"))      # 子节点 1
        route_list.append((cp_id, "building"))  # 子节点 2
        route_list.append((cp_id, "light"))     # 子节点 3
        route_list.append((cp_id, "water"))     # 子节点 4

    route_map = {idx: route for idx, route in enumerate(route_list)}
    return tree_items, route_map


# =========================
# 4. 页面函数
# =========================
def render_school_page(project_key: str, db: dict):
    st.header(f"🏫 {db['school_info'].get('名称', project_key)} - 学校基本信息")

    st.subheader("学校信息")
    col1, col2 = st.columns(2)

    with col1:
        school_name = st.text_input("学校名称", value=db["school_info"].get("名称", ""))
        school_addr = st.text_input("学校地址", value=db["school_info"].get("地址", ""))

    with col2:
        school_contact = st.text_input("联系人", value=db["school_info"].get("联系人", ""))
        school_note = st.text_area("备注", value=db["school_info"].get("备注", ""), height=100)

    if st.button("💾 保存学校基本信息", key="save_school_info"):
        latest_db = load_project(project_key)
        latest_db["school_info"]["名称"] = school_name.strip() or project_key
        latest_db["school_info"]["地址"] = school_addr.strip()
        latest_db["school_info"]["联系人"] = school_contact.strip()
        latest_db["school_info"]["备注"] = school_note.strip()

        save_project(project_key, latest_db)
        st.session_state.db = latest_db
        st.success("学校基本信息已保存。")
        st.rerun()

    st.divider()

    st.subheader("🏢 校区清单管理")
    st.caption("可新增、改名、删除校区。删除校区时，其系统数据会自动归档。")

    cp_data = [{"ID": k, "校区名称": v} for k, v in db["campuses"].items()]
    cp_df = pd.DataFrame(cp_data)

    edited_df = st.data_editor(
        cp_df,
        num_rows="dynamic",
        use_container_width=True,
        key="campus_editor",
        column_config={
            "ID": st.column_config.TextColumn("系统ID（自动生成）", disabled=True),
            "校区名称": st.column_config.TextColumn("校区名称"),
        }
    )

    if st.button("💾 保存校区结构", key="save_campus_structure"):
        new_campuses = {}

        for _, row in edited_df.iterrows():
            row_id = "" if pd.isna(row.get("ID")) else str(row.get("ID")).strip()
            row_name = "" if pd.isna(row.get("校区名称")) else str(row.get("校区名称")).strip()

            if not row_id and not row_name:
                continue

            if not row_id:
                row_id = str(uuid.uuid4())[:8]
            if not row_name:
                row_name = "未命名校区"

            new_campuses[row_id] = row_name

        if not new_campuses:
            st.error("至少保留一个校区。")
            return

        latest_db = load_project(project_key)

        old_ids = set(latest_db["campuses"].keys())
        new_ids = set(new_campuses.keys())
        deleted_ids = old_ids - new_ids

        for key in list(latest_db["systems_data"].keys()):
            cp_id = key.split("_", 1)[0]
            if cp_id in deleted_ids:
                latest_db["archived_systems_data"][key] = deepcopy(latest_db["systems_data"][key])
                del latest_db["systems_data"][key]

        latest_db["campuses"] = new_campuses

        save_project(project_key, latest_db)
        st.session_state.db = latest_db

        # 校区结构变化后，树索引可能变化，重置为学校基本信息
        st.session_state[f"tree_idx_{project_key}"] = 0

        st.success("校区结构已更新。被删除校区的数据已自动归档。")
        st.rerun()


    
def render_system_page(project_key: str, db: dict, cp_id: str, sys_type: str):
    cp_name = db["campuses"].get(cp_id, "未知校区")
    sys_label = SYSTEM_LABELS.get(sys_type, sys_type)

    st.header(f"📍 {cp_name} · {sys_label}")

    data_key = make_data_key(cp_id, sys_type)
    current_data = db["systems_data"].get(data_key, [])

    df = pd.DataFrame(current_data)
    target_columns = SYSTEM_COLUMNS.get(sys_type, DEFAULT_COLUMNS)
    df = align_df_columns(df, target_columns)

    # 在 render_system_page 中修改
    def on_data_change():
        st.session_state.has_unsaved_changes = True
        
    ed_df = st.data_editor(
        df,
        num_rows="dynamic",
        use_container_width=True,
        key=f"ed_{data_key}",
        on_change=on_data_change  # 绑定回调
    )
    
    # 在页面顶部或底部显示提醒
    if st.session_state.get("has_unsaved_changes"):
        st.warning("⚠️ 检测到未保存的更改，请点击下方保存按钮。")

    if st.button(f"💾 保存 {cp_name} 的 {sys_label}", key=f"save_{data_key}"):
        latest_db = load_project(project_key)

        if cp_id not in latest_db["campuses"]:
            st.error("该校区已不存在，无法保存。请刷新后重试。")
            return

        latest_db["systems_data"][data_key] = clean_records(ed_df)

        save_project(project_key, latest_db)
        st.session_state.db = latest_db
        
        st.session_state.has_unsaved_changes = False  # 清除警告
        
        # 使用 st.toast 提供轻量级反馈
        st.toast(f"✅ {cp_name} - {sys_label} 已成功保存！", icon='💾')
        
        st.rerun() # 必须 rerun 以应用新的 key 和隐藏警告


# =========================
# 5. 主界面
# =========================
st.set_page_config(page_title="能源审计系统-专业版", layout="wide")

with st.sidebar:
    st.title("📂 项目中心")

    project_list = list_projects()
    selected_project = st.selectbox("选择审计项目", project_list) if project_list else None

    if st.button("🆕 新建学校项目"):
        st.session_state.show_new = True

    if st.session_state.get("show_new"):
        raw_name = st.text_input("学校名称", key="new_project_name")
        if st.button("确定创建", key="confirm_create_project"):
            display_name = str(raw_name).strip()
            if not display_name:
                st.error("学校名称不能为空。")
            else:
                project_key = safe_filename(display_name)
                if not project_key:
                    st.error("学校名称不合法。")
                elif os.path.exists(project_path(project_key)):
                    st.warning("该项目已存在。")
                else:
                    new_db = make_new_project(display_name)
                    save_project(project_key, new_db)
                    st.session_state.show_new = False
                    st.success("项目已创建。")
                    st.rerun()

    st.divider()

    nav_idx = None

    if selected_project:
        if "db" not in st.session_state or st.session_state.get("cur_p") != selected_project:
            st.session_state.db = load_project(selected_project)
            st.session_state.cur_p = selected_project

            # 切换项目时，默认定位到“学校基本信息”
            st.session_state[f"tree_idx_{selected_project}"] = 0

        db = st.session_state.db
        tree_items, route_map = build_tree_and_routes(db)

        st.session_state[f"route_map_{selected_project}"] = route_map

        default_idx = st.session_state.get(f"tree_idx_{selected_project}", 0)

        nav_idx = sac.tree(
            items=tree_items,
            open_all=True,
            index=default_idx,
            return_index=True,
            key=f"main_tree_{selected_project}"
        )

        if nav_idx is not None:
            st.session_state[f"tree_idx_{selected_project}"] = nav_idx


# =========================
# 6. 路由
# =========================
if not selected_project:
    st.info("请先创建或选择一个项目。")
else:
    db = st.session_state.db
    route_map = st.session_state.get(f"route_map_{selected_project}", {})
    target = route_map.get(nav_idx)

    if target == ("school", "info"):
        render_school_page(selected_project, db)

    elif isinstance(target, tuple) and len(target) == 2:
        cp_id, sys_type = target
        render_system_page(selected_project, db, cp_id, sys_type)

    elif target is None and nav_idx is not None:
        st.info("这是校区分组节点，请点击下面的具体页面。")

    else:
        render_school_page(selected_project, db)
