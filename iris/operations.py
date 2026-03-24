"""预定义操作集合注册与管理。

使用注册表模式统一管理所有可执行操作（智能家居 / 智能座舱），
支持别名解析、参数模板、Prompt 描述自动生成。

Author: Jiangsheng Yu
License: MIT
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class OperationDef:
    """单个操作的定义。"""

    name: str
    description: str = ""
    param_names: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)


class OperationRegistry:
    """管理所有预定义操作的注册表。"""

    def __init__(self) -> None:
        self._ops: dict[str, OperationDef] = {}
        self._alias_map: dict[str, str] = {}

    # ---------- 注册 ----------
    def register(self, op: OperationDef) -> None:
        self._ops[op.name] = op
        for alias in op.aliases:
            self._alias_map[alias] = op.name

    def register_many(self, ops: list[OperationDef]) -> None:
        for op in ops:
            self.register(op)

    # ---------- 查询 ----------
    def resolve(self, name: str) -> str | None:
        """通过操作名或别名解析为标准操作名。"""
        if name in self._ops:
            return name
        return self._alias_map.get(name)

    def get(self, name: str) -> OperationDef | None:
        canonical = self.resolve(name)
        if canonical is None:
            return None
        return self._ops.get(canonical)

    @property
    def action_names(self) -> list[str]:
        return list(self._ops.keys())

    @property
    def all_names_and_aliases(self) -> list[str]:
        return self.action_names + list(self._alias_map.keys())

    def to_prompt_description(self) -> str:
        """生成供 system prompt 使用的操作集合描述文本。"""
        lines: list[str] = []
        for op in self._ops.values():
            params_str = ", ".join(op.param_names) if op.param_names else "无"
            alias_str = ", ".join(op.aliases) if op.aliases else "无"
            lines.append(
                f"- {op.name}（参数: {params_str}）"
                f"{'  别名: ' + alias_str if op.aliases else ''}"
                f"{'  说明: ' + op.description if op.description else ''}"
            )
        return "\n".join(lines)


# ---- 默认操作集合（智能家居 + 媒体场景示例） ----

DEFAULT_OPERATIONS: list[OperationDef] = [
    OperationDef(
        name="打开空调",
        aliases=["开空调", "启动空调"],
    ),
    OperationDef(
        name="关闭空调",
        aliases=["关空调", "停止空调"],
    ),
    OperationDef(
        name="设置温度",
        param_names=["温度"],
        aliases=["调温度", "调到", "温度调到", "把温度调到"],
    ),
    OperationDef(
        name="设置空调模式",
        param_names=["模式"],
        aliases=["切换模式", "调模式"],
        description="模式可选值: 制冷, 制热, 送风, 除湿, 自动",
    ),
    OperationDef(
        name="打开灯",
        aliases=["开灯", "开灯光"],
    ),
    OperationDef(
        name="关闭灯",
        aliases=["关灯", "关灯光"],
    ),
    OperationDef(
        name="设置亮度",
        param_names=["亮度"],
        aliases=["调亮度"],
        description="亮度范围 0-100",
    ),
    OperationDef(
        name="设置灯光颜色",
        param_names=["颜色"],
        aliases=["调颜色", "换颜色"],
    ),
    OperationDef(
        name="播放音乐",
        param_names=["类型"],
        aliases=["放音乐", "放歌", "播放歌曲"],
        description="类型如: 轻音乐, 流行, 古典, 摇滚 等",
    ),
    OperationDef(
        name="暂停播放",
        aliases=["暂停音乐", "停止播放", "暂停"],
    ),
    OperationDef(
        name="设置音量",
        param_names=["音量"],
        aliases=["调音量", "调大音量", "调小音量"],
        description="音量范围 0-100",
    ),
    OperationDef(
        name="下一首",
        aliases=["切歌", "下一曲", "换一首"],
    ),
    OperationDef(
        name="打开窗帘",
        aliases=["开窗帘", "拉开窗帘"],
    ),
    OperationDef(
        name="关闭窗帘",
        aliases=["关窗帘", "拉上窗帘"],
    ),
    OperationDef(
        name="打开电视",
        aliases=["开电视"],
    ),
    OperationDef(
        name="关闭电视",
        aliases=["关电视"],
    ),
    OperationDef(
        name="切换频道",
        param_names=["频道"],
        aliases=["换台", "调台"],
    ),
    OperationDef(
        name="设置定时器",
        param_names=["时长", "单位"],
        aliases=["定时", "倒计时", "设个闹钟"],
        description="单位可选: 秒, 分钟, 小时",
    ),
    OperationDef(
        name="查询天气",
        param_names=["城市"],
        aliases=["天气怎么样", "看天气", "查天气"],
    ),
    OperationDef(
        name="查询时间",
        aliases=["现在几点", "报时"],
    ),
]


# ---- 智能座舱操作集合 ----

COCKPIT_OPERATIONS: list[OperationDef] = [
    # ══════════ 车窗控制 ══════════
    OperationDef(
        name="打开车窗",
        param_names=["位置", "幅度"],
        aliases=["开车窗", "降车窗", "降下车窗"],
        description="位置可选: 主驾, 副驾, 左后, 右后, 全部；幅度可选: 全开, 半开",
    ),
    OperationDef(
        name="关闭车窗",
        param_names=["位置"],
        aliases=["关车窗", "升车窗", "升起车窗"],
        description="位置可选: 主驾, 副驾, 左后, 右后, 全部",
    ),
    OperationDef(
        name="打开天窗",
        param_names=["幅度"],
        aliases=["开天窗"],
        description="幅度可选: 全开, 半开, 翘起",
    ),
    OperationDef(
        name="关闭天窗",
        aliases=["关天窗"],
    ),

    # ══════════ 空调与温控 ══════════
    OperationDef(
        name="打开空调",
        aliases=["开空调", "启动空调"],
    ),
    OperationDef(
        name="关闭空调",
        aliases=["关空调", "停止空调"],
    ),
    OperationDef(
        name="设置空调温度",
        param_names=["温度", "区域"],
        aliases=["调温度", "温度调到", "把温度调到"],
        description="温度范围 16-32°C；区域可选: 主驾, 副驾, 全车",
    ),
    OperationDef(
        name="设置空调模式",
        param_names=["模式"],
        aliases=["切换空调模式", "调模式"],
        description="模式可选: 制冷, 制热, 自动, 除湿, 送风",
    ),
    OperationDef(
        name="设置空调风量",
        param_names=["风量"],
        aliases=["调风量", "调大风", "调小风"],
        description="风量范围 1-7 或 自动",
    ),
    OperationDef(
        name="设置吹风方向",
        param_names=["方向"],
        aliases=["调出风口", "风向调到"],
        description="方向可选: 吹脸, 吹脚, 吹脸和脚, 吹挡风玻璃",
    ),
    OperationDef(
        name="打开前挡除雾",
        aliases=["前挡除雾", "前窗除雾", "前风挡除雾"],
    ),
    OperationDef(
        name="关闭前挡除雾",
        aliases=["关前挡除雾"],
    ),
    OperationDef(
        name="打开后挡除雾",
        aliases=["后挡除雾", "后窗除雾", "后风挡除雾"],
    ),
    OperationDef(
        name="关闭后挡除雾",
        aliases=["关后挡除雾"],
    ),

    # ══════════ 座椅控制 ══════════
    OperationDef(
        name="打开座椅加热",
        param_names=["位置", "档位"],
        aliases=["开座椅加热", "加热座椅"],
        description="位置可选: 主驾, 副驾；档位可选: 低, 中, 高",
    ),
    OperationDef(
        name="关闭座椅加热",
        param_names=["位置"],
        aliases=["关座椅加热"],
    ),
    OperationDef(
        name="打开座椅通风",
        param_names=["位置", "档位"],
        aliases=["开座椅通风", "通风座椅"],
        description="位置可选: 主驾, 副驾；档位可选: 低, 中, 高",
    ),
    OperationDef(
        name="关闭座椅通风",
        param_names=["位置"],
        aliases=["关座椅通风"],
    ),
    OperationDef(
        name="调节座椅",
        param_names=["位置", "方向"],
        aliases=["调座椅", "座椅往前", "座椅往后", "放倒座椅"],
        description="位置可选: 主驾, 副驾；方向可选: 前移, 后移, 靠背前倾, 靠背后仰, 升高, 降低",
    ),
    OperationDef(
        name="打开方向盘加热",
        aliases=["开方向盘加热", "加热方向盘"],
    ),
    OperationDef(
        name="关闭方向盘加热",
        aliases=["关方向盘加热"],
    ),

    # ══════════ 灯光控制 ══════════
    OperationDef(
        name="打开近光灯",
        aliases=["开近光灯", "开近光"],
    ),
    OperationDef(
        name="关闭近光灯",
        aliases=["关近光灯", "关近光"],
    ),
    OperationDef(
        name="打开远光灯",
        aliases=["开远光灯", "开远光"],
    ),
    OperationDef(
        name="关闭远光灯",
        aliases=["关远光灯", "关远光"],
    ),
    OperationDef(
        name="打开前雾灯",
        aliases=["开前雾灯"],
    ),
    OperationDef(
        name="关闭前雾灯",
        aliases=["关前雾灯"],
    ),
    OperationDef(
        name="打开后雾灯",
        aliases=["开后雾灯"],
    ),
    OperationDef(
        name="关闭后雾灯",
        aliases=["关后雾灯"],
    ),
    OperationDef(
        name="打开双闪",
        aliases=["开双闪", "打开危险警示灯", "打开双闪灯"],
    ),
    OperationDef(
        name="关闭双闪",
        aliases=["关双闪", "关闭危险警示灯"],
    ),
    OperationDef(
        name="打开示宽灯",
        aliases=["开示宽灯", "开小灯"],
    ),
    OperationDef(
        name="关闭示宽灯",
        aliases=["关示宽灯", "关小灯"],
    ),
    OperationDef(
        name="打开阅读灯",
        param_names=["位置"],
        aliases=["开阅读灯", "开车内灯"],
        description="位置可选: 主驾, 副驾, 后排, 全部",
    ),
    OperationDef(
        name="关闭阅读灯",
        param_names=["位置"],
        aliases=["关阅读灯", "关车内灯"],
    ),
    OperationDef(
        name="设置氛围灯",
        param_names=["颜色", "亮度"],
        aliases=["打开氛围灯", "调氛围灯", "换氛围灯颜色"],
        description="颜色如: 蓝色, 红色, 暖白, 紫色等；亮度范围 0-100",
    ),
    OperationDef(
        name="关闭氛围灯",
        aliases=["关氛围灯"],
    ),

    # ══════════ 后视镜 ══════════
    OperationDef(
        name="折叠后视镜",
        aliases=["收后视镜", "收起后视镜"],
    ),
    OperationDef(
        name="展开后视镜",
        aliases=["打开后视镜", "展开外后视镜"],
    ),
    OperationDef(
        name="调节后视镜",
        param_names=["位置", "方向"],
        aliases=["调后视镜"],
        description="位置可选: 左, 右；方向可选: 上, 下, 左, 右",
    ),

    # ══════════ 导航系统 ══════════
    OperationDef(
        name="导航到",
        param_names=["目的地"],
        aliases=["导航去", "带我去", "去", "我要去", "导航到目的地"],
    ),
    OperationDef(
        name="搜索附近",
        param_names=["类型"],
        aliases=["附近有什么", "找附近的", "搜索周边"],
        description="类型如: 加油站, 充电站, 停车场, 餐厅, 洗手间, 4S店, 医院",
    ),
    OperationDef(
        name="取消导航",
        aliases=["关闭导航", "停止导航", "退出导航"],
    ),
    OperationDef(
        name="显示实时路况",
        aliases=["看路况", "路况怎么样", "前方路况"],
    ),
    OperationDef(
        name="设置途经点",
        param_names=["地点"],
        aliases=["经过", "顺路去", "中途去"],
    ),
    OperationDef(
        name="切换导航路线",
        param_names=["偏好"],
        aliases=["换条路", "走高速", "不走高速", "避开拥堵"],
        description="偏好可选: 最快, 最短, 高速优先, 不走高速, 避开拥堵, 避开收费",
    ),
    OperationDef(
        name="导航回家",
        aliases=["回家", "带我回家"],
    ),
    OperationDef(
        name="导航去公司",
        aliases=["去公司", "去上班", "带我去公司"],
    ),

    # ══════════ 多媒体 ══════════
    OperationDef(
        name="播放音乐",
        param_names=["歌名", "歌手", "类型"],
        aliases=["放音乐", "放歌", "播放歌曲", "来一首"],
        description="可通过歌名、歌手或类型(轻音乐/流行/古典/摇滚等)播放",
    ),
    OperationDef(
        name="暂停播放",
        aliases=["暂停音乐", "停止播放", "暂停"],
    ),
    OperationDef(
        name="继续播放",
        aliases=["恢复播放", "继续放"],
    ),
    OperationDef(
        name="上一首",
        aliases=["上一曲", "前一首"],
    ),
    OperationDef(
        name="下一首",
        aliases=["切歌", "下一曲", "换一首"],
    ),
    OperationDef(
        name="设置音量",
        param_names=["音量"],
        aliases=["调音量", "调大音量", "调小音量", "声音大一点", "声音小一点"],
        description="音量范围 0-100",
    ),
    OperationDef(
        name="切换音源",
        param_names=["音源"],
        aliases=["切到蓝牙", "切到FM", "换音源"],
        description="音源可选: 蓝牙, USB, FM, AM, 在线",
    ),
    OperationDef(
        name="播放电台",
        param_names=["频率", "频段"],
        aliases=["听广播", "听电台", "调到FM"],
        description="频段可选: FM, AM",
    ),

    # ══════════ 电话通讯 ══════════
    OperationDef(
        name="拨打电话",
        param_names=["联系人", "号码"],
        aliases=["打电话给", "呼叫", "打电话", "给…打电话"],
    ),
    OperationDef(
        name="接听电话",
        aliases=["接电话", "接通"],
    ),
    OperationDef(
        name="挂断电话",
        aliases=["挂电话", "挂掉", "拒接"],
    ),
    OperationDef(
        name="发送短信",
        param_names=["联系人", "内容"],
        aliases=["发短信给", "发消息"],
    ),

    # ══════════ 车辆信息查询 ══════════
    OperationDef(
        name="查询剩余油量",
        aliases=["还有多少油", "剩余油量", "油量多少", "显示油量"],
    ),
    OperationDef(
        name="查询剩余电量",
        aliases=["还有多少电", "剩余电量", "电量多少", "显示电量"],
    ),
    OperationDef(
        name="查询续航里程",
        aliases=["还能跑多远", "续航多少", "剩余里程", "显示续航"],
    ),
    OperationDef(
        name="查询胎压",
        aliases=["胎压多少", "显示胎压", "轮胎压力", "看胎压"],
    ),
    OperationDef(
        name="查询车速",
        aliases=["现在多少码", "当前车速", "时速多少"],
    ),
    OperationDef(
        name="查询车辆状态",
        aliases=["车辆状况", "车况怎么样", "有没有故障"],
    ),
    OperationDef(
        name="查询里程",
        aliases=["总里程", "跑了多少公里", "显示里程"],
    ),

    # ══════════ 驾驶辅助 ══════════
    OperationDef(
        name="打开定速巡航",
        param_names=["速度"],
        aliases=["开巡航", "启动巡航", "开定速"],
    ),
    OperationDef(
        name="关闭定速巡航",
        aliases=["关巡航", "取消巡航", "退出巡航"],
    ),
    OperationDef(
        name="设置巡航速度",
        param_names=["速度"],
        aliases=["巡航速度调到", "巡航加速", "巡航减速"],
    ),
    OperationDef(
        name="打开车道保持",
        aliases=["开车道保持", "车道辅助"],
    ),
    OperationDef(
        name="关闭车道保持",
        aliases=["关车道保持"],
    ),
    OperationDef(
        name="打开自动泊车",
        aliases=["自动停车", "帮我停车"],
    ),
    OperationDef(
        name="打开倒车影像",
        aliases=["开倒车影像", "看后面", "显示后方"],
    ),
    OperationDef(
        name="打开360全景",
        aliases=["开全景影像", "开环视", "显示全景"],
    ),
    OperationDef(
        name="打开行车记录仪",
        aliases=["开记录仪", "开始录像"],
    ),
    OperationDef(
        name="关闭行车记录仪",
        aliases=["关记录仪", "停止录像"],
    ),

    # ══════════ 车身控制 ══════════
    OperationDef(
        name="锁车",
        aliases=["锁门", "落锁"],
    ),
    OperationDef(
        name="解锁",
        aliases=["开锁", "解锁车门"],
    ),
    OperationDef(
        name="打开后备箱",
        aliases=["开后备箱", "开尾箱"],
    ),
    OperationDef(
        name="关闭后备箱",
        aliases=["关后备箱", "关尾箱"],
    ),
    OperationDef(
        name="远程启动",
        aliases=["远程打火", "远程启动发动机"],
    ),
    OperationDef(
        name="打开儿童锁",
        aliases=["开儿童锁"],
    ),
    OperationDef(
        name="关闭儿童锁",
        aliases=["关儿童锁"],
    ),
    OperationDef(
        name="打开雨刮器",
        param_names=["速度"],
        aliases=["开雨刮", "开雨刷"],
        description="速度可选: 低速, 高速, 间歇, 自动",
    ),
    OperationDef(
        name="关闭雨刮器",
        aliases=["关雨刮", "关雨刷"],
    ),
    OperationDef(
        name="喷玻璃水",
        aliases=["喷水", "洗挡风玻璃"],
    ),

    # ══════════ 驾驶模式 ══════════
    OperationDef(
        name="切换驾驶模式",
        param_names=["模式"],
        aliases=["换驾驶模式", "运动模式", "经济模式", "舒适模式"],
        description="模式可选: 运动, 经济, 舒适, 标准, 越野, 雪地",
    ),

    # ══════════ 通用查询 ══════════
    OperationDef(
        name="查询天气",
        param_names=["城市"],
        aliases=["天气怎么样", "看天气", "查天气"],
    ),
    OperationDef(
        name="查询时间",
        aliases=["现在几点", "报时", "几点了"],
    ),
    OperationDef(
        name="设置提醒",
        param_names=["时间", "内容"],
        aliases=["提醒我", "设个提醒"],
    ),
]


def build_default_registry() -> OperationRegistry:
    """构建包含默认操作（智能家居场景）的注册表。"""
    registry = OperationRegistry()
    registry.register_many(DEFAULT_OPERATIONS)
    return registry


def build_cockpit_registry() -> OperationRegistry:
    """构建智能座舱操作注册表。"""
    registry = OperationRegistry()
    registry.register_many(COCKPIT_OPERATIONS)
    return registry
