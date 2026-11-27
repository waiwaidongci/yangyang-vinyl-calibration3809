"""唱片重切后的旧返听结论继承与新段校准。

口径（与 BUSINESS.md「唱片重切继承规则」一致）：

* 同档号同盘面的旧片段证据才参与继承，跨档号或跨盘面的证据一律不接触新段。
* 旧「干净」结论覆盖整段：只有整段覆盖新区间时才能把新段判为干净；
  旧「有瑕疵」结论只知至少一处瑕疵：只有旧瑕疵段完整落在新区间内时，
  才能把新段判为有瑕疵。其余情形证据不足以确定结论，新段保持待判。
* 干净与瑕疵证据在同一时间轴上互相交叠即构成矛盾；把相互交叠的证据
  合并为一个交叠组，组内出现两种结论时整组隔离，并连带隔离与该组
  证据接触的所有新段。晚到记录是否可见，只由「重判时点」决定。
* 继承到确定结论的新段，其证据齐备日取支撑证据的最晚人工确认日；
  只有该日期严格早于首个留出日，才允许进入训练。
* 待判段保留自己的打分日，进入交班队列。
"""

from dataclasses import dataclass
from datetime import date as date_cls
from decimal import Decimal
from math import ceil

from .calibration import fit_calibration
from .diagnostics import brier_score, reliability_rows, score_holdout
from .queue import PendingClip, build_queue
from .records import MAX_SIDE_SECONDS


CLEAN = 0
DEFECT = 1
PENDING = None

# 结论码与台账 0/1 口径保持一致，待判沿用 None。
LABEL_TEXT = {CLEAN: '干净', DEFECT: '有瑕疵', PENDING: '待判'}
ACTION_TEXT = {
    'inherited_clean': '继承干净结论',
    'inherited_defect': '继承有瑕疵结论',
    'pending': '证据不足，保留待判',
    'quarantined': '矛盾隔离',
}
RELIABILITY_BIN_COUNT = 5


@dataclass(frozen=True)
class Evidence:
    """旧分段的人工返听结论。"""

    evidence_id: str
    record_ref: str
    side: str
    start_seconds: float
    end_seconds: float
    label: int
    confirmed_on: str
    received_on: str

    def touches(self, other):
        return (
            self.record_ref == other.record_ref
            and self.side == other.side
            and self.start_seconds < other.end_seconds
            and other.start_seconds < self.end_seconds
        )


@dataclass(frozen=True)
class NewClip:
    """重切后的新分段。"""

    clip_id: str
    record_ref: str
    side: str
    start_seconds: float
    end_seconds: float
    scored_on: str
    raw_score: float


@dataclass(frozen=True)
class Component:
    """同档号同面上相互交叠的证据形成的一个交叠组。"""

    key: tuple[str, str]
    evidence: tuple[Evidence, ...]
    contradictory: bool


@dataclass
class Verdict:
    clip_id: str
    record_ref: str
    side: str
    start_seconds: float
    end_seconds: float
    scored_on: str
    raw_score: float
    label: object = PENDING
    basis: str = ''
    basis_evidence: tuple[str, ...] = ()
    ready_on: str | None = None
    component_index: int | None = None
    quarantined: bool = False
    quarantine_reason: str = ''

    def as_training_row(self):
        return {
            'id': self.clip_id,
            'record_ref': self.record_ref,
            'side': self.side,
            'start_seconds': self.start_seconds,
            'end_seconds': self.end_seconds,
            'scored_on': self.scored_on,
            'raw_score': self.raw_score,
            'confirmed_on': self.ready_on,
            'needs_relisten': self.label,
        }


@dataclass(frozen=True)
class RecutResult:
    cutoff: str
    verdicts: tuple[Verdict, ...]
    components: tuple[Component, ...]
    quarantined_evidence: tuple[str, ...]
    quarantined_clips: tuple[str, ...]
    train: tuple[Verdict, ...]
    holdout: tuple[Verdict, ...]
    pending: tuple[Verdict, ...]
    late_evidence_excluded: tuple[str, ...]
    queue: tuple[dict, ...]
    action_count: int
    metrics: dict
    tables: tuple[dict, ...]
    warnings: tuple[str, ...]
    evidence_as_of: str


def normalize_evidence(rows):
    evidence = []
    seen = set()
    for line, source in enumerate(rows, start=1):
        item = _evidence(source, line)
        if item.evidence_id in seen:
            raise ValueError(f'旧证据编号重复（{item.evidence_id}）')
        seen.add(item.evidence_id)
        evidence.append(item)
    return evidence


def normalize_new_clips(rows):
    clips = []
    seen = set()
    for line, source in enumerate(rows, start=1):
        clip = _new_clip(source, line)
        if clip.clip_id in seen:
            raise ValueError(f'新段编号重复（{clip.clip_id}）')
        seen.add(clip.clip_id)
        clips.append(clip)
    return clips


def _evidence(source, line):
    try:
        evidence_id = _text(source, 'evidence_id', '旧证据编号')
        record_ref = _text(source, 'record_ref', '唱片档号')
        side = _side(source)
        start, end = _interval(source)
        label = _label(source)
        confirmed_on = _day(source, 'confirmed_on', '人工确认日')
        received_on = _day(source, 'received_on', '记录到账日')
        if received_on < confirmed_on:
            raise ValueError('记录到账日不能早于人工确认日')
    except ValueError as error:
        raise ValueError(f'第 {line} 条旧证据：{error}') from error
    return Evidence(evidence_id, record_ref, side, start, end, label, confirmed_on, received_on)


def _new_clip(source, line):
    try:
        clip_id = _text(source, 'clip_id', '新段编号')
        record_ref = _text(source, 'record_ref', '唱片档号')
        side = _side(source)
        start, end = _interval(source)
        scored_on = _day(source, 'scored_on', '质控打分日')
        raw_score = _score(source)
    except ValueError as error:
        raise ValueError(f'第 {line} 条新段：{error}') from error
    return NewClip(clip_id, record_ref, side, start, end, scored_on, raw_score)


def _text(source, key, label):
    value = source.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label}不能为空')
    text = value.strip()
    if len(text) > 80 or any(not character.isprintable() for character in text):
        raise ValueError(f'{label}最多 80 个可打印字符')
    return text


def _side(source):
    value = source.get('side')
    side = value.strip().upper() if isinstance(value, str) else ''
    if side not in ('A', 'B'):
        raise ValueError('盘面必须是 A 或 B')
    return side


def _interval(source):
    try:
        start = float(source['start_seconds'])
        end = float(source['end_seconds'])
    except (KeyError, TypeError, ValueError):
        raise ValueError('起止秒数须为有限数字') from None
    if not (0 <= start < end <= MAX_SIDE_SECONDS):
        raise ValueError(f'起止秒数须满足 0 ≤ 起点 < 终点 ≤ {MAX_SIDE_SECONDS}')
    return start, end


def _day(source, key, label):
    value = source.get(key)
    return _parse_day(value, label)


def _parse_day(value, label):
    if not isinstance(value, str) or len(value) != 10 or value[4] != '-' or value[7] != '-':
        raise ValueError(f'{label}须为 YYYY-MM-DD')
    parts = value.split('-')
    if not all(part.isdigit() for part in parts):
        raise ValueError(f'{label}须为有效日期')
    try:
        return date_cls(int(parts[0]), int(parts[1]), int(parts[2])).isoformat()
    except ValueError:
        raise ValueError(f'{label}须为有效日期') from None


def _label(source):
    value = source.get('label')
    if isinstance(value, str):
        value = value.strip()
        if value in ('0', '1'):
            return int(value)
    elif type(value) is int and value in (0, 1):
        return value
    raise ValueError('旧结论须为 0（干净）或 1（有瑕疵）')


def _score(source):
    try:
        score = float(source['raw_score'])
    except (KeyError, TypeError, ValueError):
        raise ValueError('原始风险分须为 0 至 1 的有限数字') from None
    if not 0 <= score <= 1:
        raise ValueError('原始风险分须为 0 至 1 的有限数字')
    return score


def connected_components(evidence):
    """把同档号同面、时间区间互相交叠的证据合并成交叠组。"""

    groups = []
    for item in sorted(evidence, key=lambda row: (row.record_ref, row.side, row.start_seconds, row.evidence_id)):
        placed = None
        for index, group in enumerate(groups):
            key, members = group
            if key != (item.record_ref, item.side):
                continue
            if any(item.touches(member) for member in members):
                placed = index
                break
        if placed is None:
            groups.append(((item.record_ref, item.side), [item]))
        else:
            key, members = groups[placed]
            members.append(item)
            # 新证据可能把后面的组也串起来，继续合并可接上的组。
            merged = True
            while merged:
                merged = False
                for index in range(placed + 1, len(groups)):
                    other_key, other_members = groups[index]
                    if other_key != key:
                        continue
                    if any(any(a.touches(b) for b in other_members) for a in members):
                        members.extend(other_members)
                        groups.pop(index)
                        merged = True
                        break
    components = []
    for key, members in groups:
        members = tuple(sorted(members, key=lambda row: (row.start_seconds, row.evidence_id)))
        contradictory = len({row.label for row in members}) > 1
        components.append(Component(key, members, contradictory))
    return tuple(components)


def adjudicate(evidence_rows, clip_rows, as_of, holdout_fraction=0.25, relisten_threshold=0.65):
    """按重判时点 ``as_of`` 可见的证据，给每条新段下继承结论并完成校准。

    纯函数：同一输入与同一 ``as_of`` 永远得到同一结果，重试不产生新台账。
    """

    all_evidence = normalize_evidence(evidence_rows)
    clips = normalize_new_clips(clip_rows)
    as_of = _parse_day(as_of, '重判时点')
    visible = tuple(item for item in all_evidence if item.received_on <= as_of)
    late_excluded = tuple(item.evidence_id for item in all_evidence if item.received_on > as_of)
    components = connected_components(visible)

    quarantined_evidence = set()
    for component in components:
        if component.contradictory:
            quarantined_evidence.update(item.evidence_id for item in component.evidence)

    verdicts = []
    quarantined_clips = set()
    for clip in clips:
        verdict = Verdict(
            clip_id=clip.clip_id, record_ref=clip.record_ref, side=clip.side,
            start_seconds=clip.start_seconds, end_seconds=clip.end_seconds,
            scored_on=clip.scored_on, raw_score=clip.raw_score,
        )
        touching = [
            (index, component)
            for index, component in enumerate(components)
            if component.key == (clip.record_ref, clip.side)
            and any(_overlap(clip, item) for item in component.evidence)
        ]
        contradiction = next(
            ((index, component) for index, component in touching if component.contradictory),
            None,
        )
        if contradiction is not None:
            index, component = contradiction
            verdict.component_index = index
            verdict.quarantined = True
            verdict.quarantine_reason = (
                '交叠证据同时出现干净与有瑕疵结论，整组隔离，待人工复核后再判。'
            )
            verdict.basis = '隔离：' + '、'.join(item.evidence_id for item in component.evidence)
            verdict.basis_evidence = tuple(item.evidence_id for item in component.evidence)
            quarantined_clips.add(clip.clip_id)
            verdicts.append(verdict)
            continue

        verdict = _inherit(verdict, tuple(item for _, component in touching for item in component.evidence))
        if touching:
            verdict.component_index = touching[0][0]
        verdicts.append(verdict)

    cutoff = _cutoff_day(verdicts, holdout_fraction)
    train, holdout, pending = _partition(verdicts, cutoff)
    queue, action_count, model, holdout_observations = _calibrate(
        train, holdout, pending, relisten_threshold
    )
    metrics, tables, warnings = _report(
        model, len(train), verdicts, holdout_observations, queue, action_count, components,
        quarantined_evidence, quarantined_clips, late_excluded, cutoff,
    )
    return RecutResult(
        cutoff=cutoff,
        verdicts=tuple(verdicts),
        components=components,
        quarantined_evidence=tuple(sorted(quarantined_evidence)),
        quarantined_clips=tuple(sorted(quarantined_clips)),
        train=tuple(train),
        holdout=tuple(holdout),
        pending=tuple(pending),
        late_evidence_excluded=late_excluded,
        queue=tuple(queue),
        action_count=action_count,
        metrics=metrics,
        tables=tuple(tables),
        warnings=tuple(warnings),
        evidence_as_of=as_of,
    )


def _overlap(clip, evidence):
    return (
        clip.record_ref == evidence.record_ref
        and clip.side == evidence.side
        and clip.start_seconds < evidence.end_seconds
        and evidence.start_seconds < clip.end_seconds
    )


def _inherit(verdict, touching_evidence):
    if not touching_evidence:
        verdict.basis = '同档号同面没有可用旧证据，保留待判。'
        return verdict

    clean_support = tuple(item for item in touching_evidence if item.label == CLEAN)
    defect_support = tuple(item for item in touching_evidence if item.label == DEFECT)

    # 干净段全程无瑕疵：干净结论必须整段覆盖新区间才能继承。
    clean_covers = tuple(
        item for item in clean_support
        if item.start_seconds <= verdict.start_seconds and item.end_seconds >= verdict.end_seconds
    )
    # 有瑕疵只知至少一处：旧瑕疵段必须完整落在新区间内才能确定新段有瑕疵。
    defect_inside = tuple(
        item for item in defect_support
        if item.start_seconds >= verdict.start_seconds and item.end_seconds <= verdict.end_seconds
    )

    if defect_inside:
        # 瑕疵位置已确定落在新区间内，新段必有至少一处瑕疵；同段上互不交叠的
        # 局部干净证据只覆盖别处，不能推翻该结论。
        support = defect_inside
        verdict.label = DEFECT
        verdict.basis = '旧有瑕疵段完整落在新区间内：' + '、'.join(item.evidence_id for item in support)
        if clean_support:
            verdict.basis += '（另有不与瑕疵段交叠的局部干净证据，不影响本结论）'
    elif clean_covers and not defect_support:
        support = clean_covers
        verdict.label = CLEAN
        verdict.basis = '旧干净段整段覆盖新区间：' + '、'.join(item.evidence_id for item in support)
    else:
        support = touching_evidence
        verdict.label = PENDING
        if clean_support and defect_support:
            verdict.basis = (
                '干净证据未能整段覆盖、瑕疵证据也未完整落入，两类证据均不足以确定结论，保留待判：'
                + '、'.join(item.evidence_id for item in support)
            )
        elif clean_support:
            verdict.basis = (
                '旧干净段只与新区间部分交叠，无法保证新段全程无瑕疵，保留待判：'
                + '、'.join(item.evidence_id for item in support)
            )
        else:
            verdict.basis = (
                '旧瑕疵段与新区间仅部分交叠，瑕疵可能落在新段之外，保留待判：'
                + '、'.join(item.evidence_id for item in support)
            )
        return verdict

    verdict.basis_evidence = tuple(item.evidence_id for item in support)
    verdict.ready_on = max(item.confirmed_on for item in support)
    return verdict


def _cutoff_day(verdicts, holdout_fraction):
    confirmed = sorted(
        (verdict for verdict in verdicts if not verdict.quarantined and verdict.label is not None),
        key=lambda verdict: (verdict.scored_on, verdict.clip_id),
    )
    if not confirmed:
        raise ValueError('没有继承到确定结论的新段，无法确定时间留出切分日')
    target = max(4, ceil(len(confirmed) * Decimal(str(holdout_fraction))))
    return confirmed[-target].scored_on


def _partition(verdicts, cutoff):
    train, holdout, pending = [], [], []
    for verdict in verdicts:
        if verdict.quarantined:
            continue
        if verdict.label is None:
            # 待判段保留打分日，不参与训练与留出，只进交班队列。
            pending.append(verdict)
        elif verdict.scored_on >= cutoff:
            holdout.append(verdict)
        elif verdict.ready_on < cutoff:
            # 早期段证据须在留出日前齐备才进训练。
            train.append(verdict)
    return train, holdout, pending


def _calibrate(train, holdout, pending, threshold):
    if len(train) < 8:
        raise ValueError(
            f'留出日前证据齐备的训练段仅 {len(train)} 条，至少需要 8 条；'
            '请补充更早确认的旧证据或调小留出比例。'
        )
    model = fit_calibration((row.raw_score, row.label) for row in train)
    if not holdout:
        raise ValueError(
            '切分日后没有继承到确定结论的留出新段，无法计算留出诊断；'
            '请补充更晚打分的继承段或调小留出比例。'
        )
    observations = score_holdout([row.as_training_row() for row in holdout], model)
    clips = (
        PendingClip(
            row.clip_id, row.record_ref, row.side, row.start_seconds, row.end_seconds,
            row.scored_on, row.raw_score,
        )
        for row in pending
    )
    queue, action_count = build_queue(clips, model, threshold)
    # 队列附继承依据，便于导出与人工复核。
    basis_by_id = {row.clip_id: row.basis for row in pending}
    for row in queue:
        row['inheritance_basis'] = basis_by_id[row['id']]
    return queue, action_count, model, observations


def _report(model, train_count, verdicts, holdout_observations, queue, action_count, components,
            quarantined_evidence, quarantined_clips, late_excluded, cutoff):
    raw = [(row.raw_score, row.label) for row in holdout_observations]
    calibrated = [(row.probability, row.label) for row in holdout_observations]
    raw_brier = brier_score(raw) if raw else None
    calibrated_brier = brier_score(calibrated) if calibrated else None
    reliability = (
        reliability_rows(raw, RELIABILITY_BIN_COUNT, '原始风险分')
        + reliability_rows(calibrated, RELIABILITY_BIN_COUNT, '保序校准')
    )

    metrics = {
        '首个留出打分日': cutoff,
        '训练片段数': train_count,
        '时间留出片段数': len(holdout_observations),
        '待判片段数': len(queue),
        '原始分 Brier': raw_brier,
        '校准后 Brier': calibrated_brier,
        '本班核听条数': action_count,
        '隔离证据条数': len(quarantined_evidence),
        '隔离新段条数': len(quarantined_clips),
        '重判时未到账证据条数': len(late_excluded),
    }

    verdict_rows = [_verdict_row(verdict) for verdict in sorted(verdicts, key=_verdict_sort_key)]
    evidence_rows = [_evidence_row(index, component) for index, component in enumerate(components)]
    tables = (
        _table('recut_verdicts', '重切新段继承结论', VERDICT_FIELDS, verdict_rows),
        _table('recut_evidence_groups', '旧证据交叠组与隔离状态', EVIDENCE_GROUP_FIELDS, evidence_rows),
        _table('recut_relisten_queue', '待判评分与返听交班队列', RECUT_QUEUE_FIELDS, list(queue)),
        _table('recut_reliability', '留出集分箱可靠性', RELIABILITY_FIELDS_RECUT, reliability),
    )

    warnings = []
    if quarantined_clips:
        warnings.append(
            f'晚到记录造成证据矛盾，已隔离 {len(quarantined_evidence)} 条证据所在交叠组，'
            f'连带隔离 {len(quarantined_clips)} 条新段；其余新段照常发布。'
        )
    if late_excluded:
        warnings.append(
            f'重判时点有 {len(late_excluded)} 条证据尚未到账（{"、".join(late_excluded)}），未参与本次判断。'
        )
    if raw_brier is not None and calibrated_brier is not None and calibrated_brier > raw_brier:
        warnings.append('本次留出集校准后 Brier 高于原始分，复核时核对继承口径与证据交叠。')
    if not queue:
        warnings.append('本次重切没有待判新段，返听队列为空。')
    return metrics, tables, warnings


def _verdict_sort_key(verdict):
    status = 0 if verdict.quarantined else (1 if verdict.label is None else 2)
    return (status, verdict.record_ref, verdict.side, verdict.start_seconds, verdict.clip_id)


VERDICT_FIELDS = {
    'clip_id': '新段编号', 'record_ref': '唱片档号', 'side': '盘面',
    'start_seconds': '片段起点（秒）', 'end_seconds': '片段终点（秒）',
    'scored_on': '质控打分日', 'raw_score': '原始风险分',
    'label': '继承结论', 'ready_on': '证据齐备日',
    'status': '处置状态', 'basis': '继承依据',
    'basis_evidence': '支撑证据编号', 'component_index': '交叠组序号',
}
EVIDENCE_GROUP_FIELDS = {
    'component_index': '交叠组序号', 'record_ref': '唱片档号', 'side': '盘面',
    'evidence_ids': '组内证据编号', 'labels': '组内结论',
    'confirmed_up_to': '最晚确认日', 'received_up_to': '最晚到账日',
    'contradictory': '是否矛盾隔离',
}
RECUT_QUEUE_FIELDS = {
    'queue_position': '返听顺序', 'id': '新段编号', 'record_ref': '唱片档号', 'side': '盘面',
    'start_seconds': '片段起点（秒）', 'end_seconds': '片段终点（秒）',
    'scored_on': '质控打分日', 'raw_score': '原始风险分', 'probability': '校准概率',
    'outside_support': '超出训练分值范围', 'action': '交班处置',
    'reason': '安排依据与操作', 'inheritance_basis': '继承依据',
}
RELIABILITY_FIELDS_RECUT = {
    'series': '评分口径', 'bin_from': '概率下限（含）', 'bin_to': '概率上限（末箱含 1）',
    'count': '留出片段数', 'positives': '确认返听数', 'mean_prediction': '平均预测',
    'event_rate': '实际返听率', 'absolute_gap': '绝对差',
}


def _verdict_row(verdict):
    if verdict.quarantined:
        status = ACTION_TEXT['quarantined']
    elif verdict.label is None:
        status = ACTION_TEXT['pending']
    else:
        status = ACTION_TEXT['inherited_defect' if verdict.label == DEFECT else 'inherited_clean']
    return {
        'clip_id': verdict.clip_id,
        'record_ref': verdict.record_ref,
        'side': verdict.side,
        'start_seconds': verdict.start_seconds,
        'end_seconds': verdict.end_seconds,
        'scored_on': verdict.scored_on,
        'raw_score': verdict.raw_score,
        'label': '' if verdict.label is None else verdict.label,
        'ready_on': verdict.ready_on or '',
        'status': status,
        'basis': verdict.basis,
        'basis_evidence': '、'.join(verdict.basis_evidence),
        'component_index': '' if verdict.component_index is None else verdict.component_index,
    }


def _evidence_row(index, component):
    return {
        'component_index': index,
        'record_ref': component.key[0],
        'side': component.key[1],
        'evidence_ids': '、'.join(item.evidence_id for item in component.evidence),
        'labels': '、'.join(LABEL_TEXT[item.label] for item in component.evidence),
        'confirmed_up_to': max(item.confirmed_on for item in component.evidence),
        'received_up_to': max(item.received_on for item in component.evidence),
        'contradictory': '是' if component.contradictory else '否',
    }


def _table(key, title, fields, rows):
    return {'key': key, 'title': title, 'columns': list(fields), 'labels': fields.copy(), 'rows': rows}
