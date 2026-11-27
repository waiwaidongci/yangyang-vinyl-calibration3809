"""唱片重切继承与校准的领域检查（纯标准库，不依赖第三方包）。

运行：
    PYTHONPATH=backend PYTHONDONTWRITEBYTECODE=1 python3 backend/tests/test_recut.py
"""

import unittest
from datetime import date, timedelta

from src.domain.recut import (
    CLEAN,
    DEFECT,
    PENDING,
    adjudicate,
    connected_components,
    normalize_evidence,
    normalize_new_clips,
)


def evidence(evidence_id, ref, side, start, end, label, confirmed_on, received_on=None):
    return {
        'evidence_id': evidence_id,
        'record_ref': ref,
        'side': side,
        'start_seconds': start,
        'end_seconds': end,
        'label': label,
        'confirmed_on': confirmed_on,
        'received_on': received_on or confirmed_on,
    }


def clip(clip_id, ref, side, start, end, scored_on, raw_score):
    return {
        'clip_id': clip_id,
        'record_ref': ref,
        'side': side,
        'start_seconds': start,
        'end_seconds': end,
        'scored_on': scored_on,
        'raw_score': raw_score,
    }


class InheritanceRulesTest(unittest.TestCase):
    REF = 'ZL-DR-100'

    def setUp(self):
        # 训练集由互不接触的独立档号承载：12 个不同打分日、当日确认。
        self.train_evidence = []
        self.train_clips = []
        for index in range(12):
            ref = f'ZL-TR-{index:03d}'
            label = CLEAN if index % 2 == 0 else DEFECT
            score = 0.2 if label == CLEAN else 0.9
            # 12 个不同打分日、当日确认：切分日后留出 4 条，训练恰为 8 条。
            day = (date(2026, 11, 1) + timedelta(days=index)).isoformat()
            self.train_evidence.append(
                evidence(f'TE-{index:02d}', ref, 'A', 0, 60, label, day)
            )
            self.train_clips.append(
                clip(f'TC-{index:02d}', ref, 'A', 0, 60, day, score)
            )

    def _result(self, extra_evidence, extra_clips, as_of='2026-12-31'):
        return adjudicate(
            self.train_evidence + extra_evidence,
            self.train_clips + extra_clips,
            as_of,
        )

    def _verdict(self, result, clip_id):
        return next(item for item in result.verdicts if item.clip_id == clip_id)

    def test_clean_requires_full_coverage(self):
        ev = [evidence('E1', self.REF, 'A', 0, 100, CLEAN, '2026-11-10')]
        # 整段覆盖 → 继承干净；仅部分交叠 → 待判；同面跨档号不接触。
        clips = [
            clip('N1', self.REF, 'A', 10, 90, '2026-11-20', 0.3),
            clip('N2', self.REF, 'A', 50, 150, '2026-11-20', 0.3),
            clip('N3', 'ZL-OTHER', 'A', 10, 90, '2026-11-20', 0.3),
        ]
        result = self._result(ev, clips)
        self.assertEqual(self._verdict(result, 'N1').label, CLEAN)
        self.assertEqual(self._verdict(result, 'N2').label, PENDING)
        self.assertEqual(self._verdict(result, 'N3').label, PENDING)
        self.assertIn('整段覆盖', self._verdict(result, 'N1').basis)
        self.assertIn('部分交叠', self._verdict(result, 'N2').basis)

    def test_defect_requires_full_containment(self):
        ev = [evidence('E1', self.REF, 'B', 40, 60, DEFECT, '2026-11-10')]
        clips = [
            clip('N1', self.REF, 'B', 0, 100, '2026-11-20', 0.8),    # 瑕疵段完整落入 → 有瑕疵
            clip('N2', self.REF, 'B', 50, 120, '2026-11-20', 0.8),   # 仅交叠 → 待判
            clip('N3', self.REF, 'A', 0, 100, '2026-11-20', 0.8),   # 跨盘面 → 待判
        ]
        result = self._result(ev, clips)
        self.assertEqual(self._verdict(result, 'N1').label, DEFECT)
        self.assertEqual(self._verdict(result, 'N2').label, PENDING)
        self.assertEqual(self._verdict(result, 'N3').label, PENDING)
        self.assertEqual(self._verdict(result, 'N1').ready_on, '2026-11-10')
        self.assertEqual(self._verdict(result, 'N1').basis_evidence, ('E1',))

    def test_partial_overlap_never_deterministic(self):
        # 干净段只覆盖一部分、瑕疵段也只交叠一部分：两者都不能确定。
        ev = [
            evidence('C1', self.REF, 'A', 0, 60, CLEAN, '2026-11-10'),
            evidence('D1', self.REF, 'A', 90, 150, DEFECT, '2026-11-11'),
        ]
        clips = [clip('N1', self.REF, 'A', 40, 110, '2026-11-20', 0.5)]
        result = self._result(ev, clips)
        self.assertEqual(self._verdict(result, 'N1').label, PENDING)
        self.assertFalse(self._verdict(result, 'N1').quarantined)

    def test_contained_defect_wins_over_disjoint_partial_clean(self):
        # 同段上互不交叠：局部干净证据 + 完整内含的瑕疵段。
        # 瑕疵位置已确定在新段内，应继承有瑕疵，而不是降级待判。
        ev = [
            evidence('C1', self.REF, 'A', 0, 30, CLEAN, '2026-11-10'),
            evidence('D1', self.REF, 'A', 40, 60, DEFECT, '2026-11-11'),
        ]
        clips = [clip('N1', self.REF, 'A', 0, 100, '2026-11-20', 0.7)]
        result = self._result(ev, clips)
        verdict = self._verdict(result, 'N1')
        self.assertEqual(verdict.label, DEFECT)
        self.assertFalse(verdict.quarantined)
        self.assertEqual(verdict.basis_evidence, ('D1',))
        self.assertEqual(verdict.ready_on, '2026-11-11')

    def test_ready_on_uses_latest_supporting_confirmation(self):
        ev = [
            evidence('C1', self.REF, 'A', 0, 100, CLEAN, '2026-11-05'),
            evidence('C2', self.REF, 'A', 0, 100, CLEAN, '2026-11-09'),
        ]
        clips = [clip('N1', self.REF, 'A', 10, 90, '2026-11-20', 0.2)]
        result = self._result(ev, clips)
        verdict = self._verdict(result, 'N1')
        self.assertEqual(verdict.label, CLEAN)
        self.assertEqual(verdict.ready_on, '2026-11-09')
        self.assertEqual(set(verdict.basis_evidence), {'C1', 'C2'})

    def test_clean_union_of_partial_segments_is_not_inferred(self):
        # 两条干净段拼起来恰好覆盖新区间，但没有单条整段覆盖：
        # 不做并集推断，保持待判（干净结论要求单段全程无瑕疵）。
        ev = [
            evidence('C1', self.REF, 'A', 0, 50, CLEAN, '2026-11-10'),
            evidence('C2', self.REF, 'A', 50, 100, CLEAN, '2026-11-10'),
        ]
        clips = [clip('N1', self.REF, 'A', 0, 100, '2026-11-20', 0.2)]
        result = self._result(ev, clips)
        verdict = self._verdict(result, 'N1')
        self.assertEqual(verdict.label, PENDING)
        self.assertFalse(verdict.quarantined)
        self.assertIn('部分交叠', verdict.basis)


class ContradictionAndQuarantineTest(unittest.TestCase):
    REF = 'ZL-DR-200'

    def _train_fixture(self):
        evidence_rows, clip_rows = [], []
        for index in range(12):
            ref = f'ZL-TR-{index:03d}'
            label = CLEAN if index % 2 == 0 else DEFECT
            score = 0.2 if label == CLEAN else 0.9
            # 12 个不同打分日、当日确认：切分日后留出 4 条，训练恰为 8 条。
            day = (date(2026, 11, 1) + timedelta(days=index)).isoformat()
            evidence_rows.append(evidence(f'TE-{index:02d}', ref, 'A', 0, 60, label, day))
            clip_rows.append(clip(f'TC-{index:02d}', ref, 'A', 0, 60, day, score))
        return evidence_rows, clip_rows

    def test_overlapping_clean_and_defect_quarantines_whole_group(self):
        train_evidence, train_clips = self._train_fixture()
        contradictory = [
            evidence('Q-C', self.REF, 'A', 0, 100, CLEAN, '2026-11-10'),
            evidence('Q-D', self.REF, 'A', 50, 150, DEFECT, '2026-11-12'),
        ]
        # 与矛盾组交叠的新段全部隔离；同档号同面但不接触的新段照常判断。
        clips = [
            clip('Q1', self.REF, 'A', 20, 80, '2026-11-20', 0.4),
            clip('Q2', self.REF, 'A', 60, 140, '2026-11-20', 0.4),
            clip('Q3', self.REF, 'A', 200, 300, '2026-11-20', 0.4),
        ]
        result = adjudicate(train_evidence + contradictory, train_clips + clips, '2026-12-31')
        by_id = {item.clip_id: item for item in result.verdicts}
        self.assertTrue(by_id['Q1'].quarantined)
        self.assertTrue(by_id['Q2'].quarantined)
        self.assertFalse(by_id['Q3'].quarantined)
        self.assertEqual(set(result.quarantined_evidence), {'Q-C', 'Q-D'})
        self.assertEqual(set(result.quarantined_clips), {'Q1', 'Q2'})
        # 隔离段不进入训练、留出或待判发布。
        published_ids = {item.clip_id for item in result.train + result.holdout + result.pending}
        self.assertNotIn('Q1', published_ids)
        self.assertNotIn('Q2', published_ids)
        self.assertIn('Q3', published_ids)
        self.assertTrue(any('隔离' in note for note in result.warnings))

    def test_contradiction_only_when_evidence_overlaps(self):
        # 同面但时间不接触的干净段与瑕疵段不构成矛盾。
        rows = [
            evidence('C1', self.REF, 'A', 0, 50, CLEAN, '2026-11-10'),
            evidence('D1', self.REF, 'A', 60, 100, DEFECT, '2026-11-10'),
        ]
        components = connected_components(normalize_evidence(rows))
        self.assertEqual(len(components), 2)
        self.assertFalse(any(component.contradictory for component in components))

    def test_transitive_overlap_merges_into_one_group(self):
        rows = [
            evidence('A1', self.REF, 'A', 0, 40, CLEAN, '2026-11-10'),
            evidence('A2', self.REF, 'A', 30, 70, CLEAN, '2026-11-10'),
            evidence('A3', self.REF, 'A', 60, 100, DEFECT, '2026-11-10'),
        ]
        components = connected_components(normalize_evidence(rows))
        self.assertEqual(len(components), 1)
        self.assertTrue(components[0].contradictory)


class AsOfAndChronologyTest(unittest.TestCase):
    def _fixture(self):
        evidence_rows, clip_rows = [], []
        # 12 条早期训练段，打分日各不相同且当日确认，保证切分日前有 8 条可用。
        for index in range(12):
            ref = f'ZL-TR-{index:03d}'
            label = CLEAN if index % 2 == 0 else DEFECT
            score = 0.15 if label == CLEAN else 0.9
            day = (date(2026, 11, 1) + timedelta(days=index)).isoformat()
            evidence_rows.append(evidence(f'TE-{index:02d}', ref, 'A', 0, 60, label, day))
            clip_rows.append(clip(f'TC-{index:02d}', ref, 'A', 0, 60, day, score))
        return evidence_rows, clip_rows

    def test_late_evidence_ignored_until_received(self):
        evidence_rows, clip_rows = self._fixture()
        late = [evidence('L1', 'ZL-LATE', 'A', 0, 60, DEFECT,
                         '2026-11-10', received_on='2026-11-25')]
        clips = clip_rows + [clip('L9', 'ZL-LATE', 'A', 0, 60, '2026-11-20', 0.9)]

        before = adjudicate(evidence_rows + late, clips, '2026-11-20')
        verdict_before = next(item for item in before.verdicts if item.clip_id == 'L9')
        self.assertEqual(verdict_before.label, PENDING)
        self.assertIn('L1', before.late_evidence_excluded)
        self.assertEqual(before.evidence_as_of, '2026-11-20')

        after = adjudicate(evidence_rows + late, clips, '2026-11-26')
        verdict_after = next(item for item in after.verdicts if item.clip_id == 'L9')
        self.assertEqual(verdict_after.label, DEFECT)
        self.assertEqual(after.late_evidence_excluded, ())

    def test_late_contradiction_quarantines_on_re_adjudication(self):
        evidence_rows, clip_rows = self._fixture()
        base = [evidence('B1', 'ZL-LATE', 'A', 0, 100, CLEAN, '2026-11-08')]
        late = [evidence('B2', 'ZL-LATE', 'A', 50, 150, DEFECT,
                         '2026-11-09', received_on='2026-11-25')]
        clips = clip_rows + [clip('B9', 'ZL-LATE', 'A', 20, 90, '2026-11-20', 0.5)]

        before = adjudicate(evidence_rows + base + late, clips, '2026-11-20')
        verdict_before = next(item for item in before.verdicts if item.clip_id == 'B9')
        self.assertEqual(verdict_before.label, CLEAN)
        self.assertFalse(verdict_before.quarantined)

        after = adjudicate(evidence_rows + base + late, clips, '2026-11-26')
        verdict_after = next(item for item in after.verdicts if item.clip_id == 'B9')
        self.assertTrue(verdict_after.quarantined)
        self.assertIn('B2', after.quarantined_evidence)

    def test_training_requires_ready_before_cutoff(self):
        evidence_rows, clip_rows = self._fixture()
        # 继承结论的证据齐备日晚于切分日：即使打分较早，也不得进入训练。
        late_ready = [evidence('R1', 'ZL-READY', 'A', 0, 60, CLEAN,
                               '2026-12-20', received_on='2026-12-20')]
        clips = clip_rows + [clip('R9', 'ZL-READY', 'A', 0, 60, '2026-11-05', 0.2)]
        result = adjudicate(evidence_rows + late_ready, clips, '2026-12-31')
        verdict = next(item for item in result.verdicts if item.clip_id == 'R9')
        self.assertEqual(verdict.ready_on, '2026-12-20')
        train_ids = {item.clip_id for item in result.train}
        self.assertNotIn('R9', train_ids)

    def test_pending_clip_keeps_scored_on_and_enters_queue(self):
        evidence_rows, clip_rows = self._fixture()
        clips = clip_rows + [clip('P9', 'ZL-NONE', 'A', 0, 60, '2026-11-22', 0.95)]
        result = adjudicate(evidence_rows, clips, '2026-12-31')
        pending = next(item for item in result.pending if item.clip_id == 'P9')
        self.assertEqual(pending.scored_on, '2026-11-22')
        queued = next(row for row in result.queue if row['id'] == 'P9')
        self.assertEqual(queued['scored_on'], '2026-11-22')
        self.assertIn('inheritance_basis', queued)
        self.assertTrue(queued['inheritance_basis'])

    def test_retry_is_deterministic_and_creates_no_extra_state(self):
        evidence_rows, clip_rows = self._fixture()
        clips = clip_rows + [clip('P9', 'ZL-NONE', 'A', 0, 60, '2026-11-22', 0.95)]
        first = adjudicate(evidence_rows, clips, '2026-11-23')
        second = adjudicate(evidence_rows, clips, '2026-11-23')
        self.assertEqual(first.metrics, second.metrics)
        self.assertEqual(
            [row for table in first.tables for row in table['rows']],
            [row for table in second.tables for row in table['rows']],
        )

    def test_export_tables_carry_inheritance_basis(self):
        evidence_rows, clip_rows = self._fixture()
        result = adjudicate(evidence_rows, clip_rows, '2026-12-31')
        keys = {table['key'] for table in result.tables}
        self.assertEqual(
            keys,
            {'recut_verdicts', 'recut_evidence_groups', 'recut_relisten_queue', 'recut_reliability'},
        )
        verdicts_table = next(table for table in result.tables if table['key'] == 'recut_verdicts')
        self.assertIn('继承依据', verdicts_table['labels'].values())
        for row in verdicts_table['rows']:
            self.assertTrue(row['basis'])
        groups_table = next(table for table in result.tables if table['key'] == 'recut_evidence_groups')
        self.assertEqual(len(groups_table['rows']), len(result.components))


class ValidationTest(unittest.TestCase):
    def test_rejects_invalid_label_and_interval(self):
        with self.assertRaises(ValueError):
            normalize_evidence([
                evidence('E1', 'ZL-X', 'A', 0, 60, CLEAN, '2026-11-01')
                | {'label': 2},
            ])
        with self.assertRaises(ValueError):
            normalize_new_clips([clip('C1', 'ZL-X', 'A', 80, 40, '2026-11-01', 0.5)])
        with self.assertRaises(ValueError):
            normalize_evidence([
                evidence('E1', 'ZL-X', 'C', 0, 60, CLEAN, '2026-11-01'),
            ])

    def test_rejects_duplicate_ids(self):
        rows = [
            evidence('E1', 'ZL-X', 'A', 0, 60, CLEAN, '2026-11-01'),
            evidence('E1', 'ZL-Y', 'A', 0, 60, DEFECT, '2026-11-01'),
        ]
        with self.assertRaises(ValueError):
            normalize_evidence(rows)

    def test_received_before_confirmed_rejected(self):
        with self.assertRaises(ValueError):
            normalize_evidence([
                evidence('E1', 'ZL-X', 'A', 0, 60, CLEAN,
                         '2026-11-10', received_on='2026-11-09'),
            ])

    def test_as_of_must_be_valid_day(self):
        evidence_rows, clip_rows = AsOfAndChronologyTest()._fixture()
        for bad_as_of in ('2026-13-01', 'not-a-day', '2026/11/01'):
            with self.assertRaises(ValueError):
                adjudicate(evidence_rows, clip_rows, bad_as_of)


class EmptyHoldoutTest(unittest.TestCase):
    def test_calibrate_rejects_empty_holdout_with_clear_message(self):
        # 直接对校准入口验证空留出保护，避免在诊断层除零。
        from src.domain.recut import _calibrate

        train = []
        for index in range(8):
            from src.domain.recut import Verdict
            label = CLEAN if index % 2 == 0 else DEFECT
            train.append(Verdict(
                clip_id=f'T{index}', record_ref=f'ZL-{index}', side='A',
                start_seconds=0, end_seconds=60, scored_on='2026-11-01',
                raw_score=0.2 if label == CLEAN else 0.9, label=label,
                ready_on='2026-11-01',
            ))
        with self.assertRaises(ValueError) as context:
            _calibrate(train, [], [], 0.65)
        self.assertIn('留出', str(context.exception))


if __name__ == '__main__':
    unittest.main(verbosity=2)
