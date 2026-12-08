import { describe, expect, it } from '@rstest/core';

import { getMockedDraft, getMockedRunAgainDraft } from './mock-draft';
import { getMockedEvaluation, getMockedEvaluationTrial, getMockedLiveTrial } from './mock-evaluation';
import { getMockedLineage, PI05_BASE } from './mock-lineage';
import { getMockedAlignment, getMockedObservation, REBOT_JOINTS } from './mock-observation';
import { getMockedRecording } from './mock-recordings';

describe('v1 contract mocks', () => {
    it('scores each model in pick order from its trials', () => {
        const evaluation = getMockedEvaluation({
            trials: [
                getMockedEvaluationTrial({ index: 0, model_id: 'model-b', status: 'scored', result: 'success' }),
                getMockedEvaluationTrial({ index: 1, model_id: 'model-a', status: 'skipped' }),
            ],
        });
        expect(evaluation.model_scores?.map(({ model_id, slot }) => [model_id, slot])).toEqual([
            ['model-a', 0],
            ['model-b', 1],
        ]);
        expect(evaluation.model_scores?.[1]).toMatchObject({ successes: 1, n: 1, planned: 1, skipped: 0 });
        expect(evaluation.model_scores?.[0]).toMatchObject({ skipped: 1, planned: 1 });
        expect(getMockedLiveTrial().phase).toBe('running');
    });

    it('gives reBot six arm joints and a gripper, and keeps the gripper out of the arm maximum', () => {
        expect(REBOT_JOINTS.filter(({ role }) => role === 'arm')).toHaveLength(6);
        const alignment = getMockedAlignment({ shoulder_lift: 4, gripper: -30, elbow_flex: -9 });
        expect(alignment.joints.map(({ name }) => name)).toEqual(['gripper', 'elbow_flex', 'shoulder_lift']);
        expect(alignment.max_arm).toBe(9);
        expect(getMockedObservation().alignment?.joints).toHaveLength(7);
    });

    it('lists bases apart from models, and drafts and recordings in their v1 shape', () => {
        const lineage = getMockedLineage();
        expect(lineage.bases).toEqual([PI05_BASE]);
        expect(lineage.nodes.some((node) => node.ancestry?.kind === 'base')).toBe(true);
        expect(getMockedDraft().submitted_evaluation_id).toBeNull();
        expect(getMockedRunAgainDraft().scene_set).toEqual({ changed: false, as_run: 3, now: 3 });
        expect(getMockedRecording({}, null).status).toBe('unlinked');
        expect(getMockedRecording({}, { evaluation_deleted: true }).status).toBe('from_deleted');
    });
});
