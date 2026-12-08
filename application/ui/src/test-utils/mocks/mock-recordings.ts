import { SchemaDatasetOrigin, SchemaEvaluationRecording } from '../../api/openapi-spec';
import { getMockedDataset } from './mock-dataset';

export const getMockedOrigin = (overrides: Partial<SchemaDatasetOrigin> = {}): SchemaDatasetOrigin => ({
    evaluation_id: 'evaluation-1',
    evaluation_started_at: '2026-12-07T21:00:00Z',
    scene_set_id: 'set-1',
    scene_set_name: 'Desk twin · held-out seeds',
    evaluation_deleted: false,
    ...overrides,
});

/** One evaluation's recordings, as the recordings list gives them. */
export const getMockedRecording = (
    overrides: Partial<SchemaEvaluationRecording> = {},
    origin: Partial<SchemaDatasetOrigin> | null = {}
): SchemaEvaluationRecording => ({
    dataset: getMockedDataset({
        id: `dataset-${origin?.evaluation_id ?? 'unlinked'}`,
        name: 'Eval · Desk twin · 2026-12-07 21.00',
        kind: 'evaluation',
        read_only: true,
        origin: origin === null ? null : getMockedOrigin(origin),
    }),
    episodes: 6,
    size_bytes: 48_000_000,
    status: origin === null ? 'unlinked' : origin.evaluation_deleted ? 'from_deleted' : 'linked',
    evaluation_id: origin === null ? null : (origin.evaluation_id ?? 'evaluation-1'),
    ...overrides,
});
