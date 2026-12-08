import { SchemaEvaluationDraft, SchemaEvaluationDraftBody, SchemaRunAgainDraft } from '../../api/openapi-spec';

/** A setup as the server keeps it: no models, no robot and no scenes yet, the defaults for the rest. */
export const getMockedDraftBody = (overrides: Partial<SchemaEvaluationDraftBody> = {}): SchemaEvaluationDraftBody => ({
    models: [],
    device: 'auto',
    scenes: null,
    environment_id: null,
    trials_per_scene: 1,
    order: 'blocked',
    time_limit_s: 60,
    labels: [],
    control: { hz: 30, execution: { mode: 'sync', request_threshold: 0.5 }, grace_s: 3 } as never,
    clone_of: null,
    notes: '',
    ...overrides,
});

/** A stand-in for the server's ``body_hash``: the same body always gives the same hash. */
export const mockedBodyHash = (body: SchemaEvaluationDraftBody) => {
    let hash = 0;
    for (const char of JSON.stringify(body)) {
        hash = (hash * 31 + char.charCodeAt(0)) | 0;
    }
    return `hash-${(hash >>> 0).toString(16)}`;
};

export const getMockedDraft = (overrides: Partial<SchemaEvaluationDraft> = {}): SchemaEvaluationDraft => {
    const draft = {
        id: 'draft-1',
        project_id: 'project-1',
        body: getMockedDraftBody(),
        submitted_evaluation_id: null,
        problems: [],
        created_at: '2026-12-08T09:00:00Z',
        updated_at: '2026-12-08T09:00:00Z',
        ...overrides,
    };
    return { body_hash: mockedBodyHash(draft.body), ...draft };
};

/** What the server answers a PUT with: the body as sent, saved under its id. */
export const draftFromPut = (
    id: string,
    body: SchemaEvaluationDraftBody,
    overrides: Partial<SchemaEvaluationDraft> = {}
): SchemaEvaluationDraft => getMockedDraft({ id, body: getMockedDraftBody(body), ...overrides });

export const getMockedRunAgainDraft = (overrides: Partial<SchemaRunAgainDraft> = {}): SchemaRunAgainDraft => ({
    ...getMockedDraft({ id: 'draft-again' }),
    scene_set: { changed: false, as_run: 3, now: 3 },
    ...overrides,
});
