import {
    SchemaDataMix,
    SchemaEvaluationSummary,
    SchemaLineageNode,
    SchemaLineageScore,
    SchemaModel,
    SchemaModelLineage,
} from '../../api/openapi-spec';
import { getMockedModel } from './mock-model';

/** A bucket-sort project: 9 models in 3 generations; three roots, one an import with no parent recorded. */
const PROJECT_ID = 'project-1';

const mix = (sim: number, real: number, model: number, unknown: number, source = 'snapshot'): SchemaDataMix => ({
    total: sim + real + model + unknown,
    sim_teleop: sim,
    real_teleop: real,
    model,
    unknown,
    source: source as SchemaDataMix['source'],
});

type Seed = Omit<SchemaLineageNode, 'score' | 'policy' | 'version' | 'trained_in_studio'> &
    Partial<Pick<SchemaLineageNode, 'policy' | 'version' | 'trained_in_studio'>>;

const SEEDS: Seed[] = [
    {
        model_id: '3f6a1c2e-0000-4000-8000-000000000001',
        name: 'pi05 base',
        created_at: '2026-11-01T09:00:00Z',
        parent_model_id: null,
        dataset_id: 'dataset-sim-r17',
        dataset_name: 'bucket sim r17',
        train_steps: null,
        trained_in_studio: false,
        data_mix: mix(0, 0, 0, 120, 'dataset'),
    },
    {
        model_id: '7b90d4a1-0000-4000-8000-000000000002',
        name: 'sim r17',
        created_at: '2026-11-05T09:00:00Z',
        parent_model_id: '3f6a1c2e-0000-4000-8000-000000000001',
        dataset_id: 'dataset-sim-r17',
        dataset_name: 'bucket sim r17',
        train_steps: 8000,
        version: 2,
        data_mix: mix(300, 0, 0, 0),
    },
    {
        model_id: 'c41e8f37-0000-4000-8000-000000000003',
        name: 'real demos',
        created_at: '2026-11-06T09:00:00Z',
        parent_model_id: '3f6a1c2e-0000-4000-8000-000000000001',
        dataset_id: 'dataset-real-1112',
        dataset_name: 'real 11-12',
        train_steps: 4000,
        version: 2,
        data_mix: mix(0, 60, 0, 0),
    },
    {
        model_id: '19d2b6c8-0000-4000-8000-000000000004',
        name: 'sim r20',
        created_at: '2026-11-07T09:00:00Z',
        parent_model_id: '3f6a1c2e-0000-4000-8000-000000000001',
        dataset_id: 'dataset-sim-r20',
        dataset_name: 'bucket sim r20',
        train_steps: 16000,
        version: 2,
        data_mix: mix(600, 0, 0, 0),
    },
    {
        model_id: 'e8a3517f-0000-4000-8000-000000000005',
        name: 'r17 + dagger',
        created_at: '2026-11-09T09:00:00Z',
        parent_model_id: '7b90d4a1-0000-4000-8000-000000000002',
        dataset_id: 'dataset-dagger',
        dataset_name: 'r17 + dagger r1',
        train_steps: 4000,
        version: 3,
        data_mix: mix(300, 0, 90, 0),
    },
    {
        model_id: '5c7f2e90-0000-4000-8000-000000000006',
        name: 'r17 + real',
        created_at: '2026-11-10T09:00:00Z',
        parent_model_id: '7b90d4a1-0000-4000-8000-000000000002',
        dataset_id: 'dataset-mix-r6',
        dataset_name: 'mix r6',
        train_steps: 32000,
        version: 3,
        data_mix: mix(300, 60, 40, 20),
    },
    {
        model_id: 'a2d94b16-0000-4000-8000-000000000007',
        name: 'real v2',
        created_at: '2026-11-12T09:00:00Z',
        parent_model_id: 'c41e8f37-0000-4000-8000-000000000003',
        dataset_id: 'dataset-real-1113',
        dataset_name: 'real 11-13',
        train_steps: null,
        trained_in_studio: false,
        version: 3,
        data_mix: mix(0, 45, 15, 30, 'dataset'),
    },
    {
        model_id: '0e4c7a5d-0000-4000-8000-000000000008',
        name: 'ACT scratch',
        policy: 'act',
        created_at: '2026-11-03T09:00:00Z',
        parent_model_id: null,
        dataset_id: 'dataset-real-1112',
        dataset_name: 'real 11-12',
        train_steps: 20000,
        data_mix: mix(0, 60, 0, 0),
    },
    {
        model_id: '6d1f0b83-0000-4000-8000-000000000009',
        name: 'real 11-20 hf',
        created_at: '2026-11-20T09:00:00Z',
        parent_model_id: null,
        dataset_id: 'dataset-real-1120',
        dataset_name: 'real 11-20',
        train_steps: null,
        trained_in_studio: false,
        version: 1,
        data_mix: mix(0, 80, 20, 0, 'dataset'),
    },
];

export const LINEAGE_MODEL_IDS = Object.fromEntries(SEEDS.map((seed) => [seed.name, seed.model_id])) as Record<
    string,
    string
>;

/** The pretrained checkpoint pi05 models descend from. */
export const PI05_BASE = { id: 'lerobot/pi05_base', name: 'pi05 base', policy: 'pi05' };

const score = (evaluation_id: string, successes: number, n: number, planned = n): SchemaLineageScore => ({
    evaluation_id,
    evaluation_at: EVALUATION_AT[evaluation_id] ?? null,
    finished: n === planned,
    finished_early: false,
    successes,
    n,
    planned,
    trained_on_set: false,
});

const EVALUATION_AT: Record<string, string> = {
    'evaluation-sim-30': '2026-11-11T18:00:00Z',
    'evaluation-real-1113': '2026-11-13T15:00:00Z',
    'evaluation-smoke': '2026-11-14T08:00:00Z',
};

/** Scene sets, by key (``scene_set_origin_id``), and the evaluations on each. */
export const LINEAGE_SCENE_SETS = [
    { key: 'set-real', name: 'Real desk · bins', evaluations: 2, latest_at: '2026-11-14T08:00:00Z' },
    { key: 'set-sim', name: 'Desk twin · 30 seeds', evaluations: 1, latest_at: '2026-11-11T18:00:00Z' },
];

/** The latest score each model has on each scene set; a model left out has none there. */
const SCORES: Record<string, Record<string, SchemaLineageScore>> = {
    'set-real': {
        'sim r17': score('evaluation-real-1113', 6, 10),
        'r17 + dagger': score('evaluation-real-1113', 8, 10),
        'r17 + real': score('evaluation-smoke', 2, 3),
        'real demos': score('evaluation-real-1113', 5, 10),
    },
    'set-sim': {
        'sim r17': score('evaluation-sim-30', 21, 30),
        'sim r20': score('evaluation-sim-30', 26, 30),
        'r17 + dagger': score('evaluation-sim-30', 30, 30),
    },
};

const MEMBERS: Record<string, string[]> = {
    'evaluation-sim-30': ['sim r17', 'sim r20', 'r17 + dagger'],
    'evaluation-real-1113': ['sim r17', 'r17 + dagger', 'real demos'],
    'evaluation-smoke': ['r17 + real'],
};

const summary = (id: string, name: string, set: string, created_at: string, n: number): SchemaEvaluationSummary => {
    const models = MEMBERS[id].map((modelName) => ({
        model_id: LINEAGE_MODEL_IDS[modelName],
        backend: 'openvino' as const,
        device: 'auto',
        variant: 'original' as const,
        name: modelName,
    }));
    const setName = LINEAGE_SCENE_SETS.find(({ key }) => key === set)?.name ?? set;
    return {
        id,
        project_id: PROJECT_ID,
        name,
        scene_set_id: set,
        scene_set_origin_id: set,
        scene_set_name: setName,
        scenes: [],
        models,
        trials_per_scene: n,
        order: 'blocked',
        time_limit_s: 60,
        labels: [],
        control: { hz: 30, execution: { mode: 'sync', request_threshold: 0.5 }, grace_s: 3 } as never,
        after_trial: 'teleop',
        environment_id: 'environment-1',
        dataset_id: 'dataset-eval',
        operator: 'Max',
        notes: '',
        status: 'finished',
        created_at,
        started_at: created_at,
        n_trials: models.length * n,
        n_scored: models.length * n,
        draft_id: null,
        clone_of: null,
        finished_early: false,
        model_scores: models.map(({ model_id, name: modelName }, slot) => {
            const own = SCORES[set][modelName];
            return {
                model_id,
                slot,
                successes: own?.evaluation_id === id ? own.successes : 0,
                n: own?.evaluation_id === id ? own.n : n,
                planned: n,
                skipped: 0,
            };
        }),
    };
};

/** Newest last. */
export const LINEAGE_EVALUATIONS: SchemaEvaluationSummary[] = [
    summary('evaluation-sim-30', 'Sim · 30 seeds', 'set-sim', '2026-11-11T18:00:00Z', 30),
    summary('evaluation-real-1113', 'Real robot · Nov 13', 'set-real', '2026-11-13T15:00:00Z', 10),
    summary('evaluation-smoke', 'Smoke test', 'set-real', '2026-11-14T08:00:00Z', 3),
];

const ancestryOf = (seed: Seed): SchemaLineageNode['ancestry'] => {
    if (seed.parent_model_id) {
        return { kind: 'parent', parent_model_id: seed.parent_model_id };
    }
    if ((seed.policy ?? 'pi05') === 'pi05') {
        return { kind: 'base', base_id: PI05_BASE.id, confirmed: false, confirmed_at: null };
    }
    return { kind: 'unknown' };
};

/** The lineage with each model's latest score on ``sceneSetKey`` (the newest set when ``null``). */
export const getMockedLineage = (sceneSetKey: string | null = null): SchemaModelLineage => {
    const selected = sceneSetKey ?? LINEAGE_SCENE_SETS[0].key;
    const scores = SCORES[selected] ?? {};
    return {
        scene_sets: LINEAGE_SCENE_SETS,
        selected_scene_set: selected,
        bases: [PI05_BASE],
        nodes: SEEDS.map((seed) => ({
            policy: 'pi05',
            version: 1,
            trained_in_studio: true,
            snapshot_id: null,
            ...seed,
            ancestry: ancestryOf(seed),
            score: scores[seed.name] ?? null,
        })),
    };
};

/** The same models as the Models list has them. */
export const LINEAGE_MODELS: SchemaModel[] = SEEDS.map((seed) =>
    getMockedModel({
        id: seed.model_id,
        name: seed.name,
        policy: seed.policy ?? 'pi05',
        version: seed.version ?? 1,
        parent_model_id: seed.parent_model_id ?? null,
        dataset_id: seed.dataset_id ?? null,
        created_at: seed.created_at ?? undefined,
        project_id: PROJECT_ID,
        available_backends: ['openvino'],
    })
);

/** The placeholder dataset ``models import-dir`` and HF imports are usually linked to: nothing recorded in it. */
export const IMPORT_PLACEHOLDER_DATASET = 'bucket sort sim (model link)';

/**
 * The same tree as a project of imports would show it: long names, two imports linked to the placeholder dataset (no
 * episodes), and one model whose episode tags cannot be read (composition unknown).
 */
export const LONG_NAMES: Record<string, string> = {
    'r17 + dagger': 'pi05 r15+r25 (s26b)',
    'r17 + real': 'bucket v2 ft_r3 + dagger round 2 (SPS final)',
};

export const getMockedImportLineage = (sceneSetKey: string | null = null): SchemaModelLineage => {
    const lineage = getMockedLineage(sceneSetKey);
    return {
        ...lineage,
        nodes: lineage.nodes.map((node) => {
            if (node.name === 'real v2' || node.name === 'real 11-20 hf') {
                return {
                    ...node,
                    dataset_id: 'dataset-placeholder',
                    dataset_name: IMPORT_PLACEHOLDER_DATASET,
                    data_mix: { ...mix(0, 0, 0, 0, 'dataset') },
                };
            }
            if (node.name === 'sim r20') {
                return { ...node, dataset_name: 'bucket sim r20 · held-out seeds 2026-12-05', data_mix: null };
            }
            return { ...node, name: LONG_NAMES[node.name] ?? node.name };
        }),
    };
};
