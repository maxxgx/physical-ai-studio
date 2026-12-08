import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

import { type Page } from '@playwright/test';
import { HttpResponse } from 'msw';

import {
    SchemaEvaluation,
    SchemaEvaluationTrial,
    SchemaObservationMessage,
    SchemaSessionState,
} from '../src/api/openapi-spec';
import { getMockedEvaluation, getMockedEvaluationTrial, getMockedScene } from '../src/test-utils/mocks/mock-evaluation';
import { getMockedModel } from '../src/test-utils/mocks/mock-model';
import { getMockedSessionEnvironment, getMockedSessionState } from '../src/test-utils/mocks/mock-observation';
import { http } from './fixtures';

/** Sample data for the evaluation screens: one project, two pi05 models, a three-scene set. Test data only. */
export const PROJECT_ID = 'b8b28d4f-e78f-48ad-afb8-03d060178a3c';

/** Set to a folder of sample photos and camera frames (s1.jpg…, live.jpg, wrist.jpg) to see images in the shots. */
const IMAGES = process.env.SHOTS_IMG_DIR;

export const MODELS = [
    getMockedModel({
        id: 'm-s26c',
        name: 'pi05 SPS (s26c)',
        policy: 'pi05',
        parent_model_id: 'm-sim25',
        available_backends: ['openvino'],
        project_id: PROJECT_ID,
        created_at: '2026-12-04T09:00:00Z',
    }),
    getMockedModel({
        id: 'm-r15',
        name: 'pi05 r15+r25 (8k)',
        policy: 'pi05',
        parent_model_id: 'm-ft1424',
        available_backends: ['openvino'],
        project_id: PROJECT_ID,
        created_at: '2026-12-04T08:00:00Z',
    }),
    getMockedModel({
        id: 'm-sim25',
        name: 'sim_r25',
        policy: 'pi05',
        parent_model_id: 'm-sim24',
        available_backends: ['openvino'],
        project_id: PROJECT_ID,
        created_at: '2026-12-05T09:00:00Z',
    }),
    getMockedModel({
        id: 'm-ft1424',
        name: 'ft_r14_r24',
        policy: 'pi05',
        parent_model_id: 'm-ft1223',
        available_backends: ['openvino'],
        project_id: PROJECT_ID,
        created_at: '2026-12-05T08:00:00Z',
    }),
    getMockedModel({
        id: 'm-sim24',
        name: 'sim_r24',
        policy: 'pi05',
        parent_model_id: null,
        available_backends: ['openvino'],
        project_id: PROJECT_ID,
        created_at: '2026-12-05T07:00:00Z',
    }),
    getMockedModel({
        id: 'm-ft1223',
        name: 'ft_r12_r23',
        policy: 'pi05',
        parent_model_id: null,
        available_backends: ['openvino'],
        project_id: PROJECT_ID,
        created_at: '2026-12-05T06:00:00Z',
    }),
];

export const SCENES = [
    getMockedScene({
        id: 's1',
        name: 'Bracket, green bin',
        prompt: 'Put the metal bracket in the green bin',
        photo: 'p1',
        start: {
            joints: {
                shoulder_pan: 0,
                shoulder_lift: -30,
                elbow_flex: 60,
                wrist_flex: 20,
                wrist_yaw: 0,
                wrist_roll: 0,
            },
        },
    }),
    getMockedScene({
        id: 's2',
        name: 'Bracket, black bucket',
        prompt: 'Put the metal bracket in the black bucket',
        photo: 'p2',
        start: {
            joints: {
                shoulder_pan: 5,
                shoulder_lift: -28,
                elbow_flex: 58,
                wrist_flex: 18,
                wrist_yaw: 0,
                wrist_roll: 0,
            },
        },
    }),
    getMockedScene({
        id: 's3',
        name: 'CPU, red bucket',
        prompt: 'Place the CPU in the red bucket',
        photo: 'p3',
        start: {
            joints: {
                shoulder_pan: -4,
                shoulder_lift: -32,
                elbow_flex: 62,
                wrist_flex: 22,
                wrist_yaw: 0,
                wrist_roll: 0,
            },
        },
    }),
];

export const SCENE_SET = { id: 'set-desk', project_id: PROJECT_ID, name: 'Desk twin · held-out seeds', scenes: SCENES };

export const EVAL_MODELS = [
    { model_id: 'm-s26c', backend: 'openvino', device: 'GPU', variant: 'original' as const, name: 'pi05 SPS (s26c)' },
    { model_id: 'm-r15', backend: 'openvino', device: 'GPU', variant: 'original' as const, name: 'pi05 r15+r25 (8k)' },
];

export const LABELS = [
    { id: 'l-w', name: 'Wrong box', color: 'gray' as const, key: 'w', builtin: null },
    { id: 'l-x', name: 'Dropped', color: 'gray' as const, key: 'x', builtin: null },
    { id: 'l-h', name: 'Human touch', color: 'gray' as const, key: 'h', builtin: null },
    { id: 'l-o', name: 'Wrong object', color: 'gray' as const, key: 'o', builtin: null },
    { id: 'l-g', name: 'Regrasp', color: 'gray' as const, key: 'g', builtin: null },
    { id: 'l-t', name: 'Timeout', color: 'gray' as const, key: null, builtin: 'timeout' as const },
];

const PLAN: [string, string][] = [
    ['m-s26c', 's1'],
    ['m-r15', 's1'],
    ['m-r15', 's2'],
    ['m-s26c', 's2'],
    ['m-s26c', 's3'],
    ['m-r15', 's3'],
];
const DURATIONS = [42, 60, 51, 29, 23, 27];
const RESULTS: ('success' | 'fail')[] = ['success', 'fail', 'success', 'success', 'success', 'success'];

const at = (base: string, seconds: number) => new Date(Date.parse(base) + seconds * 1000).toISOString();

/** The run of 7 Dec, 21:00 with its first ``done`` trials scored. */
export const runEvaluation = (
    done: number,
    {
        id = 'e-7dec',
        startedAt = '2026-12-07T21:00:00Z',
        environment = 'env-sim',
        extra = {},
    }: { id?: string; startedAt?: string; environment?: string; extra?: Partial<SchemaEvaluation> } = {}
): SchemaEvaluation => {
    const trials: SchemaEvaluationTrial[] = PLAN.map(([model_id, scene_id], index) => {
        const scene = SCENES.find(({ id: sceneId }) => sceneId === scene_id);
        const start = at(startedAt, index * 120);
        return getMockedEvaluationTrial({
            index,
            model_id,
            scene_id,
            prompt: scene?.prompt ?? '',
            ...(index < done
                ? {
                      status: 'scored',
                      result: RESULTS[index],
                      attempt: 1,
                      episode_index: index,
                      started_at: start,
                      ended_at: at(start, DURATIONS[index]),
                      label_ids: index === 1 ? ['l-t'] : [],
                      ended_by: index === 1 ? ('time_limit' as const) : ('operator' as const),
                      notes: index === 0 ? 'Slow approach, one regrasp' : '',
                      editable: index === done - 1,
                  }
                : {}),
        });
    });
    return getMockedEvaluation({
        id,
        project_id: PROJECT_ID,
        name: 'Desk twin · held-out seeds',
        scene_set_id: SCENE_SET.id,
        scene_set_origin_id: SCENE_SET.id,
        scene_set_name: SCENE_SET.name,
        scenes: SCENES,
        models: EVAL_MODELS,
        labels: LABELS,
        environment_id: environment,
        dataset_id: `dataset-${id}`,
        time_limit_s: 60,
        control: { hz: 15, execution: { mode: 'sync', request_threshold: 0.5 }, grace_s: 3 } as never,
        status: done >= PLAN.length ? 'finished' : 'running',
        created_at: startedAt,
        started_at: startedAt,
        trials,
        ...extra,
    });
};

export const ENVIRONMENTS = [
    {
        id: 'env-sim',
        name: 'reBot desk twin (photoreal sim)',
        robots: [{ robot_id: 'robot-sim', tele_operator: { type: 'none' } }],
        cameras: [],
    },
    {
        id: 'env-real',
        name: 'reBot desk (real)',
        robots: [{ robot_id: 'robot-real', tele_operator: { type: 'none' } }],
        cameras: [],
    },
];

const CAMERAS = [
    { camera_id: 'cam-overview', key: 'overview', name: 'overview', width: 640, height: 480 },
    { camera_id: 'cam-gripper', key: 'gripper', name: 'gripper', width: 640, height: 480 },
];

export const sessionState = (overrides: Partial<SchemaSessionState> = {}, real = false): SchemaSessionState =>
    getMockedSessionState({
        environment: getMockedSessionEnvironment({
            environment_id: real ? 'env-real' : 'env-sim',
            name: real ? 'reBot desk (real)' : 'reBot desk twin (sim)',
            robot_id: real ? 'robot-real' : 'robot-sim',
            cameras: CAMERAS,
        }),
        ...overrides,
    });

export const loadedModel = (model_id: string) => ({
    model_id,
    name: EVAL_MODELS.find((model) => model.model_id === model_id)?.name ?? model_id,
    backend: 'openvino',
    device: 'GPU',
    variant: 'original' as const,
    tasks: [],
    resolved_device: 'GPU',
});

const image = (name: string) => {
    const file = IMAGES ? join(IMAGES, name) : null;
    return file && existsSync(file) ? readFileSync(file) : null;
};

/** One binary observation frame: ``[u32 header length][header JSON][jpeg bytes…]``, as the session sends it. */
const observationFrame = (observation: Partial<SchemaObservationMessage>, real: boolean) => {
    const jpegs = CAMERAS.flatMap(({ key }) => {
        const bytes = image(key === 'overview' ? (real ? 'rlive.jpg' : 'live.jpg') : real ? 'rwrist.jpg' : 'wrist.jpg');
        return bytes === null ? [] : [{ key, bytes }];
    });
    const header = Buffer.from(
        JSON.stringify({
            type: 'observation',
            timestamp: Date.now() / 1000,
            state: null,
            action: null,
            ...observation,
            frames: jpegs.map(({ key, bytes }) => ({ key, timestamp: Date.now() / 1000, size: bytes.length })),
        })
    );
    const length = Buffer.alloc(4);
    length.writeUInt32BE(header.length);
    return Buffer.concat([length, header, ...jpegs.map(({ bytes }) => bytes)]);
};

/** The session socket: the state given, every command acknowledged, camera frames (and readings) every 200 ms. */
export const routeSession = async (
    page: Page,
    state: SchemaSessionState,
    { observation = {}, real = false }: { observation?: Partial<SchemaObservationMessage>; real?: boolean } = {}
) => {
    await page.routeWebSocket('**/api/jobs/ws', () => {});
    await page.routeWebSocket(/\/api\/projects\/[^/]+\/runtime\/ws/, (socket) => {
        socket.send(JSON.stringify({ type: 'state', data: state }));
        socket.onMessage((message) => {
            const command = JSON.parse(String(message)) as { request_id: string };
            socket.send(JSON.stringify({ type: 'ack', request_id: command.request_id, ok: true }));
            socket.send(JSON.stringify({ type: 'state', data: state }));
        });
        const timer = setInterval(() => {
            try {
                socket.send(observationFrame(observation, real));
            } catch {
                clearInterval(timer);
            }
        }, 200);
    });
};

/** Photos by id: p1–p3 the scene photos, t* trial thumbnails. */
export const routeImages = async (page: Page) => {
    await page.route(/\/api\/projects\/[^/]+\/scene-photos\/([^/?]+)/, async (route) => {
        const id = /scene-photos\/([^/?]+)/.exec(route.request().url())?.[1] ?? '';
        const bytes = image(`${{ p1: 's1', p2: 's2', p3: 's3' }[id] ?? id}.jpg`);
        return bytes ? route.fulfill({ body: bytes, contentType: 'image/jpeg' }) : route.fulfill({ status: 404 });
    });
    await page.route(/\/thumbnail/, async (route) => {
        const episode = Number(/episodes\/(\d+)/.exec(route.request().url())?.[1] ?? 0);
        const bytes = image(`v0${(episode % 6) + 1}.jpg`);
        return bytes ? route.fulfill({ body: bytes, contentType: 'image/jpeg' }) : route.fulfill({ status: 404 });
    });
};

const json = (body: unknown): never => HttpResponse.json(body as never) as never;

/** What every page asks for besides its own data: settings, the project, and nothing running in the background. */
export const baseHandlers = () => [
    http.get('/api/settings', () => json({ hotkeys: { bindings: {} } })),
    http.get('/api/projects', () => json([{ id: PROJECT_ID, name: 'Bucket sort', datasets: [] }])),
    http.get('/api/projects/{project_id}', () => json({ id: PROJECT_ID, name: 'Bucket sort', datasets: [] })),
    http.get('/api/projects/{project_id}/models', () => json(MODELS)),
    http.get('/api/projects/{project_id}/environments', () => json(ENVIRONMENTS)),
    http.get('/api/projects/{project_id}/environments/{environment_id}', ({ params }) =>
        json({
            ...(ENVIRONMENTS.find(({ id }) => id === params.environment_id) ?? ENVIRONMENTS[0]),
            robots: [],
            cameras: [],
        })
    ),
    http.get('/api/projects/{project_id}/scene-sets', () => json([SCENE_SET])),
    http.get('/api/projects/{project_id}/scene-sets/{scene_set_id}', () => json(SCENE_SET)),
    http.get('/api/projects/{project_id}/robots/{robot_id}', ({ params }) =>
        json({ id: params.robot_id, name: 'reBot', type: params.robot_id === 'robot-sim' ? 'sim_arm' : 'real_arm' })
    ),
    http.get('/api/robots/catalog', () =>
        json([
            { type: 'sim_arm', simulation: { profile: 'rebot_b601' } },
            { type: 'real_arm', simulation: null },
        ])
    ),
    http.get('/api/system/devices/inference', () => json([])),
    http.get('/api/simulation', () => json([])),
    http.get(
        '/api/simulation/events',
        () => new HttpResponse('', { headers: { 'Content-Type': 'text/event-stream' } }) as never
    ),
    http.get('/api/projects/{project_id}/simulations', () => json([])),
    http.get('/api/jobs', () => json([])),
];
