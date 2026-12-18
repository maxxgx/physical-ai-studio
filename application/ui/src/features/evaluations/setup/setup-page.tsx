import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { Breadcrumbs, Item, Loading, Picker } from '@geti-ui/ui';
import { Copy } from '@geti-ui/ui/icons';
import { clsx } from 'clsx';
import { useLocation, useNavigate, useSearchParams } from 'react-router';
import { v4 as uuidv4 } from 'uuid';

import { $api } from '../../../api/client';
import {
    SchemaDraftProblem,
    SchemaEnvironmentOutput,
    SchemaEvaluation,
    SchemaModel,
    SchemaScene,
    SchemaSceneSet,
    SchemaSceneSetChange,
} from '../../../api/openapi-spec';
import { paths } from '../../../paths';
import { useProjectId } from '../../projects/use-project';
import { useOptionalRuntimeSession } from '../../runtime-session/runtime-session-provider';
import { errorCode, errorMessage, evaluationInvalidates, useEvaluation, useEvaluations } from '../api';
import { evaluationWhen, formatWhen } from '../format';
import { labelKeyClash, labelNameClash } from '../run-keys';
import { newEvaluationUrl, readDraftId, readEditId, readModelIds, withDraftId } from '../urls';
import { useOptionalWorkspaceRobot, WorkspaceHeader } from '../workspace/evaluate-workspace';
import { LabelsCard } from './labels-card';
import { draftModel, MAX_MODELS, ModelsCard, problemsFor } from './models-card';
import { ScenesCard, useDraftScenes } from './scenes-card';
import { SubmittedDraft } from './submitted-draft';
import { SummaryCard } from './summary-card';
import { DraftBody, DraftState, useEvaluationDraft } from './use-evaluation-draft';

import classes from './setup-page.module.css';

const DRAFTS = '/api/projects/{project_id}/evaluation-drafts/{draft_id}';
const EVALUATION = '/api/projects/{project_id}/evaluations/{evaluation_id}';
const EVALUATION_SETUP = '/api/projects/{project_id}/evaluations/{evaluation_id}/setup';

/** Convert an existing evaluation into an editable DraftBody for in-place editing. */
export const evaluationToDraftBody = (evaluation: SchemaEvaluation): DraftBody => {
    const devices = new Set(evaluation.models.map((m) => m.device));
    const sharedDevice = devices.size === 1 ? ([...devices][0] ?? 'auto') : 'auto';
    const sharedExec = evaluation.control?.execution;
    return {
        models: evaluation.models.map((m) => ({
            model_id: m.model_id,
            backend: m.backend,
            variant: m.variant ?? 'original',
            device: m.device === sharedDevice ? null : m.device,
            color: m.color ?? null,
            execution: m.execution && JSON.stringify(m.execution) !== JSON.stringify(sharedExec) ? m.execution : null,
        })),
        device: sharedDevice,
        scenes: { source: 'snapshot', evaluation_id: evaluation.id ?? '' },
        environment_id: evaluation.environment_id ?? null,
        trials_per_scene: evaluation.trials_per_scene,
        order: evaluation.order,
        time_limit_s: evaluation.time_limit_s ?? null,
        labels: evaluation.labels
            .filter((lbl) => lbl.builtin !== 'timeout')
            .map((lbl) => ({ name: lbl.name, color: lbl.color, key: lbl.key ?? null })),
        control: evaluation.control,
        multi_eval: evaluation.multi_eval ?? null,
        clone_of: null,
        notes: evaluation.notes ?? '',
    };
};

/** What Run again hands setup along with the draft: how the scene set changed since that run. */
export interface SetupLocationState {
    sceneSetChange?: SchemaSceneSetChange;
}

/** A new setup: the models it was opened with, in pick order; no robot (only the operator picks one). */
export const seedBody = (models: SchemaModel[], modelIds: string[]): DraftBody => ({
    models: modelIds
        .map((id) => models.find((model) => model.id === id))
        .filter((model): model is SchemaModel => model !== undefined)
        .slice(0, MAX_MODELS)
        .map(draftModel),
    device: 'auto',
    scenes: null,
    environment_id: null,
    trials_per_scene: 1,
    order: 'blocked',
    time_limit_s: 60,
    labels: [],
    control: { hz: 30, execution: { mode: 'sync', request_threshold: 0.5 }, grace_s: 3 } as DraftBody['control'],
    multi_eval: null,
    clone_of: null,
    notes: '',
});

/** Why Start is off, from what is on screen (the server says the rest when Start is pressed). */
const whyNotStartable = (body: DraftBody, models: SchemaModel[], sceneCount: number): string | null => {
    const picked = body.models ?? [];
    if (picked.length === 0) {
        return 'Add a model';
    }
    if (picked.length > MAX_MODELS) {
        return `Up to ${MAX_MODELS} models`;
    }
    const noExport = picked.find(
        ({ model_id }) => (models.find((model) => model.id === model_id)?.available_backends.length ?? 0) === 0
    );
    if (noExport) {
        return `${models.find((model) => model.id === noExport.model_id)?.name ?? 'A model'} has no export`;
    }
    if (sceneCount === 0) {
        return 'Pick a scene set';
    }
    if (!body.environment_id) {
        return 'Pick a robot';
    }
    const labels = body.labels ?? [];
    const clash = labels.find((label) => labelKeyClash(label, labels) || labelNameClash(label, labels));
    return clash ? (labelKeyClash(clash, labels) ?? labelNameClash(clash, labels)) : null;
};

const sceneKey = (scenes: SchemaScene[]) =>
    JSON.stringify(scenes.map(({ name, prompt, photo, start }) => [name, prompt, photo, start ?? null]));

/** How the set a copied run came from changed since: its scenes then and now (a pose-only change counts). */
const compareScenes = (
    copied: SchemaEvaluation | undefined,
    set: SchemaSceneSet | undefined
): SchemaSceneSetChange | null =>
    copied === undefined
        ? null
        : {
              changed: set === undefined || sceneKey(copied.scenes) !== sceneKey(set.scenes),
              as_run: copied.scenes.length,
              now: set?.scenes.length ?? null,
          };

/** Which parts of a setup differ between two bodies, by the names Setup shows them under. */
export const changedParts = (before: DraftBody, after: DraftBody) => {
    const names: Record<string, string> = {
        models: 'models',
        scenes: 'scenes',
        environment_id: 'robot',
        labels: 'labels',
    };
    const keys = new Set([...Object.keys(before), ...Object.keys(after)] as (keyof DraftBody)[]);
    const parts = new Set<string>();
    for (const key of keys) {
        if (JSON.stringify(before[key] ?? null) !== JSON.stringify(after[key] ?? null)) {
            parts.add(names[key] ?? 'run settings');
        }
    }
    return [...parts];
};

const problemsOf = (error: unknown): SchemaDraftProblem[] | null =>
    typeof error === 'object' && error !== null && 'problems' in error && Array.isArray(error.problems)
        ? (error.problems as SchemaDraftProblem[])
        : null;

const RunSettings = ({ body, from }: { body: DraftBody; from: SchemaEvaluation | undefined }) => {
    const control = body.control;
    if (!body.clone_of || !control) {
        return null;
    }
    return (
        <span className={classes.runSettings} title={`Copied from ${formatWhen(from ? evaluationWhen(from) : null)}`}>
            <Copy width={14} height={14} aria-hidden />
            {`Runs at ${control.hz} Hz · ${control.execution?.mode ?? 'sync'} · ${control.grace_s} s grace`}
        </span>
    );
};

const useCopiedEvaluation = (project_id: string, body: DraftBody | null) =>
    $api.useQuery(
        'get',
        EVALUATION,
        { params: { path: { project_id, evaluation_id: body?.clone_of ?? '' } } },
        { enabled: !!body?.clone_of }
    ).data;

/** Default task prompt from the first picked model's training dataset (if any). */
const useModelsDefaultPrompt = (body: DraftBody, models: SchemaModel[]): string | undefined => {
    const datasetId = useMemo(() => {
        for (const choice of body.models ?? []) {
            const ds = models.find((m) => m.id === choice.model_id)?.dataset_id;
            if (ds) {
                return ds;
            }
        }
        return undefined;
    }, [body.models, models]);
    const { data: dataset } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}',
        { params: { path: { dataset_id: datasetId ?? '' } } },
        { enabled: datasetId !== undefined }
    );
    const task = dataset?.default_task?.trim();
    return task || undefined;
};

const EnvironmentCard = ({
    body,
    environments,
    problems,
    update,
    sessionConnected,
}: {
    body: DraftBody;
    environments: SchemaEnvironmentOutput[];
    problems: SchemaDraftProblem[];
    update: (change: (body: DraftBody) => DraftBody) => void;
    sessionConnected?: boolean;
}) => {
    const selected = environments.find(({ id }) => id === body.environment_id);
    const robotProblem = problemsFor(problems, 'environment_id').find((item) => item.code !== 'no_environment');
    const isEmpty = !body.environment_id;
    const robotsCount = selected?.robots?.length ?? 0;
    const camerasCount = selected?.cameras?.length ?? 0;
    const hasLeader = (selected?.robots ?? []).some((robot) => robot.tele_operator.type === 'robot');

    return (
        <section className={clsx(classes.card, classes.envCard)} data-empty={isEmpty} aria-label='Environment'>
            <div className={classes.cardHead}>
                <h3 className={classes.cardTitle}>Environment</h3>
                <span className={classes.envBadge} data-tone={isEmpty ? 'warn' : 'ok'}>
                    {sessionConnected ? 'Connected · holding' : selected ? 'Selected' : 'Required'}
                </span>
                {selected && (
                    <span className={classes.muted}>
                        {robotsCount > 0 ? `${robotsCount} robot${robotsCount === 1 ? '' : 's'}` : null}
                        {robotsCount > 0 && camerasCount > 0 ? ' · ' : null}
                        {camerasCount > 0 ? `${camerasCount} camera${camerasCount === 1 ? '' : 's'}` : null}
                    </span>
                )}
            </div>
            <Picker
                aria-label='Robot'
                width='100%'
                placeholder='Pick a robot environment…'
                items={environments}
                selectedKey={body.environment_id ?? null}
                onSelectionChange={(key) =>
                    key !== null && update((current) => ({ ...current, environment_id: String(key) }))
                }
                validationState={robotProblem ? 'invalid' : undefined}
                errorMessage={robotProblem?.message}
            >
                {(environment) => <Item key={environment.id}>{environment.name}</Item>}
            </Picker>
            {selected ? (
                hasLeader && (
                    <div className={classes.envMeta}>
                        <span>Leader arm configured (optional manual control)</span>
                    </div>
                )
            ) : (
                <div className={classes.envMeta}>
                    Pick the robot environment you want to evaluate on before starting.
                </div>
            )}
        </section>
    );
};

const DraftEditor = ({
    draft,
    draftId,
    models,
    editEvaluation,
}: {
    draft: DraftState & { body: DraftBody };
    draftId: string;
    models: SchemaModel[];
    /** When set, saves changes directly to this existing evaluation (keeping completed trials intact). */
    editEvaluation?: SchemaEvaluation;
}) => {
    const { project_id } = useProjectId();
    const navigate = useNavigate();
    const location = useLocation();
    const { body, problems, update, flush, setProblems, saveError } = draft;
    const { data: environments = [] } = $api.useQuery('get', '/api/projects/{project_id}/environments', {
        params: { path: { project_id } },
    });
    const { data: evaluations = [] } = useEvaluations(project_id);
    const { scenes, snapshot, sceneSets } = useDraftScenes(project_id, body);
    const defaultPrompt = useModelsDefaultPrompt(body, models);
    const copied = useCopiedEvaluation(project_id, body);
    const originSetId = copied?.scene_set_origin_id ?? copied?.scene_set_id ?? snapshot?.scene_set_id ?? null;
    // Run again says how the set changed; opened again later, the two scene lists say it.
    const sceneSetChange =
        (location.state as SetupLocationState | null)?.sceneSetChange ??
        compareScenes(
            copied,
            sceneSets.find(({ id }) => id === originSetId)
        );
    const workspaceRobot = useOptionalWorkspaceRobot();
    const runtimeSession = useOptionalRuntimeSession();
    const sessionConnected = runtimeSession?.state?.environment != null;

    // Keep any already-connected workspace robot synced when the user switches environment in Setup.
    // Don't auto-connect an unloaded robot just by visiting Setup; only preserve/follow an active session
    // (e.g. when returning from Scene Set setup so the follower arm keeps holding torque).
    useEffect(() => {
        if (workspaceRobot && workspaceRobot.environmentId !== null && body.environment_id) {
            if (workspaceRobot.environmentId !== body.environment_id) {
                workspaceRobot.setEnvironmentId(body.environment_id);
            }
        }
    }, [workspaceRobot, body.environment_id]);
    const start = $api.useMutation('post', `${DRAFTS}/start`);
    const updateSetup = $api.useMutation('put', EVALUATION_SETUP, {
        meta: {
            awaits: editEvaluation?.id ? evaluationInvalidates(project_id, editEvaluation.id) : [],
        },
    });
    const starting = useRef(false);
    // Back from the scene editor with the set just saved: that set, picked by the operator there.
    const [search, setSearch] = useSearchParams();
    const savedSet = search.get('set');
    useEffect(() => {
        if (savedSet !== null) {
            update((current) => ({ ...current, scenes: { source: 'set', scene_set_id: savedSet } }));
            const next = new URLSearchParams(search);
            next.delete('set');
            setSearch(next, { replace: true });
        }
    }, [savedSet, search, setSearch, update]);
    const [startError, setStartError] = useState<string | null>(null);
    const why = whyNotStartable(body, models, scenes.length);
    // Beside Start, briefly: why the last save or Start failed. Start stays pressable: it saves again first.
    const notice = why === null ? (saveError !== null ? `Not saved · ${saveError}` : startError) : null;
    const newestFirst = useMemo(
        () => evaluations.toSorted((a, b) => (evaluationWhen(b) ?? '').localeCompare(evaluationWhen(a) ?? '')),
        [evaluations]
    );

    const onStart = async () => {
        // One Start/Save per press, however fast the clicks; the draft id makes a repeat return the same evaluation.
        if (starting.current || whyNotStartable(body, models, scenes.length) !== null) {
            return;
        }
        starting.current = true;
        setStartError(null);
        try {
            if (editEvaluation?.id) {
                const updated = await updateSetup.mutateAsync({
                    params: { path: { project_id, evaluation_id: editEvaluation.id } },
                    body,
                });
                const hasPending = (updated.trials ?? []).some((t) => t.status === 'pending');
                navigate(
                    hasPending
                        ? paths.project.evaluations.run({ project_id, evaluation_id: editEvaluation.id })
                        : paths.project.evaluations.show({ project_id, evaluation_id: editEvaluation.id })
                );
                return;
            }
            // Start only the setup on screen: an edit the server has not acknowledged would start an older draft.
            const body_hash = await flush();
            if (body_hash === null) {
                setStartError('Not saved yet · try again');
                starting.current = false;
                return;
            }
            const evaluation = await start.mutateAsync({
                params: { path: { project_id, draft_id: draftId } },
                body: { body_hash },
            });
            navigate(paths.project.evaluations.run({ project_id, evaluation_id: evaluation.id ?? '' }));
        } catch (error) {
            if (!editEvaluation && errorCode(error) === 'draft_consumed') {
                // Used by an evaluation since deleted: this draft never starts again; Duplicate makes a new one.
                draft.markConsumed();
                starting.current = false;
                return;
            }
            if (!editEvaluation && errorCode(error) === 'draft_changed') {
                // Saved elsewhere since (another tab): take the server's setup, say what changed, start nothing.
                const changed = await draft.reload();
                const parts = changed === null ? [] : changedParts(changed.before, changed.after);
                setStartError(parts.length > 0 ? `Changed elsewhere · ${parts.join(', ')}` : 'Changed elsewhere');
                starting.current = false;
                return;
            }
            const refused = problemsOf(error);
            if (refused !== null) {
                setProblems(refused);
            }
            setStartError(
                refused?.[0]?.message ??
                    errorMessage(error, editEvaluation ? 'Could not save changes' : 'The evaluation did not start')
            );
            starting.current = false;
        }
    };

    return (
        <div className={classes.grid}>
            <div className={classes.column}>
                <EnvironmentCard
                    body={body}
                    environments={environments}
                    problems={problems}
                    update={update}
                    sessionConnected={sessionConnected}
                />
                <ModelsCard body={body} models={models} problems={problems} update={update} />
                <ScenesCard
                    project_id={project_id}
                    body={body}
                    problems={problems}
                    update={update}
                    returnTo={
                        editEvaluation?.id
                            ? newEvaluationUrl(project_id, { editId: editEvaluation.id })
                            : newEvaluationUrl(project_id, { draftId })
                    }
                    defaultPrompt={defaultPrompt}
                    change={sceneSetChange}
                    originSetId={originSetId}
                />
                <LabelsCard body={body} problems={problems} evaluations={newestFirst} update={update} />
            </div>
            <SummaryCard
                body={body}
                models={models}
                scenes={scenes}
                sceneCount={scenes.length}
                update={update}
                why={why}
                notice={notice}
                isStarting={start.isPending || updateSetup.isPending}
                onStart={() => void onStart()}
                submitLabel={editEvaluation ? 'Save changes' : 'Start evaluation'}
                runSettings={<RunSettings body={body} from={copied} />}
            />
        </div>
    );
};

const SetupForExisting = ({ evaluationId, models }: { evaluationId: string; models: SchemaModel[] }) => {
    const { project_id } = useProjectId();
    const { data: evaluation, isPending } = useEvaluation(project_id, evaluationId);
    const [body, setBody] = useState<DraftBody | null>(null);
    const [problems, setProblems] = useState<SchemaDraftProblem[]>([]);
    const seededId = useRef<string | null>(null);

    useEffect(() => {
        if (evaluation && seededId.current !== evaluation.id) {
            seededId.current = evaluation.id ?? evaluationId;
            setBody(evaluationToDraftBody(evaluation));
        }
    }, [evaluation, evaluationId]);

    const update = useCallback((change: (current: DraftBody) => DraftBody) => {
        setProblems([]);
        setBody((current) => (current ? change(current) : current));
    }, []);

    if (isPending || !evaluation || body === null) {
        return <Loading mode='inline' />;
    }

    const localDraft: DraftState & { body: DraftBody } = {
        body,
        problems,
        submittedEvaluationId: null,
        isConsumed: false,
        saveError: null,
        update,
        flush: async () => '',
        reload: async () => null,
        setProblems,
        markConsumed: () => undefined,
    };

    const scoredCount = evaluation.n_scored ?? 0;
    return (
        <>
            <div className={classes.top}>
                <h1 className={classes.title}>Edit evaluation</h1>
                <span className={classes.chip}>
                    {scoredCount > 0
                        ? `${scoredCount} scored trial${scoredCount === 1 ? '' : 's'} will be kept`
                        : 'No trials scored yet'}
                </span>
            </div>
            <DraftEditor draft={localDraft} draftId='' models={models} editEvaluation={evaluation} />
        </>
    );
};

const SetupForDraft = ({
    draftId,
    isNew,
    seed,
    models,
}: {
    draftId: string;
    isNew: boolean;
    seed: () => DraftBody;
    models: SchemaModel[];
}) => {
    const { project_id } = useProjectId();
    const navigate = useNavigate();
    const draft = useEvaluationDraft(project_id, draftId, { seed, isNew });
    const put = $api.useMutation('put', DRAFTS);
    const { body } = draft;
    const copied = useCopiedEvaluation(project_id, body);

    const duplicate = async () => {
        if (body === null) {
            return;
        }
        // A changed plan is a new Start: the copy gets an id of its own.
        const id = uuidv4();
        await put.mutateAsync({ params: { path: { project_id, draft_id: id } }, body });
        navigate(newEvaluationUrl(project_id, { draftId: id }));
    };

    if (body === null) {
        return <Loading mode='inline' />;
    }
    return (
        <>
            <div className={classes.top}>
                <h1 className={classes.title}>New evaluation</h1>
                {body.clone_of && (
                    <span className={classes.chip} title='Same models, order, repeats, time limit, labels and scenes'>
                        <Copy width={13} height={13} aria-hidden />
                        Copied from {formatWhen(copied ? evaluationWhen(copied) : null)}
                    </span>
                )}
            </div>
            {draft.submittedEvaluationId !== null || draft.isConsumed ? (
                <SubmittedDraft
                    body={body}
                    models={models}
                    evaluationId={draft.submittedEvaluationId}
                    onDuplicate={() => void duplicate()}
                />
            ) : (
                <DraftEditor draft={{ ...draft, body }} draftId={draftId} models={models} />
            )}
        </>
    );
};

/**
 * ``/evaluations/new``: a new evaluation's setup, kept as a server draft named by ``?draft=``. Opened without one
 * (from Models, ``?models=`` in pick order, or New evaluation), it takes a new id at once and keeps it in the address.
 */
export const SetupPage = () => {
    const { project_id } = useProjectId();
    const [search, setSearch] = useSearchParams();
    const { data: models } = $api.useSuspenseQuery('get', '/api/projects/{project_id}/models', {
        params: { path: { project_id } },
    });
    const urlDraftId = readDraftId(search);
    const editId = readEditId(search);
    const [created] = useState(() =>
        urlDraftId === null && editId === null ? { id: uuidv4(), modelIds: readModelIds(search) } : null
    );
    const draftId = urlDraftId ?? created?.id ?? '';
    const isNew = created !== null && draftId === created.id;
    const seed = useCallback(() => seedBody(models, created?.modelIds ?? []), [models, created]);

    useEffect(() => {
        if (urlDraftId === null && editId === null && created !== null) {
            setSearch(withDraftId(search, created.id), { replace: true });
        }
    }, [urlDraftId, editId, created, search, setSearch]);

    const workspaceRobot = useOptionalWorkspaceRobot();
    const runtimeSession = useOptionalRuntimeSession();
    const isConnected = runtimeSession?.state?.environment != null;
    const backHref = editId
        ? paths.project.evaluations.show({ project_id, evaluation_id: editId })
        : paths.project.evaluations.index({ project_id });

    return (
        <>
            {workspaceRobot !== null && (
                <WorkspaceHeader
                    backHref={backHref}
                    title={editId ? 'Edit evaluation' : 'New evaluation'}
                    subtitle={isConnected ? 'Robot connected · holding pose' : undefined}
                />
            )}
            <div className={classes.page}>
                <div className={classes.wrap}>
                    <Breadcrumbs>
                        <Item key='evaluations' href={paths.project.evaluations.index({ project_id })}>
                            Evaluations
                        </Item>
                        <Item key={editId ? 'edit' : 'new'}>{editId ? 'Edit' : 'New'}</Item>
                    </Breadcrumbs>
                    {editId ? (
                        <SetupForExisting key={editId} evaluationId={editId} models={models} />
                    ) : (
                        <SetupForDraft key={draftId} draftId={draftId} isNew={isNew} seed={seed} models={models} />
                    )}
                </div>
            </div>
        </>
    );
};
