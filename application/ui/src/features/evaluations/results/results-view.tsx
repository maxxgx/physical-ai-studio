import { useEffect, useState } from 'react';

import {
    ActionButton,
    AlertDialog,
    Button,
    ButtonGroup,
    Content,
    Dialog,
    DialogContainer,
    DialogTrigger,
    Divider,
    Heading,
    Icon,
    Item,
    Menu,
    MenuTrigger,
    Text,
} from '@geti-ui/ui';
import { Checkmark, Close, Datasets, InfoOutline, MoreMenu, Refresh } from '@geti-ui/ui/icons';
import { clsx } from 'clsx';
import { useNavigate } from 'react-router';

import { $api, fetchClient } from '../../../api/client';
import { SchemaEvaluation, SchemaEvaluationTrial, SchemaModelResult } from '../../../api/openapi-spec';
import { paths } from '../../../paths';
import { modelsUrl } from '../../models/urls';
import { useProjectId } from '../../projects/use-project';
import { evaluationInvalidates, scenePhotoUrl, useEvaluationResults } from '../api';
import { evaluationWhen, formatDuration, formatWhen, trialSeconds } from '../format';
import { jointName } from '../run/arm-card';
import { isInterrupted, sceneNumber, slotOf, trialModel, trialNumber, trialScene } from '../run/run-model';
import { ORDER_LABELS } from '../schedule';
import { ScoreDots } from '../score-dots';
import { backendLabel } from '../setup/models-card';
import { SetupLocationState } from '../setup/setup-page';
import { SlotSwatch } from '../slot-swatch';
import { TrialEditorDialog } from '../trial-editor';
import { newEvaluationUrl } from '../urls';

import classes from './results-view.module.css';

const EVALUATION = '/api/projects/{project_id}/evaluations/{evaluation_id}';

/** How often, and how many times, a missing trial still is asked for again before it reads "No preview". */
export const THUMBNAIL_RETRY = { ms: 5000, times: 24 };

const isTimeout = (evaluation: SchemaEvaluation, trial: SchemaEvaluationTrial) => {
    const timeout = evaluation.labels.find((label) => label.builtin === 'timeout');
    return timeout !== undefined && (trial.label_ids ?? []).includes(timeout.id);
};

/** How a model did: "3/3" once every planned trial ran; "1 success · 1 of 3 run" otherwise (never a rate). */
export const ModelScore = ({ trials, finishedEarly }: { trials: SchemaEvaluationTrial[]; finishedEarly: boolean }) => {
    const scored = trials.filter((trial) => trial.status === 'scored');
    const successes = scored.filter((trial) => trial.result === 'success').length;
    const planned = trials.filter((trial) => trial.status !== 'skipped').length;
    const isComplete = scored.length === planned && planned > 0 && !finishedEarly;
    return (
        <span className={classes.modelScore} data-testid='model-score'>
            {finishedEarly && <span className={classes.tag}>Finished early</span>}
            <ScoreDots successes={successes} n={scored.length} planned={planned} isFinished={isComplete} />
        </span>
    );
};

/** A trial's result as a mark, or how it ended without one. */
const ResultMark = ({ trial }: { trial: SchemaEvaluationTrial }) =>
    trial.status === 'scored' ? (
        <span className={clsx(classes.mark, trial.result === 'success' ? classes.ok : classes.fail)} aria-hidden>
            {trial.result === 'success' ? <Checkmark /> : <Close />}
        </span>
    ) : (
        <span className={clsx(classes.mark, classes.todo)} aria-hidden />
    );

/** "Success", "Fail", or what happened to a trial without a result. */
const resultText = (trial: SchemaEvaluationTrial) => {
    if (trial.status === 'scored') {
        return trial.result === 'success' ? 'Success' : 'Fail';
    }
    if (trial.status === 'skipped') {
        return 'Skipped';
    }
    if (isInterrupted(trial)) {
        return 'Stopped once';
    }
    return '—';
};

/** The still of a trial's own episode; No preview when it has none, No recording when the trial has no episode. */
export const TrialStill = ({
    evaluation,
    trial,
    size = 'small',
}: {
    evaluation: SchemaEvaluation;
    trial: SchemaEvaluationTrial;
    size?: 'small' | 'large';
}) => {
    // A still exists once the episode is saved and its recording finalized (when the session closes): until then a
    // missing one is asked for again, under a neutral tile; "No preview" only once the retries are spent.
    const freshness = `${trial.episode_index}:${trial.ended_at}:${evaluation.status}`;
    const [misses, setMisses] = useState({ freshness, count: 0 });
    const count = misses.freshness === freshness ? misses.count : 0;
    const isWaiting = Number.isInteger(count) && count > 0 && count <= THUMBNAIL_RETRY.times;
    useEffect(() => {
        if (!isWaiting) {
            return;
        }
        const timer = window.setTimeout(() => setMisses({ freshness, count: count + 0.5 }), THUMBNAIL_RETRY.ms);
        return () => window.clearTimeout(timer);
    }, [isWaiting, count, freshness]);
    if (trial.episode_index == null || !evaluation.dataset_id) {
        return <span className={clsx(classes.still, classes[size], classes.none)}>No recording</span>;
    }
    if (Math.floor(count) > THUMBNAIL_RETRY.times) {
        return <span className={clsx(classes.still, classes[size], classes.none)}>No preview</span>;
    }
    const src = fetchClient.PATH('/api/dataset/{dataset_id}/episodes/{episode_index}/thumbnail', {
        params: {
            path: { dataset_id: evaluation.dataset_id, episode_index: trial.episode_index },
            query: size === 'large' ? { width: 640, height: 480 } : { width: 160, height: 120 },
        },
    });
    // A whole count is a failed try waiting for its retry; a half one is the retry in flight.
    const tries = Math.ceil(count);
    if (count > 0 && Number.isInteger(count)) {
        return <span className={clsx(classes.still, classes[size])} data-testid='still-pending' />;
    }
    return (
        <img
            key={tries}
            className={clsx(classes.still, classes[size])}
            src={tries === 0 ? src : `${src}${src.includes('?') ? '&' : '?'}try=${tries}`}
            alt={`Trial ${trialNumber(trial.index)}`}
            onError={() => setMisses({ freshness, count: Math.floor(count) + 1 })}
        />
    );
};

/** One trial: its still, result, labels, note and how far from the start pose it started. Read only unless editable. */
const TrialSheet = ({
    evaluation,
    trial,
    onEdit,
    close,
}: {
    evaluation: SchemaEvaluation;
    trial: SchemaEvaluationTrial;
    onEdit: () => void;
    close: () => void;
}) => {
    const scene = trialScene(evaluation, trial);
    const labels = evaluation.labels.filter((label) => (trial.label_ids ?? []).includes(label.id));
    const seconds = trialSeconds(trial);
    const offset = trial.start_pose_offset;
    return (
        <Dialog size='M'>
            <Heading>Trial {trialNumber(trial.index)}</Heading>
            <Divider />
            <Content>
                <div className={classes.sheet}>
                    <TrialStill evaluation={evaluation} trial={trial} size='large' />
                    <dl className={classes.facts}>
                        <dt>Model</dt>
                        <dd>
                            <SlotSwatch slot={slotOf(evaluation, trial.model_id)} />{' '}
                            {trialModel(evaluation, trial)?.name}
                        </dd>
                        <dt>Scene</dt>
                        <dd>{`Scene ${sceneNumber(evaluation, trial.scene_id)} · ${scene?.name ?? ''}`}</dd>
                        <dt>Result</dt>
                        <dd>
                            {resultText(trial)}
                            {trial.status === 'scored' && (trial.aborts ?? 0) > 0 ? ' · Restarted' : ''}
                            {seconds !== null ? ` · ${formatDuration(seconds)}` : ''}
                        </dd>
                        <dt>Labels</dt>
                        <dd>{labels.length ? labels.map(({ name }) => name).join(', ') : '—'}</dd>
                        <dt>Note</dt>
                        <dd>{trial.notes || '—'}</dd>
                        <dt>Start</dt>
                        <dd data-testid='start-pose'>
                            {offset
                                ? `${Math.round(offset.max)}° from the start pose · ${jointName(offset.worst)}`
                                : 'Start pose · Not measured'}
                        </dd>
                    </dl>
                </div>
            </Content>
            <ButtonGroup>
                <Button variant='secondary' onPress={close}>
                    Close
                </Button>
                {trial.editable && (
                    <Button variant='accent' onPress={onEdit}>
                        Edit
                    </Button>
                )}
            </ButtonGroup>
        </Dialog>
    );
};

const controlText = (control: SchemaEvaluation['control']) =>
    `${control.hz} Hz · ${control.execution?.mode ?? 'sync'} · ${control.grace_s} s grace`;

const formatText = (model: SchemaEvaluation['models'][number]) =>
    `${backendLabel(model.backend)} · ${model.device === 'auto' ? 'Auto' : model.device}`;

const fraction = (scored: SchemaEvaluationTrial[]) =>
    `${scored.filter((trial) => trial.result === 'success').length}/${scored.length}`;

const RunSettings = ({ evaluation, robot }: { evaluation: SchemaEvaluation; robot: string }) => {
    const control = evaluation.control;
    return (
        <DialogTrigger type='popover'>
            <ActionButton isQuiet aria-label='Run settings'>
                <InfoOutline />
            </ActionButton>
            <Dialog size='S'>
                <Heading>Run settings</Heading>
                <Divider />
                <Content>
                    <dl className={classes.facts}>
                        <dt>Robot</dt>
                        <dd>{robot}</dd>
                        <dt>Trials</dt>
                        <dd>{evaluation.trials_per_scene} per model per scene</dd>
                        <dt>Order</dt>
                        <dd>{ORDER_LABELS[evaluation.order as keyof typeof ORDER_LABELS] ?? evaluation.order}</dd>
                        <dt>Time limit</dt>
                        <dd>{evaluation.time_limit_s ? `${evaluation.time_limit_s} s` : '—'}</dd>
                        <dt>Control</dt>
                        <dd>{controlText(control)}</dd>
                    </dl>
                </Content>
            </Dialog>
        </DialogTrigger>
    );
};

/** Models × scenes: each scene's photo above its column, each cell the model's trials there. */
const Grid = ({
    evaluation,
    results,
    onOpen,
}: {
    evaluation: SchemaEvaluation;
    results: SchemaModelResult[];
    onOpen: (trial: SchemaEvaluationTrial) => void;
}) => {
    const { project_id } = useProjectId();
    const trials = evaluation.trials ?? [];
    return (
        <table className={classes.grid} aria-label='Results'>
            <thead>
                <tr>
                    <th />
                    {evaluation.scenes.map((scene, index) => (
                        <th key={scene.id} className={classes.sceneHead}>
                            {scene.photo ? (
                                <img src={scenePhotoUrl(project_id, scene.photo)} alt='' />
                            ) : (
                                <span className={classes.noPhoto} />
                            )}
                            <b>Scene {index + 1}</b>
                            <span>{scene.name}</span>
                        </th>
                    ))}
                    <th className={classes.scoreHead}>Success</th>
                </tr>
            </thead>
            <tbody>
                {evaluation.models.map((model) => {
                    const own = trials.filter((trial) => trial.model_id === model.model_id);
                    const trained = results.find((result) => result.model_id === model.model_id)?.trained_on_set;
                    return (
                        <tr key={model.model_id}>
                            <th className={classes.modelHead}>
                                <span className={classes.modelName}>
                                    <SlotSwatch slot={slotOf(evaluation, model.model_id)} />
                                    {model.name}
                                </span>
                                <span className={classes.muted}>{formatText(model)}</span>
                                {trained && (
                                    <span className={classes.tag} title='Trained on recordings of this scene set'>
                                        Trained on this set
                                    </span>
                                )}
                            </th>
                            {evaluation.scenes.map((scene) => {
                                const here = own.filter((trial) => trial.scene_id === scene.id);
                                const scored = here.filter((trial) => trial.status === 'scored');
                                if (here.length === 1) {
                                    const [trial] = here;
                                    const seconds = trialSeconds(trial);
                                    return (
                                        <td key={scene.id}>
                                            <button
                                                type='button'
                                                className={classes.cell}
                                                onClick={() => onOpen(trial)}
                                            >
                                                <ResultMark trial={trial} />
                                                {trial.status === 'scored'
                                                    ? isTimeout(evaluation, trial)
                                                        ? 'Timeout'
                                                        : seconds !== null
                                                          ? formatDuration(seconds)
                                                          : ''
                                                    : resultText(trial)}
                                            </button>
                                        </td>
                                    );
                                }
                                return (
                                    <td key={scene.id}>
                                        <span className={classes.cell}>
                                            {here.map((trial) => (
                                                <button
                                                    key={trial.index}
                                                    type='button'
                                                    className={classes.markButton}
                                                    aria-label={`Trial ${trialNumber(trial.index)}`}
                                                    onClick={() => onOpen(trial)}
                                                >
                                                    <ResultMark trial={trial} />
                                                </button>
                                            ))}
                                            {fraction(scored)}
                                        </span>
                                    </td>
                                );
                            })}
                            <td>
                                <ModelScore trials={own} finishedEarly={!!evaluation.finished_early} />
                            </td>
                        </tr>
                    );
                })}
            </tbody>
        </table>
    );
};

const Trials = ({
    evaluation,
    onOpen,
}: {
    evaluation: SchemaEvaluation;
    onOpen: (trial: SchemaEvaluationTrial) => void;
}) => (
    <table className={classes.trials} aria-label='Trials'>
        <thead>
            <tr>
                <th>#</th>
                <th />
                <th>Model</th>
                <th>Scene</th>
                <th>Result</th>
                <th>Time</th>
                <th>Labels</th>
                <th>Note</th>
            </tr>
        </thead>
        <tbody>
            {(evaluation.trials ?? []).map((trial) => {
                const seconds = trialSeconds(trial);
                const labels = evaluation.labels.filter((label) => (trial.label_ids ?? []).includes(label.id));
                const scene = trialScene(evaluation, trial);
                return (
                    <tr
                        key={trial.index}
                        onClick={() => onOpen(trial)}
                        data-testid={`trial-${trialNumber(trial.index)}`}
                    >
                        <td className={classes.muted}>{trialNumber(trial.index)}</td>
                        <td>
                            <TrialStill evaluation={evaluation} trial={trial} />
                        </td>
                        <td>
                            <span className={classes.modelName}>
                                <SlotSwatch slot={slotOf(evaluation, trial.model_id)} />
                                {trialModel(evaluation, trial)?.name}
                            </span>
                        </td>
                        <td>{`Scene ${sceneNumber(evaluation, trial.scene_id)} · ${scene?.name ?? ''}`}</td>
                        <td>
                            <span
                                className={clsx(
                                    classes.result,
                                    trial.status === 'scored' &&
                                        (trial.result === 'success' ? classes.okText : classes.failText)
                                )}
                            >
                                {resultText(trial)}
                            </span>
                            {trial.status === 'scored' && (trial.aborts ?? 0) > 0 && (
                                <span className={classes.tag}>Restarted</span>
                            )}
                        </td>
                        <td className={classes.muted}>{seconds !== null ? formatDuration(seconds) : '—'}</td>
                        <td>
                            {labels.length
                                ? labels.map(({ name }) => (
                                      <span key={name} className={classes.chip}>
                                          {name}
                                      </span>
                                  ))
                                : '—'}
                        </td>
                        <td className={classes.note}>{trial.notes || '—'}</td>
                    </tr>
                );
            })}
        </tbody>
    </table>
);

/** One evaluation's results: its own scenes and settings, the models × scenes grid, and every trial. */
export const ResultsView = ({ evaluation }: { evaluation: SchemaEvaluation }) => {
    const { project_id } = useProjectId();
    const navigate = useNavigate();
    const evaluation_id = evaluation.id ?? '';
    const { data: results } = useEvaluationResults(project_id, evaluation_id);
    const { data: environments = [] } = $api.useQuery('get', '/api/projects/{project_id}/environments', {
        params: { path: { project_id } },
    });
    const [open, setOpen] = useState<SchemaEvaluationTrial | null>(null);
    const [editing, setEditing] = useState<SchemaEvaluationTrial | null>(null);
    const [isDeleting, setIsDeleting] = useState(false);
    const runAgain = $api.useMutation('post', `${EVALUATION}/run-again`);
    const remove = $api.useMutation('delete', EVALUATION, {
        meta: { invalidates: evaluationInvalidates(project_id, evaluation_id) },
    });
    const robot = environments.find(({ id }) => id === evaluation.environment_id)?.name ?? 'Robot';
    const recorded = (evaluation.trials ?? []).filter((trial) => trial.episode_index != null).length;
    const isUnfinished = evaluation.status !== 'finished';

    const onRunAgain = async () => {
        const draft = await runAgain.mutateAsync({ params: { path: { project_id, evaluation_id } } });
        const state: SetupLocationState = { sceneSetChange: draft.scene_set };
        navigate(newEvaluationUrl(project_id, { draftId: draft.id }), { state });
    };
    const onDelete = async () => {
        await remove.mutateAsync({ params: { path: { project_id, evaluation_id }, query: { recordings: 'keep' } } });
        navigate(paths.project.evaluations.index({ project_id }));
    };

    return (
        <div className={classes.page}>
            <header className={classes.header}>
                <div>
                    <h1 className={classes.title}>
                        {formatWhen(evaluationWhen(evaluation))}
                        {isUnfinished && !evaluation.finished_early && <span className={classes.tag}>Unfinished</span>}
                    </h1>
                    <span className={classes.sub}>
                        {evaluation.scene_set_name || evaluation.name} · {robot}
                        <RunSettings evaluation={evaluation} robot={robot} />
                    </span>
                </div>
                <div className={classes.actions}>
                    {evaluation.dataset_id && (
                        <Button
                            variant='secondary'
                            isQuiet
                            href={paths.project.datasets.recording({ project_id, dataset_id: evaluation.dataset_id })}
                        >
                            <Icon>
                                <Datasets />
                            </Icon>
                            <Text>Recordings · {recorded}</Text>
                        </Button>
                    )}
                    <Button
                        variant='secondary'
                        href={modelsUrl(project_id, {
                            view: 'lineage',
                            set: evaluation.scene_set_origin_id ?? evaluation.scene_set_id,
                            selected: evaluation.models[0]?.model_id,
                        })}
                    >
                        Show in lineage
                    </Button>
                    {isUnfinished ? (
                        <Button variant='accent' href={paths.project.evaluations.run({ project_id, evaluation_id })}>
                            Resume
                        </Button>
                    ) : (
                        <Button variant='secondary' onPress={() => void onRunAgain()}>
                            <Icon>
                                <Refresh />
                            </Icon>
                            <Text>Run again</Text>
                        </Button>
                    )}
                    <MenuTrigger>
                        <ActionButton isQuiet aria-label='More'>
                            <MoreMenu />
                        </ActionButton>
                        <Menu onAction={(key) => key === 'delete' && setIsDeleting(true)}>
                            <Item key='delete'>Delete…</Item>
                        </Menu>
                    </MenuTrigger>
                </div>
            </header>
            <section className={classes.card}>
                <Grid evaluation={evaluation} results={results?.models ?? []} onOpen={setOpen} />
            </section>
            <h2 className={classes.section}>
                Trials <span className={classes.muted}>{evaluation.n_scored} scored</span>
            </h2>
            <section className={classes.card}>
                <Trials evaluation={evaluation} onOpen={setOpen} />
            </section>
            <DialogContainer onDismiss={() => setOpen(null)}>
                {open !== null && (
                    <TrialSheet
                        evaluation={evaluation}
                        trial={(evaluation.trials ?? [])[open.index] ?? open}
                        close={() => setOpen(null)}
                        onEdit={() => {
                            setEditing((evaluation.trials ?? [])[open.index] ?? open);
                            setOpen(null);
                        }}
                    />
                )}
            </DialogContainer>
            <DialogContainer onDismiss={() => setEditing(null)}>
                {editing !== null && (
                    <TrialEditorDialog evaluation={evaluation} trial={editing} close={() => setEditing(null)} />
                )}
            </DialogContainer>
            <DialogContainer onDismiss={() => setIsDeleting(false)}>
                {isDeleting && (
                    <AlertDialog
                        title={`Delete ${formatWhen(evaluationWhen(evaluation))}?`}
                        variant='destructive'
                        primaryActionLabel='Delete, keep recordings'
                        cancelLabel='Cancel'
                        onPrimaryAction={() => void onDelete()}
                    >
                        {`Recordings · ${recorded}`}
                    </AlertDialog>
                )}
            </DialogContainer>
        </div>
    );
};
