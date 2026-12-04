import { useEffect, useRef, useState } from 'react';

import { Button, Flex, Heading, Link, Loading, Text, toast } from '@geti-ui/ui';
import { LinkOut } from '@geti-ui/ui/icons';
import { clsx } from 'clsx';

import { $api } from '../../../api/client';
import {
    SchemaEvaluation,
    SchemaEvaluationResults,
    SchemaEvaluationTrial,
    SchemaModelSceneResult,
} from '../../../api/openapi-spec';
import { paths } from '../../../paths';
import { INFERENCE_BACKENDS } from '../../models/inference-backends';
import { useProjectId } from '../../projects/use-project';
import { useOptionalRuntimeSession } from '../../runtime-session/runtime-session-provider';
import { useEvaluationResults } from '../api';
import { LabelChip, LabelTag } from '../label-chip';
import { labelsOf, resultLabel } from '../labels';
import { trialNumber } from '../run/trial-phase';
import { ScenePhoto } from '../scene-photo';
import { EditTrialButton } from '../trial-editor';

import shared from '../evaluations.module.css';
import classes from './results.module.css';

/** What a cell and an overall share: scored, successes, the rate and its interval, aborted, label counts. */
type SchemaSuccessStats = Omit<SchemaModelSceneResult, 'model_id' | 'scene_id'>;

const backendLabel = (backend: string | undefined) =>
    backend === undefined ? '' : (INFERENCE_BACKENDS[backend]?.label ?? backend);

const percent = (value: number | null | undefined) => (value == null ? '—' : `${Math.round(value * 100)}%`);

/** "80% · 4/5" over "95% CI 38–96%"; "— · n=0" when nothing is scored. */
export const formatRate = (stats: Pick<SchemaSuccessStats, 'n' | 'successes' | 'success_rate'>) =>
    stats.n === 0 ? '— · n=0' : `${percent(stats.success_rate)} · ${stats.successes}/${stats.n}`;

export const formatInterval = (stats: Pick<SchemaSuccessStats, 'n' | 'ci_low' | 'ci_high'>) =>
    stats.n === 0 || stats.ci_low == null || stats.ci_high == null
        ? null
        : `95% CI ${Math.round(stats.ci_low * 100)}–${Math.round(stats.ci_high * 100)}%`;

/**
 * The model or models with the highest observed rate, only once every planned trial is scored (a complete,
 * matched schedule). More than one means a tie: no winner.
 */
export const highestObserved = (results: SchemaEvaluationResults): string[] => {
    const complete = results.models.every((model) => model.n === model.planned && model.planned > 0);
    if (!complete || results.models.length < 2) {
        return [];
    }
    const best = Math.max(...results.models.map((model) => model.success_rate ?? 0));
    return results.models.filter((model) => (model.success_rate ?? 0) === best).map((model) => model.model_id);
};

type Selection = { model_id: string; scene_id: string | null };

const RateCell = ({
    stats,
    isSelected,
    onSelect,
    label,
    extra,
}: {
    stats: SchemaSuccessStats;
    isSelected: boolean;
    onSelect: () => void;
    label: string;
    extra?: string | null;
}) => {
    const interval = formatInterval(stats);
    return (
        <button
            type='button'
            className={clsx(classes.cell, isSelected && classes.selected, stats.n === 0 && classes.empty)}
            onClick={onSelect}
            aria-pressed={isSelected}
            aria-label={`${label}: ${formatRate(stats)}${interval ? `, ${interval}` : ''}`}
        >
            <span className={clsx(classes.rate, shared.tabular)}>{formatRate(stats)}</span>
            {interval && <span className={clsx(classes.interval, shared.tabular)}>{interval}</span>}
            {extra && <span className={classes.extra}>{extra}</span>}
        </button>
    );
};

/** "2 aborted": attempts not scored, never in the rate ("8/10 succeeded · 2 aborted"). */
export const abortedNote = (stats: Pick<SchemaSuccessStats, 'aborted'>) =>
    stats.aborted > 0 ? `${stats.aborted} aborted` : null;

/** "Slip 3/10": scored trials carrying the label, out of the scored trials. */
export const formatLabelCount = (stats: Pick<SchemaSuccessStats, 'n' | 'labels'>, label_id: string) =>
    stats.n === 0 ? '—' : `${stats.labels?.[label_id] ?? 0}/${stats.n}`;

/**
 * Episodes show in the dataset once the session lets go of it; until then a replay has nothing to open. The list is
 * read again whenever the session's hold on the dataset changes (loaded, unloaded, an episode saved), and on
 * ``refetch`` once the episodes are written out.
 */
export const useReplayable = (dataset_id: string | null) => {
    const session = useOptionalRuntimeSession();
    const { data: episodes, refetch } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}/episodes',
        { params: { path: { dataset_id: dataset_id ?? '' } } },
        { enabled: dataset_id !== null, staleTime: 0 }
    );
    const loaded = session?.state?.dataset;
    const held = loaded == null ? 'none' : `${loaded.dataset_id}|${loaded.episodes_recorded}`;
    const lastHeld = useRef(held);
    useEffect(() => {
        if (lastHeld.current !== held && dataset_id !== null) {
            void refetch();
        }
        lastHeld.current = held;
    }, [held, dataset_id, refetch]);
    return { replayable: new Set((episodes ?? []).map((episode) => episode.episode_index)), refetch };
};

const TrialTable = ({
    evaluation,
    trials,
    replayable,
}: {
    evaluation: SchemaEvaluation;
    trials: SchemaEvaluationTrial[];
    replayable: Set<number>;
}) => {
    const { project_id } = useProjectId();
    const scene = (id: string) => evaluation.scenes.find((candidate) => candidate.id === id)?.name ?? id;

    if (trials.length === 0) {
        return <Text UNSAFE_className={classes.muted}>No trials here.</Text>;
    }
    return (
        <table className={classes.trials}>
            <thead>
                <tr>
                    <th scope='col'>Trial</th>
                    <th scope='col'>Scene</th>
                    <th scope='col'>Result</th>
                    <th scope='col'>Labels</th>
                    <th scope='col'>Note</th>
                    <th scope='col'>Episode</th>
                    <th scope='col'>
                        <span className={classes.visuallyHidden}>Edit</span>
                    </th>
                </tr>
            </thead>
            <tbody>
                {trials.map((trial) => {
                    const canReplay =
                        evaluation.dataset_id != null &&
                        trial.episode_index != null &&
                        replayable.has(trial.episode_index);
                    const labels = labelsOf(evaluation, trial);
                    const aborts = trial.aborts ?? 0;
                    return (
                        <tr key={trial.index}>
                            <td className={shared.tabular}>{trialNumber(trial.index)}</td>
                            <td>{scene(trial.scene_id)}</td>
                            <td>
                                {trial.status === 'scored' ? (
                                    <span
                                        className={clsx(
                                            shared.tonePill,
                                            trial.result === 'success' ? shared.success : shared.failure
                                        )}
                                    >
                                        {resultLabel(trial.result)}
                                    </span>
                                ) : (
                                    <span className={classes.muted}>
                                        {trial.status === 'stopped' && trial.ended_by === 'session_closed'
                                            ? 'aborted · connection lost'
                                            : trial.status}
                                    </span>
                                )}
                                {aborts > 0 && <span className={classes.muted}> · {aborts} aborted before</span>}
                                {trial.error && <span className={classes.interrupted}> · episode not saved</span>}
                            </td>
                            <td>
                                {labels.length > 0 ? (
                                    <span className={shared.chips}>
                                        {labels.map((label) => (
                                            <LabelTag key={label.id} label={label} />
                                        ))}
                                    </span>
                                ) : (
                                    <span className={classes.muted}>—</span>
                                )}
                            </td>
                            <td className={classes.note}>
                                {trial.notes ? trial.notes : <span className={classes.muted}>—</span>}
                            </td>
                            <td>
                                {trial.episode_index == null ? (
                                    <span className={classes.muted}>—</span>
                                ) : canReplay && evaluation.dataset_id ? (
                                    <Link
                                        href={paths.project.datasets.showEpisode({
                                            project_id,
                                            dataset_id: evaluation.dataset_id,
                                            episode_index: String(trial.episode_index),
                                        })}
                                        target='_blank'
                                        rel='noopener'
                                    >
                                        <span className={classes.replay}>
                                            Replay episode {trial.episode_index + 1} <LinkOut aria-hidden />
                                        </span>
                                    </Link>
                                ) : (
                                    <span className={classes.muted}>Episode {trial.episode_index + 1} · not yet</span>
                                )}
                            </td>
                            <td>
                                {/* An interrupted attempt is not scored: Prepare retry runs it again. */}
                                {trial.status === 'scored' ||
                                (trial.status === 'stopped' && trial.ended_by !== 'session_closed') ? (
                                    <EditTrialButton evaluation={evaluation} trial={trial} isQuiet />
                                ) : null}
                            </td>
                        </tr>
                    );
                })}
            </tbody>
        </table>
    );
};

/** Scored trials carrying each label, per model: "Slip 3/10". Counts, not a rate: a label can come with Success. */
const LabelCounts = ({ evaluation, results }: { evaluation: SchemaEvaluation; results: SchemaEvaluationResults }) => {
    const used = evaluation.labels.filter((label) =>
        results.models.some((model) => (model.labels?.[label.id] ?? 0) > 0)
    );
    if (used.length === 0) {
        return null;
    }
    return (
        <section aria-label='Trials carrying each label'>
            <Heading level={4} margin={0}>
                Labels
            </Heading>
            <Text UNSAFE_className={classes.muted}>Scored trials carrying each label, of all scored trials.</Text>
            <div className={classes.tableScroll}>
                <table className={classes.trials}>
                    <thead>
                        <tr>
                            <th scope='col'>Label</th>
                            {results.models.map((model) => (
                                <th key={model.model_id} scope='col'>
                                    {model.name}
                                </th>
                            ))}
                        </tr>
                    </thead>
                    <tbody>
                        {used.map((label) => (
                            <tr key={label.id}>
                                <th scope='row'>
                                    <LabelTag label={label} />
                                </th>
                                {results.models.map((model) => (
                                    <td key={model.model_id} className={shared.tabular}>
                                        {formatLabelCount(model, label.id)}
                                    </td>
                                ))}
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>
        </section>
    );
};

/** Writes the session's episodes into the evaluation dataset, so they can be replayed. */
const SaveForReplay = ({ evaluation, onSaved }: { evaluation: SchemaEvaluation; onSaved: () => void }) => {
    const session = useOptionalRuntimeSession();
    const [isPending, setIsPending] = useState(false);
    const loaded = session?.state?.dataset;
    const isRunning = (evaluation.trials ?? []).some((trial) => trial.status === 'running');

    if (session === null || loaded?.dataset_id !== evaluation.dataset_id || loaded.episodes_recorded === 0) {
        return null;
    }
    const save = async () => {
        setIsPending(true);
        try {
            const ack = await session.send({ command: 'unload_dataset' });
            if (ack.ok) {
                onSaved();
            } else {
                toast.negative(ack.error?.message ?? 'The episodes could not be written to the dataset.');
            }
        } finally {
            setIsPending(false);
        }
    };
    return (
        <div className={classes.replayHint}>
            <Text>
                {loaded.episodes_recorded} episode{loaded.episodes_recorded === 1 ? '' : 's'} recorded in this session
                show in the dataset once the session writes them out.
            </Text>
            <Button variant='secondary' isPending={isPending} isDisabled={isRunning} onPress={() => void save()}>
                Save episodes for replay
            </Button>
        </div>
    );
};

/**
 * Results: models in rows, scenes in columns, an overall column. Each cell is the success rate over scored
 * trials with its Wilson interval; select one for its trials and their episodes.
 */
export const EvaluationResults = ({ evaluation, onClose }: { evaluation: SchemaEvaluation; onClose?: () => void }) => {
    const { project_id } = useProjectId();
    const { data: results, isPending } = useEvaluationResults(project_id, evaluation.id ?? '');
    const [selection, setSelection] = useState<Selection | null>(null);
    const [labelFilter, setLabelFilter] = useState<string[]>([]);
    const { replayable, refetch: refetchEpisodes } = useReplayable(evaluation.dataset_id ?? null);
    const trials = evaluation.trials ?? [];

    if (isPending || results === undefined) {
        return <Loading mode='inline' />;
    }

    const highest = highestObserved(results);
    const aborted = results.models.reduce((sum, model) => sum + model.aborted, 0);
    const isTie = highest.length > 1;
    const interrupted = trials.filter((trial) => trial.error != null);
    const cell = (model_id: string, scene_id: string) =>
        results.cells.find((candidate) => candidate.model_id === model_id && candidate.scene_id === scene_id);
    // The label filter narrows the trials listed; the rates above always count every scored trial.
    const listedTrials = trials.filter(
        (trial) =>
            (selection === null ||
                (trial.model_id === selection.model_id &&
                    (selection.scene_id === null || trial.scene_id === selection.scene_id))) &&
            labelFilter.every((label_id) => (trial.label_ids ?? []).includes(label_id))
    );
    const toggleFilter = (label_id: string) =>
        setLabelFilter((ids) => (ids.includes(label_id) ? ids.filter((id) => id !== label_id) : [...ids, label_id]));
    const select = (next: Selection) =>
        setSelection(selection?.model_id === next.model_id && selection.scene_id === next.scene_id ? null : next);
    const modelName = (model_id: string) =>
        evaluation.models.find((model) => model.model_id === model_id)?.name ?? model_id;
    const sceneName = (scene_id: string | null) =>
        scene_id === null ? 'all scenes' : evaluation.scenes.find((scene) => scene.id === scene_id)?.name;

    return (
        <div className={classes.results}>
            <Flex alignItems='center' justifyContent='space-between' gap='size-200'>
                <div>
                    <Heading level={2} margin={0}>
                        Results
                    </Heading>
                    <Text UNSAFE_className={classes.muted}>
                        {evaluation.n_scored} of {evaluation.n_trials} trials scored
                        {aborted > 0 ? ` · ${aborted} aborted, not scored` : ''} ·{' '}
                        {evaluation.order === 'abba' ? 'counterbalanced (ABBA)' : 'blocked by model'} ·{' '}
                        {evaluation.trials_per_scene} per model per scene
                        {evaluation.time_limit_s ? ` · ${Math.round(evaluation.time_limit_s)} s limit` : ''}
                    </Text>
                </div>
                {onClose && (
                    <Button variant='secondary' onPress={onClose}>
                        Back to live view
                    </Button>
                )}
            </Flex>

            <div className={classes.tableScroll}>
                <table className={classes.grid}>
                    <thead>
                        <tr>
                            <th scope='col' className={classes.modelHead}>
                                Model
                            </th>
                            {evaluation.scenes.map((scene) => (
                                <th key={scene.id} scope='col'>
                                    <div className={classes.sceneHead}>
                                        <div className={classes.sceneThumb}>
                                            <ScenePhoto project_id={project_id} photo={scene.photo ?? null} alt='' />
                                        </div>
                                        <span>{scene.name}</span>
                                    </div>
                                </th>
                            ))}
                            <th scope='col' className={classes.overallHead}>
                                Overall
                            </th>
                        </tr>
                    </thead>
                    <tbody>
                        {results.models.map((model, index) => (
                            <tr key={model.model_id}>
                                <th scope='row' className={classes.modelCell}>
                                    <span className={clsx(classes.modelChip, classes[`model${index}`])} aria-hidden>
                                        {String.fromCharCode(65 + index)}
                                    </span>
                                    <span className={classes.modelName}>{model.name}</span>
                                    <span className={classes.muted}>
                                        {backendLabel(
                                            evaluation.models.find(({ model_id }) => model_id === model.model_id)
                                                ?.backend
                                        )}
                                    </span>
                                </th>
                                {evaluation.scenes.map((scene) => {
                                    const stats = cell(model.model_id, scene.id ?? '');
                                    return (
                                        <td key={scene.id}>
                                            {stats && (
                                                <RateCell
                                                    stats={stats}
                                                    label={`${model.name} on ${scene.name}`}
                                                    isSelected={
                                                        selection?.model_id === model.model_id &&
                                                        selection.scene_id === scene.id
                                                    }
                                                    onSelect={() =>
                                                        select({ model_id: model.model_id, scene_id: scene.id ?? '' })
                                                    }
                                                    extra={abortedNote(stats)}
                                                />
                                            )}
                                        </td>
                                    );
                                })}
                                <td className={classes.overall}>
                                    <RateCell
                                        stats={model}
                                        label={`${model.name} overall`}
                                        isSelected={
                                            selection?.model_id === model.model_id && selection.scene_id === null
                                        }
                                        onSelect={() => select({ model_id: model.model_id, scene_id: null })}
                                        extra={abortedNote(model)}
                                    />
                                    {highest.includes(model.model_id) && !isTie && (
                                        <span className={classes.highest}>Highest observed rate</span>
                                    )}
                                </td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>

            {isTie && (
                <Text UNSAFE_className={classes.muted}>
                    Tied at {percent(results.models.find((model) => model.model_id === highest[0])?.success_rate)}:{' '}
                    {highest.map(modelName).join(', ')}. No model is ahead on this schedule.
                </Text>
            )}
            {highest.length === 0 && results.models.some((stats) => stats.n < stats.planned) && (
                <Text UNSAFE_className={classes.muted}>
                    The highest observed rate is named once every planned trial is scored.
                </Text>
            )}
            {interrupted.length > 0 && (
                <Text UNSAFE_className={classes.interrupted}>
                    {interrupted.length} trial{interrupted.length === 1 ? '' : 's'} lost{' '}
                    {interrupted.length === 1 ? 'its' : 'their'} episode (interrupted):{' '}
                    {interrupted.map((trial) => trialNumber(trial.index)).join(', ')}.
                </Text>
            )}

            <SaveForReplay evaluation={evaluation} onSaved={() => void refetchEpisodes()} />

            <LabelCounts evaluation={evaluation} results={results} />

            {evaluation.labels.length > 0 && (
                <div className={classes.filter} role='group' aria-label='Show trials with these labels'>
                    <Text UNSAFE_className={classes.muted}>Show trials with</Text>
                    <span className={shared.chips}>
                        {evaluation.labels.map((label) => (
                            <LabelChip
                                key={label.id}
                                label={label}
                                showKey={false}
                                isOn={labelFilter.includes(label.id)}
                                onToggle={() => toggleFilter(label.id)}
                            />
                        ))}
                    </span>
                    {labelFilter.length > 0 && (
                        <Text UNSAFE_className={classes.muted}>
                            Only the list below is filtered; success rates count every scored trial.
                        </Text>
                    )}
                </div>
            )}

            {selection !== null || labelFilter.length > 0 ? (
                <section className={classes.detail} aria-label='Trials'>
                    <Heading level={4} margin={0}>
                        {selection !== null
                            ? `${modelName(selection.model_id)} on ${sceneName(selection.scene_id)}`
                            : 'All models and scenes'}
                        {labelFilter.length > 0
                            ? ` · with ${evaluation.labels
                                  .filter((label) => labelFilter.includes(label.id))
                                  .map(({ name }) => name)
                                  .join(' and ')}`
                            : ''}
                    </Heading>
                    <TrialTable evaluation={evaluation} trials={listedTrials} replayable={replayable} />
                </section>
            ) : (
                <Text UNSAFE_className={classes.muted}>
                    Select a cell, or a label, for its trials, labels, notes and episodes.
                </Text>
            )}
        </div>
    );
};
