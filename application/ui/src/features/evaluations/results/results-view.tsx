import { CSSProperties, useEffect, useMemo, useState } from 'react';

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
    Loading,
    Menu,
    MenuTrigger,
    Picker,
    Text,
} from '@geti-ui/ui';
import { Checkmark, Close, Copy, Datasets, InfoOutline, MoreMenu } from '@geti-ui/ui/icons';
import { clsx } from 'clsx';
import { useNavigate } from 'react-router';

import { $api, fetchClient } from '../../../api/client';
import { SchemaEvaluation, SchemaEvaluationTrial, SchemaModelResult } from '../../../api/openapi-spec';
import { paths } from '../../../paths';
import { EpisodeViewer } from '../../../routes/datasets/episode-viewer';
import { modelsUrl } from '../../models/urls';
import { useProjectId } from '../../projects/use-project';
import { evaluationInvalidates, scenePhotoUrl, useEvaluationResults } from '../api';
import { evaluationWhen, formatDuration, formatWhen, trialSeconds } from '../format';
import { LabelTag } from '../label-chip';
import { aggregateItems, formatItemFraction, isMultiEval, multiEvalSummaryLabel, trialItemCounts } from '../multi-eval';
import { jointName } from '../run/arm-card';
import {
    isInterrupted,
    modelDisplayName,
    sceneNumber,
    trialBelongsToSlot,
    trialNumber,
    trialScene,
    trialSlot,
} from '../run/run-model';
import { ORDER_LABELS } from '../schedule';
import { ScoreDots } from '../score-dots';
import { backendLabel, executionModeShort } from '../setup/models-card';
import { SetupLocationState } from '../setup/setup-page';
import { SlotSwatch } from '../slot-swatch';
import { TrialEditorDialog } from '../trial-editor';
import { newEvaluationUrl } from '../urls';
import { SceneGhostReplayDialog, sceneRecordedTrials } from './scene-ghost-replay';

import classes from './results-view.module.css';
import ghostClasses from './scene-ghost-replay.module.css';

const EVALUATION = '/api/projects/{project_id}/evaluations/{evaluation_id}';
const RESET_TO_DRAFT = `${EVALUATION}/reset-to-draft`;

const VIBE_COLORS: Record<number, string> = {
    1: '#ff7e85',
    2: '#f6b05c',
    3: '#f5d842',
    4: '#7ab8ff',
    5: '#5ce09a',
};

const vibeStyle = (score: number): CSSProperties =>
    ({
        '--vibe-tone': VIBE_COLORS[Math.min(5, Math.max(1, Math.round(score)))] ?? '#7ab8ff',
    }) as CSSProperties;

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
const ResultMark = ({ evaluation, trial }: { evaluation: SchemaEvaluation; trial: SchemaEvaluationTrial }) => {
    if (trial.status !== 'scored') {
        return <span className={clsx(classes.mark, classes.todo)} aria-hidden />;
    }
    const multi = isMultiEval(evaluation);
    const counts = multi ? trialItemCounts(trial, evaluation.multi_eval) : null;
    if (counts?.isPartial) {
        return (
            <span className={clsx(classes.mark, classes.partial)} aria-hidden>
                ◐
            </span>
        );
    }
    return (
        <span className={clsx(classes.mark, trial.result === 'success' ? classes.ok : classes.fail)} aria-hidden>
            {trial.result === 'success' ? <Checkmark /> : <Close />}
        </span>
    );
};

/** "Success", "Fail", or "3/5 partial" in multi-eval. */
const resultText = (evaluation: SchemaEvaluation, trial: SchemaEvaluationTrial) => {
    if (trial.status === 'scored') {
        if (isMultiEval(evaluation)) {
            const counts = trialItemCounts(trial, evaluation.multi_eval);
            const frac = formatItemFraction(counts.succeeded, counts.total);
            return counts.isFullPass ? `${frac} · Full` : counts.isPartial ? `${frac} · Partial` : `${frac} · Fail`;
        }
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

/** Embedded dataset EpisodeViewer for one trial when its recorded episode is available; falls back to TrialStill. */
const TrialEpisodePlayer = ({ evaluation, trial }: { evaluation: SchemaEvaluation; trial: SchemaEvaluationTrial }) => {
    const { project_id } = useProjectId();
    const datasetId = evaluation.dataset_id ?? null;
    const episodeIndex = trial.episode_index ?? null;
    const hasRecording = datasetId !== null && episodeIndex !== null;

    const { data: dataset } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}',
        { params: { path: { dataset_id: datasetId ?? '' } } },
        { enabled: hasRecording }
    );
    const environmentId = dataset?.environment_id ?? evaluation.environment_id ?? null;
    const { data: environment } = $api.useQuery(
        'get',
        '/api/projects/{project_id}/environments/{environment_id}',
        { params: { path: { project_id, environment_id: environmentId ?? '' } } },
        { enabled: hasRecording && environmentId !== null }
    );
    const {
        data: episode,
        isPending,
        isError,
    } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}/episodes/{episode_index}',
        { params: { path: { dataset_id: datasetId ?? '', episode_index: episodeIndex ?? 0 } } },
        { enabled: hasRecording, retry: false }
    );

    if (!hasRecording || isError) {
        return <TrialStill evaluation={evaluation} trial={trial} size='large' />;
    }
    if (isPending || !episode || !dataset || !environment) {
        return (
            <div className={classes.playerPane} style={{ alignItems: 'center', justifyContent: 'center' }}>
                <Loading mode='inline' />
            </div>
        );
    }
    return (
        <div className={classes.playerPane} data-testid='trial-episode-player'>
            <EpisodeViewer
                key={`${dataset.id}:${episode.episode_index}`}
                episode={episode}
                dataset={dataset}
                environment={environment}
            />
        </div>
    );
};

/** One trial: embedded EpisodeViewer + evaluation context (model, scene, result, vibe, labels, note, start offset). */
const TrialSheet = ({
    evaluation,
    trial,
    onStep,
    hasPrev,
    hasNext,
    onEdit,
    close,
}: {
    evaluation: SchemaEvaluation;
    trial: SchemaEvaluationTrial;
    onStep: (delta: -1 | 1) => void;
    hasPrev: boolean;
    hasNext: boolean;
    onEdit: () => void;
    close: () => void;
}) => {
    const { project_id } = useProjectId();
    const scene = trialScene(evaluation, trial);
    const labels = evaluation.labels.filter((label) => (trial.label_ids ?? []).includes(label.id));
    const seconds = trialSeconds(trial);
    const offset = trial.start_pose_offset;
    const episodeHref =
        evaluation.dataset_id && trial.episode_index != null
            ? paths.project.datasets.recordingEpisode({
                  project_id,
                  dataset_id: evaluation.dataset_id,
                  episode_index: String(trial.episode_index),
              })
            : null;
    return (
        <Dialog size='L'>
            <Heading>Trial {trialNumber(trial.index)}</Heading>
            <Divider />
            <Content>
                <div className={classes.sheet}>
                    <TrialEpisodePlayer evaluation={evaluation} trial={trial} />
                    <dl className={classes.facts}>
                        <dt>Model</dt>
                        <dd>
                            <SlotSwatch
                                slot={trialSlot(evaluation, trial)}
                                color={evaluation.models[trialSlot(evaluation, trial)]?.color}
                            />{' '}
                            {modelDisplayName(evaluation, trialSlot(evaluation, trial))}
                        </dd>
                        <dt>Scene</dt>
                        <dd>{`Scene ${sceneNumber(evaluation, trial.scene_id)} · ${scene?.name ?? ''}`}</dd>
                        <dt>Result</dt>
                        <dd>
                            {resultText(evaluation, trial)}
                            {trial.status === 'scored' && (trial.aborts ?? 0) > 0 ? ' · Restarted' : ''}
                            {seconds !== null ? ` · ${formatDuration(seconds)}` : ''}
                        </dd>
                        {isMultiEval(evaluation) && trial.status === 'scored' && (
                            <>
                                <dt>Items</dt>
                                <dd className={classes.itemDotsRow}>
                                    {trialItemCounts(trial, evaluation.multi_eval).outcomes.map((o, i) => (
                                        <span
                                            key={i}
                                            className={clsx(
                                                classes.itemDot,
                                                o === 'success' ? classes.ok : classes.fail
                                            )}
                                            title={`Item #${i + 1}: ${o === 'success' ? 'Success' : 'Fail'}`}
                                        >
                                            {o === 'success' ? '✓' : '✕'}
                                        </span>
                                    ))}
                                </dd>
                            </>
                        )}
                        <dt>Vibe</dt>
                        <dd>
                            {trial.vibe_score != null ? (
                                <span className={classes.vibePill} style={vibeStyle(trial.vibe_score)}>
                                    {trial.vibe_score}/5
                                </span>
                            ) : (
                                '—'
                            )}
                        </dd>
                        <dt>Labels</dt>
                        <dd>
                            {labels.length ? labels.map((label) => <LabelTag key={label.id} label={label} />) : '—'}
                        </dd>
                        <dt>Note</dt>
                        <dd>{trial.notes || '—'}</dd>
                        <dt>Start</dt>
                        <dd data-testid='start-pose'>
                            {offset
                                ? `${Math.round(offset.max)}° from the start pose · ${jointName(offset.worst)}`
                                : 'Start pose · Not measured'}
                        </dd>
                        <dt>Episode</dt>
                        <dd>
                            {episodeHref && trial.episode_index != null ? (
                                <a href={episodeHref} className={classes.epLink}>
                                    Open Episode {trial.episode_index + 1} in Datasets ↗
                                </a>
                            ) : (
                                'No recording'
                            )}
                        </dd>
                    </dl>
                </div>
            </Content>
            <ButtonGroup>
                <Button variant='secondary' isQuiet isDisabled={!hasPrev} onPress={() => onStep(-1)}>
                    ← Prev
                </Button>
                <Button variant='secondary' isQuiet isDisabled={!hasNext} onPress={() => onStep(1)}>
                    Next →
                </Button>
                <Button variant='secondary' onPress={close}>
                    Close
                </Button>
                {episodeHref && (
                    <Button variant='secondary' href={episodeHref}>
                        Open in Datasets
                    </Button>
                )}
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

const formatText = (model: SchemaEvaluation['models'][number]) => {
    const parts = [backendLabel(model.backend), model.device === 'auto' ? 'Auto' : model.device];
    if (model.execution?.mode) {
        parts.push(executionModeShort(model.execution.mode));
    }
    return parts.join(' · ');
};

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
                        <dt>Scoring</dt>
                        <dd>{multiEvalSummaryLabel(evaluation.multi_eval, evaluation.scenes)}</dd>
                        <dt>Control</dt>
                        <dd>{controlText(control)}</dd>
                    </dl>
                </Content>
            </Dialog>
        </DialogTrigger>
    );
};

type ModelRankBy = 'success' | 'vibe' | 'time' | 'slot';

const avgNumber = (values: number[]) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : null);

/** Models × scenes: rankable & filterable, each scene's photo above its column, each cell the model's trials there. */
const Grid = ({
    evaluation,
    results,
    rankBy,
    onRankBy,
    modelSearch,
    onModelSearch,
    unseenOnly,
    onUnseenOnly,
    vibe4Only,
    onVibe4Only,
    selectedSlot,
    onSelectSlot,
    visibleSlots,
    onOpen,
    onCompareScene,
}: {
    evaluation: SchemaEvaluation;
    results: SchemaModelResult[];
    rankBy: ModelRankBy;
    onRankBy: (value: ModelRankBy) => void;
    modelSearch: string;
    onModelSearch: (value: string) => void;
    unseenOnly: boolean;
    onUnseenOnly: (value: boolean) => void;
    vibe4Only: boolean;
    onVibe4Only: (value: boolean) => void;
    selectedSlot: number | null;
    onSelectSlot: (slot: number | null) => void;
    visibleSlots: number[];
    onOpen: (trial: SchemaEvaluationTrial) => void;
    onCompareScene: (sceneIndex: number) => void;
}) => {
    const { project_id } = useProjectId();
    const trials = evaluation.trials ?? [];
    const multi = isMultiEval(evaluation);
    const rows = visibleSlots
        .map((slot) => ({ slot, model: evaluation.models[slot] }))
        .filter(
            (entry): entry is { slot: number; model: SchemaEvaluation['models'][number] } => entry.model !== undefined
        );

    return (
        <>
            {evaluation.models.length > 1 && (
                <div className={classes.filterBar}>
                    <Picker
                        aria-label='Rank models by'
                        width='size-2400'
                        selectedKey={rankBy}
                        onSelectionChange={(key) => key !== null && onRankBy(key as ModelRankBy)}
                        items={[
                            { id: 'success', label: multi ? 'Rank: Item rate' : 'Rank: Success rate' },
                            { id: 'vibe', label: 'Rank: Avg vibe' },
                            { id: 'time', label: 'Rank: Avg time' },
                            { id: 'slot', label: 'Order: Pick order' },
                        ]}
                    >
                        {(item) => <Item key={item.id}>{item.label}</Item>}
                    </Picker>
                    <input
                        type='search'
                        className={classes.filterInput}
                        placeholder='Filter models…'
                        aria-label='Filter models'
                        value={modelSearch}
                        onChange={(event) => onModelSearch(event.target.value)}
                    />
                    <button
                        type='button'
                        className={classes.filterChip}
                        aria-pressed={unseenOnly}
                        onClick={() => onUnseenOnly(!unseenOnly)}
                    >
                        Unseen set only
                    </button>
                    <button
                        type='button'
                        className={classes.filterChip}
                        aria-pressed={vibe4Only}
                        onClick={() => onVibe4Only(!vibe4Only)}
                    >
                        Vibe ≥ 4.0
                    </button>
                    {selectedSlot !== null && (
                        <button
                            type='button'
                            className={classes.filterChip}
                            aria-pressed
                            onClick={() => onSelectSlot(null)}
                        >
                            Clear model filter ✕
                        </button>
                    )}
                    <span className={classes.filterHint}>
                        {`Showing ${rows.length} of ${evaluation.models.length} · click a model to filter trials`}
                    </span>
                </div>
            )}
            <table className={classes.grid} aria-label='Results'>
                <thead>
                    <tr>
                        {evaluation.models.length > 1 && <th>#</th>}
                        <th />
                        {evaluation.scenes.map((scene, index) => {
                            const recordedCount = evaluation.dataset_id
                                ? sceneRecordedTrials(evaluation, scene.id ?? '').length
                                : 0;
                            return (
                                <th key={scene.id} className={classes.sceneHead}>
                                    {scene.photo ? (
                                        <img src={scenePhotoUrl(project_id, scene.photo)} alt='' />
                                    ) : (
                                        <span className={classes.noPhoto} />
                                    )}
                                    <b>Scene {index + 1}</b>
                                    <span>{scene.name}</span>
                                    {recordedCount >= 2 && (
                                        <button
                                            type='button'
                                            className={ghostClasses.compareButton}
                                            onClick={() => onCompareScene(index)}
                                            aria-label={`Ghost replay Scene ${index + 1}`}
                                        >
                                            {`Ghost replay (${recordedCount})`}
                                        </button>
                                    )}
                                </th>
                            );
                        })}
                        {multi ? (
                            <>
                                <th className={classes.scoreHead}>Items</th>
                                <th className={classes.scoreHead}>Full pass</th>
                            </>
                        ) : (
                            <th className={classes.scoreHead}>Success</th>
                        )}
                        <th className={classes.scoreHead}>Avg Vibe</th>
                        <th className={classes.scoreHead}>Avg Time</th>
                    </tr>
                </thead>
                <tbody>
                    {rows.map(({ slot, model }, rankIndex) => {
                        const own = trials.filter((trial) => trialBelongsToSlot(evaluation, trial, slot));
                        const scoredOwn = own.filter((trial) => trial.status === 'scored');
                        const itemAgg = multi ? aggregateItems(own, evaluation.multi_eval) : null;
                        const modelResult = results.find((r) =>
                            r.slot != null ? r.slot === slot : r.model_id === model.model_id
                        );
                        const pct = multi
                            ? itemAgg && itemAgg.rate !== null
                                ? Math.round(100 * itemAgg.rate)
                                : null
                            : scoredOwn.length > 0
                              ? Math.round(
                                    (100 * scoredOwn.filter((t) => t.result === 'success').length) / scoredOwn.length
                                )
                              : null;
                        const vibes = own.map((t) => t.vibe_score).filter((v): v is number => typeof v === 'number');
                        const avgVibe = avgNumber(vibes);
                        const times = scoredOwn.map((t) => trialSeconds(t)).filter((s): s is number => s !== null);
                        const avgSec = avgNumber(times);
                        const trained = modelResult?.trained_on_set;
                        const isSelected = selectedSlot === slot;
                        return (
                            <tr
                                key={`${model.model_id}-${slot}`}
                                className={isSelected ? classes.rowSelected : undefined}
                            >
                                {evaluation.models.length > 1 && (
                                    <td>
                                        <span className={classes.rankBadge} data-rank={rankIndex + 1}>
                                            #{rankIndex + 1}
                                        </span>
                                    </td>
                                )}
                                <th
                                    className={classes.modelHead}
                                    style={{ cursor: 'pointer' }}
                                    onClick={() => onSelectSlot(isSelected ? null : slot)}
                                    title='Click to filter trials by this model'
                                >
                                    <span className={classes.modelName}>
                                        <SlotSwatch slot={slot} color={model.color} />
                                        {modelDisplayName(evaluation, slot)}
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
                                        const counts = multi ? trialItemCounts(trial, evaluation.multi_eval) : null;
                                        return (
                                            <td key={scene.id}>
                                                <button
                                                    type='button'
                                                    className={classes.cell}
                                                    onClick={() => onOpen(trial)}
                                                >
                                                    <ResultMark evaluation={evaluation} trial={trial} />
                                                    {trial.status === 'scored'
                                                        ? counts
                                                            ? `${formatItemFraction(counts.succeeded, counts.total)}${
                                                                  isTimeout(evaluation, trial)
                                                                      ? ' · Timeout'
                                                                      : seconds !== null
                                                                        ? ` · ${formatDuration(seconds)}`
                                                                        : ''
                                                              }`
                                                            : isTimeout(evaluation, trial)
                                                              ? 'Timeout'
                                                              : seconds !== null
                                                                ? formatDuration(seconds)
                                                                : ''
                                                        : resultText(evaluation, trial)}
                                                </button>
                                            </td>
                                        );
                                    }
                                    const cellItems = multi ? aggregateItems(here, evaluation.multi_eval) : null;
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
                                                        <ResultMark evaluation={evaluation} trial={trial} />
                                                    </button>
                                                ))}
                                                {cellItems
                                                    ? `${cellItems.succeeded}/${cellItems.total}`
                                                    : fraction(scored)}
                                            </span>
                                        </td>
                                    );
                                })}
                                {multi && itemAgg !== null ? (
                                    <>
                                        <td>
                                            <span className={classes.rateWrap}>
                                                {pct !== null && (
                                                    <span className={classes.rateTrack} aria-hidden>
                                                        <i style={{ width: `${pct}%` }} />
                                                    </span>
                                                )}
                                                <span
                                                    className={classes.multiItemRate}
                                                    title={
                                                        modelResult?.item_ci_low != null &&
                                                        modelResult?.item_ci_high != null
                                                            ? `95% Wilson CI: ${Math.round(
                                                                  modelResult.item_ci_low * 100
                                                              )}%–${Math.round(modelResult.item_ci_high * 100)}%`
                                                            : undefined
                                                    }
                                                >
                                                    <b>{`${itemAgg.succeeded}/${itemAgg.total}`}</b>
                                                    {pct !== null && (
                                                        <span className={classes.muted}>{` (${pct}%)`}</span>
                                                    )}
                                                </span>
                                            </span>
                                        </td>
                                        <td>
                                            <ModelScore trials={own} finishedEarly={!!evaluation.finished_early} />
                                        </td>
                                    </>
                                ) : (
                                    <td>
                                        <span className={classes.rateWrap}>
                                            {pct !== null && (
                                                <span className={classes.rateTrack} aria-hidden>
                                                    <i style={{ width: `${pct}%` }} />
                                                </span>
                                            )}
                                            <ModelScore trials={own} finishedEarly={!!evaluation.finished_early} />
                                        </span>
                                    </td>
                                )}
                                <td>
                                    {avgVibe !== null ? (
                                        <span className={classes.vibePill} style={vibeStyle(avgVibe)}>
                                            {avgVibe.toFixed(1)}
                                        </span>
                                    ) : (
                                        <span className={classes.muted}>—</span>
                                    )}
                                </td>
                                <td className={classes.muted}>{avgSec !== null ? formatDuration(avgSec) : '—'}</td>
                            </tr>
                        );
                    })}
                </tbody>
            </table>
        </>
    );
};

const Trials = ({
    evaluation,
    trials,
    onOpen,
}: {
    evaluation: SchemaEvaluation;
    trials: SchemaEvaluationTrial[];
    onOpen: (trial: SchemaEvaluationTrial) => void;
}) => {
    const { project_id } = useProjectId();
    return (
        <table className={classes.trials} aria-label='Trials'>
            <thead>
                <tr>
                    <th>#</th>
                    <th />
                    <th>Model</th>
                    <th>Scene</th>
                    <th>Result</th>
                    <th>Vibe</th>
                    <th>Time</th>
                    <th>Labels</th>
                    <th>Note</th>
                    <th>Episode</th>
                </tr>
            </thead>
            <tbody>
                {trials.map((trial) => {
                    const seconds = trialSeconds(trial);
                    const labels = evaluation.labels.filter((label) => (trial.label_ids ?? []).includes(label.id));
                    const scene = trialScene(evaluation, trial);
                    const episodeHref =
                        evaluation.dataset_id && trial.episode_index != null
                            ? paths.project.datasets.recordingEpisode({
                                  project_id,
                                  dataset_id: evaluation.dataset_id,
                                  episode_index: String(trial.episode_index),
                              })
                            : null;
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
                                    <SlotSwatch
                                        slot={trialSlot(evaluation, trial)}
                                        color={evaluation.models[trialSlot(evaluation, trial)]?.color}
                                    />
                                    {modelDisplayName(evaluation, trialSlot(evaluation, trial))}
                                </span>
                            </td>
                            <td>{`Scene ${sceneNumber(evaluation, trial.scene_id)} · ${scene?.name ?? ''}`}</td>
                            <td>
                                {(() => {
                                    const counts = isMultiEval(evaluation)
                                        ? trialItemCounts(trial, evaluation.multi_eval)
                                        : null;
                                    return (
                                        <>
                                            <span
                                                className={clsx(
                                                    classes.result,
                                                    trial.status === 'scored' &&
                                                        (trial.result === 'success'
                                                            ? classes.okText
                                                            : counts?.isPartial
                                                              ? classes.partialText
                                                              : classes.failText)
                                                )}
                                            >
                                                {resultText(evaluation, trial)}
                                            </span>
                                            {trial.status === 'scored' && (trial.aborts ?? 0) > 0 && (
                                                <span className={classes.tag}>Restarted</span>
                                            )}
                                        </>
                                    );
                                })()}
                            </td>
                            <td>
                                {trial.vibe_score != null ? (
                                    <span className={classes.vibePill} style={vibeStyle(trial.vibe_score)}>
                                        {trial.vibe_score}/5
                                    </span>
                                ) : (
                                    <span className={classes.muted}>—</span>
                                )}
                            </td>
                            <td className={classes.muted}>{seconds !== null ? formatDuration(seconds) : '—'}</td>
                            <td>
                                {labels.length ? labels.map((label) => <LabelTag key={label.id} label={label} />) : '—'}
                            </td>
                            <td className={classes.note}>{trial.notes || '—'}</td>
                            <td>
                                {episodeHref && trial.episode_index != null ? (
                                    <a
                                        href={episodeHref}
                                        className={classes.epLink}
                                        onClick={(event) => event.stopPropagation()}
                                    >
                                        Ep {trial.episode_index + 1} ↗
                                    </a>
                                ) : (
                                    <span className={classes.muted}>—</span>
                                )}
                            </td>
                        </tr>
                    );
                })}
            </tbody>
        </table>
    );
};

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
    const [compareSceneIdx, setCompareSceneIdx] = useState<number | null>(null);
    const [editing, setEditing] = useState<SchemaEvaluationTrial | null>(null);
    const [isDeleting, setIsDeleting] = useState(false);
    const [isEditingSetup, setIsEditingSetup] = useState(false);
    const [rankBy, setRankBy] = useState<ModelRankBy>('success');
    const [modelSearch, setModelSearch] = useState('');
    const [unseenOnly, setUnseenOnly] = useState(false);
    const [vibe4Only, setVibe4Only] = useState(false);
    const [selectedSlot, setSelectedSlot] = useState<number | null>(null);
    const [trialResultFilter, setTrialResultFilter] = useState<'all' | 'success' | 'partial' | 'fail'>('all');
    const [trialSceneFilter, setTrialSceneFilter] = useState<string>('all');
    const runAgain = $api.useMutation('post', `${EVALUATION}/run-again`);
    const resetToDraft = $api.useMutation('post', RESET_TO_DRAFT, {
        meta: { invalidates: evaluationInvalidates(project_id, evaluation_id) },
    });
    const remove = $api.useMutation('delete', EVALUATION, {
        meta: { invalidates: evaluationInvalidates(project_id, evaluation_id) },
    });
    const robot = environments.find(({ id }) => id === evaluation.environment_id)?.name ?? 'Robot';
    const allTrials = useMemo(() => evaluation.trials ?? [], [evaluation.trials]);
    const recorded = allTrials.filter((trial) => trial.episode_index != null).length;
    const isUnfinished = evaluation.status !== 'finished';

    const visibleSlots = useMemo(() => {
        const q = modelSearch.trim().toLowerCase();
        const trainedIds = new Set((results?.models ?? []).filter((m) => m.trained_on_set).map((m) => m.model_id));
        const scoredMeta = evaluation.models.map((model, slot) => {
            const own = allTrials.filter((t) => trialBelongsToSlot(evaluation, t, slot));
            const scored = own.filter((t) => t.status === 'scored');
            const successes = scored.filter((t) => t.result === 'success').length;
            const itemAgg = isMultiEval(evaluation) ? aggregateItems(own, evaluation.multi_eval) : null;
            const rate = itemAgg ? (itemAgg.rate ?? -1) : scored.length > 0 ? successes / scored.length : -1;
            const vibes = own.map((t) => t.vibe_score).filter((v): v is number => typeof v === 'number');
            const avgVibe = avgNumber(vibes) ?? -1;
            const times = scored.map((t) => trialSeconds(t)).filter((s): s is number => s !== null);
            const avgTime = avgNumber(times) ?? Number.POSITIVE_INFINITY;
            return { model, slot, rate, avgVibe, avgTime };
        });
        const filtered = scoredMeta.filter(({ model, slot, avgVibe }) => {
            const label = modelDisplayName(evaluation, slot).toLowerCase();
            if (q && !label.includes(q) && !formatText(model).toLowerCase().includes(q)) {
                return false;
            }
            if (unseenOnly && trainedIds.has(model.model_id)) {
                return false;
            }
            if (vibe4Only && avgVibe < 4) {
                return false;
            }
            return true;
        });
        filtered.sort((a, b) => {
            if (rankBy === 'success') return b.rate - a.rate || b.avgVibe - a.avgVibe || a.slot - b.slot;
            if (rankBy === 'vibe') return b.avgVibe - a.avgVibe || b.rate - a.rate || a.slot - b.slot;
            if (rankBy === 'time') return a.avgTime - b.avgTime || b.rate - a.rate || a.slot - b.slot;
            return a.slot - b.slot;
        });
        return filtered.map(({ slot }) => slot);
    }, [allTrials, evaluation, modelSearch, rankBy, results?.models, unseenOnly, vibe4Only]);

    const visibleTrials = useMemo(() => {
        const visibleSet = new Set(visibleSlots);
        return allTrials.filter((trial) => {
            const slot = trialSlot(evaluation, trial);
            if (!visibleSet.has(slot)) return false;
            if (selectedSlot !== null && slot !== selectedSlot) return false;
            if (trialResultFilter === 'partial') {
                if (!isMultiEval(evaluation) || trial.status !== 'scored') return false;
                if (!trialItemCounts(trial, evaluation.multi_eval).isPartial) return false;
            } else if (trialResultFilter !== 'all' && trial.result !== trialResultFilter) {
                return false;
            }
            if (trialSceneFilter !== 'all' && trial.scene_id !== trialSceneFilter) return false;
            return true;
        });
    }, [allTrials, evaluation, selectedSlot, trialResultFilter, trialSceneFilter, visibleSlots]);

    const onRunAgain = async () => {
        const draft = await runAgain.mutateAsync({ params: { path: { project_id, evaluation_id } } });
        const state: SetupLocationState = { sceneSetChange: draft.scene_set };
        navigate(newEvaluationUrl(project_id, { draftId: draft.id }), { state });
    };
    const onResetToDraft = async () => {
        setIsEditingSetup(false);
        const draft = await resetToDraft.mutateAsync({ params: { path: { project_id, evaluation_id } } });
        const state: SetupLocationState = { sceneSetChange: draft.scene_set };
        navigate(newEvaluationUrl(project_id, { draftId: draft.id }), { state });
    };
    const onDelete = async () => {
        await remove.mutateAsync({ params: { path: { project_id, evaluation_id }, query: { recordings: 'keep' } } });
        navigate(paths.project.evaluations.index({ project_id }));
    };

    const openPos = open !== null ? visibleTrials.findIndex((t) => t.index === open.index) : -1;

    return (
        <div className={classes.page}>
            <header className={classes.header}>
                <div>
                    <h1 className={classes.title}>
                        {formatWhen(evaluationWhen(evaluation))}
                        {isMultiEval(evaluation) && (
                            <span className={classes.multiTag}>
                                {multiEvalSummaryLabel(evaluation.multi_eval, evaluation.scenes)}
                            </span>
                        )}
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
                    <Button variant='secondary' href={newEvaluationUrl(project_id, { editId: evaluation_id })}>
                        Edit setup
                    </Button>
                    <Button variant='secondary' onPress={() => void onRunAgain()}>
                        <Icon>
                            <Copy />
                        </Icon>
                        <Text>Clone &amp; edit</Text>
                    </Button>
                    {isUnfinished && (
                        <Button variant='accent' href={paths.project.evaluations.run({ project_id, evaluation_id })}>
                            Resume
                        </Button>
                    )}
                    <MenuTrigger>
                        <ActionButton isQuiet aria-label='More'>
                            <MoreMenu />
                        </ActionButton>
                        <Menu
                            onAction={(key) => {
                                if (key === 'edit') {
                                    navigate(newEvaluationUrl(project_id, { editId: evaluation_id }));
                                } else if (key === 'clone') {
                                    void onRunAgain();
                                } else if (key === 'reset-draft') {
                                    setIsEditingSetup(true);
                                } else if (key === 'delete') {
                                    setIsDeleting(true);
                                }
                            }}
                        >
                            <Item key='edit'>Edit setup</Item>
                            <Item key='clone'>Clone &amp; edit</Item>
                            <Item key='reset-draft'>Reset &amp; delete results…</Item>
                            <Item key='delete'>Delete…</Item>
                        </Menu>
                    </MenuTrigger>
                </div>
            </header>
            <section className={classes.card}>
                <Grid
                    evaluation={evaluation}
                    results={results?.models ?? []}
                    rankBy={rankBy}
                    onRankBy={setRankBy}
                    modelSearch={modelSearch}
                    onModelSearch={setModelSearch}
                    unseenOnly={unseenOnly}
                    onUnseenOnly={setUnseenOnly}
                    vibe4Only={vibe4Only}
                    onVibe4Only={setVibe4Only}
                    selectedSlot={selectedSlot}
                    onSelectSlot={setSelectedSlot}
                    visibleSlots={visibleSlots}
                    onOpen={setOpen}
                    onCompareScene={setCompareSceneIdx}
                />
            </section>
            <div className={classes.trialsHead}>
                <h2 className={classes.section}>
                    Trials <span className={classes.muted}>{evaluation.n_scored} scored</span>
                </h2>
                <div className={classes.trialFilters}>
                    <Picker
                        aria-label='Filter trials by result'
                        width='size-1600'
                        selectedKey={trialResultFilter}
                        onSelectionChange={(key) =>
                            key !== null && setTrialResultFilter(key as 'all' | 'success' | 'partial' | 'fail')
                        }
                        items={
                            isMultiEval(evaluation)
                                ? [
                                      { id: 'all', label: 'All results' },
                                      { id: 'success', label: 'Full pass only' },
                                      { id: 'partial', label: 'Partial only' },
                                      { id: 'fail', label: 'Fail / partial' },
                                  ]
                                : [
                                      { id: 'all', label: 'All results' },
                                      { id: 'success', label: 'Success only' },
                                      { id: 'fail', label: 'Fail only' },
                                  ]
                        }
                    >
                        {(item) => <Item key={item.id}>{item.label}</Item>}
                    </Picker>
                    {evaluation.scenes.length > 1 && (
                        <Picker
                            aria-label='Filter trials by scene'
                            width='size-2000'
                            selectedKey={trialSceneFilter}
                            onSelectionChange={(key) => key !== null && setTrialSceneFilter(String(key))}
                            items={[
                                { id: 'all', label: 'All scenes' },
                                ...evaluation.scenes.map((scene, idx) => ({
                                    id: scene.id,
                                    label: `Scene ${idx + 1} · ${scene.name}`,
                                })),
                            ]}
                        >
                            {(item) => <Item key={item.id}>{item.label}</Item>}
                        </Picker>
                    )}
                </div>
            </div>
            <section className={classes.card}>
                <Trials evaluation={evaluation} trials={visibleTrials} onOpen={setOpen} />
            </section>
            <DialogContainer onDismiss={() => setCompareSceneIdx(null)}>
                {compareSceneIdx !== null && evaluation.scenes[compareSceneIdx] !== undefined && (
                    <SceneGhostReplayDialog
                        evaluation={evaluation}
                        scene={evaluation.scenes[compareSceneIdx]}
                        sceneIndex={compareSceneIdx}
                        close={() => setCompareSceneIdx(null)}
                    />
                )}
            </DialogContainer>
            <DialogContainer onDismiss={() => setOpen(null)}>
                {open !== null && (
                    <TrialSheet
                        evaluation={evaluation}
                        trial={allTrials[open.index] ?? open}
                        hasPrev={openPos > 0}
                        hasNext={openPos >= 0 && openPos < visibleTrials.length - 1}
                        onStep={(delta) => {
                            const next = visibleTrials[openPos + delta];
                            if (next) {
                                setOpen(next);
                            }
                        }}
                        close={() => setOpen(null)}
                        onEdit={() => {
                            setEditing(allTrials[open.index] ?? open);
                            setOpen(null);
                        }}
                    />
                )}
            </DialogContainer>
            <DialogContainer onDismiss={() => setEditing(null)}>
                {editing !== null && (
                    <TrialEditorDialog
                        evaluation={evaluation}
                        trial={editing}
                        close={() => setEditing(null)}
                        onRerun={() => navigate(paths.project.evaluations.run({ project_id, evaluation_id }))}
                    />
                )}
            </DialogContainer>
            <DialogContainer onDismiss={() => setIsEditingSetup(false)}>
                {isEditingSetup && (
                    <AlertDialog
                        title='Edit this evaluation’s setup?'
                        variant='destructive'
                        primaryActionLabel='Delete results & edit'
                        secondaryActionLabel='Clone instead'
                        cancelLabel='Cancel'
                        onPrimaryAction={() => void onResetToDraft()}
                        onSecondaryAction={() => {
                            setIsEditingSetup(false);
                            void onRunAgain();
                        }}
                    >
                        {`Changing parameters deletes this evaluation’s trial results (${evaluation.n_scored} ` +
                            `scored). Recorded episodes (${recorded}) stay in Datasets. Choose “Clone instead” to ` +
                            'keep this evaluation intact.'}
                    </AlertDialog>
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
