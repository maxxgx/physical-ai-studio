import { useState } from 'react';

import { Button } from '@geti-ui/ui';
import { clsx } from 'clsx';

import { SchemaEvaluation, SchemaEvaluationTrial } from '../../../api/openapi-spec';
import { LiveTrial, useEvaluationContext } from '../evaluation-context';
import { labelsOf, resultLabel } from '../labels';
import { trialNumber, trialScene } from './trial-phase';

import shared from '../evaluations.module.css';
import classes from './run.module.css';

const BEFORE = 2;
const AFTER = 3;

/** The trial on screen (running, waiting for its score, or next to run) and the one after it. */
const currentAndNext = (evaluation: SchemaEvaluation) => {
    const current = evaluation.current_trial ?? evaluation.next_trial ?? null;
    const next =
        (evaluation.trials ?? []).find((trial) => trial.status === 'pending' && trial.index > (current ?? -1))?.index ??
        null;
    return { current, next };
};

const statusOf = (trial: SchemaEvaluationTrial, current: number | null, next: number | null) => {
    if (trial.status === 'scored') {
        return { label: 'Done', className: classes.done };
    }
    if (trial.index === current) {
        return { label: 'Current', className: classes.current };
    }
    if (trial.index === next) {
        return { label: 'Next', className: classes.next };
    }
    return { label: '', className: '' };
};

/** What a trial shows in its last column: its result (and how many labels) once scored, else what it waits for. */
const TrialState = ({
    evaluation,
    trial,
    previous,
    live,
}: {
    evaluation: SchemaEvaluation;
    trial: SchemaEvaluationTrial;
    previous: SchemaEvaluationTrial | undefined;
    /** What the control card says of this trial, if it is the one on screen. */
    live: LiveTrial | null;
}) => {
    if (trial.status === 'scored') {
        const labels = labelsOf(evaluation, trial);
        return (
            <span
                className={clsx(shared.tonePill, trial.result === 'success' ? shared.success : shared.failure)}
                title={labels.map(({ name }) => name).join(', ') || undefined}
            >
                {resultLabel(trial.result)}
                {labels.length > 0 ? ` · ${labels.length === 1 ? labels[0].name : `${labels.length} labels`}` : ''}
            </span>
        );
    }
    if (live !== null && live.index === trial.index) {
        return <span className={classes[live.tone]}>{live.label}</span>;
    }
    if (trial.status === 'running') {
        return <span className={classes.running}>Running</span>;
    }
    if (trial.status === 'stopped') {
        return trial.ended_by === 'session_closed' ? (
            <span className={classes.interrupted}>Interrupted</span>
        ) : (
            <span className={classes.muted}>Success or Fail?</span>
        );
    }
    const swap = previous !== undefined && previous.model_id !== trial.model_id;
    return <span className={classes.muted}>{swap ? 'Model swap' : '—'}</span>;
};

/** Success over scored trials per model so far, for the schedule's right column. */
const ModelScores = ({ evaluation }: { evaluation: SchemaEvaluation }) => {
    return (
        <dl className={classes.scores} aria-label='Success over scored trials, per model'>
            {evaluation.models.map((model, index) => {
                const scored = (evaluation.trials ?? []).filter(
                    (trial) => trial.model_id === model.model_id && trial.status === 'scored'
                );
                const successes = scored.filter((trial) => trial.result === 'success').length;
                return (
                    <div key={model.model_id} className={classes.scoreRow}>
                        <dt title={model.name}>
                            <span className={clsx(classes.modelChip, classes[`model${index}`])} aria-hidden>
                                {String.fromCharCode(65 + index)}
                            </span>
                            <span className={classes.truncate}>{model.name}</span>
                        </dt>
                        <dd className={shared.tabular}>{scored.length > 0 ? `${successes}/${scored.length}` : '—'}</dd>
                    </div>
                );
            })}
        </dl>
    );
};

/** The trials around the current one (or all of them), and the running score per model. */
export const ScheduleList = ({ evaluation }: { evaluation: SchemaEvaluation }) => {
    const [showAll, setShowAll] = useState(false);
    const { liveTrial } = useEvaluationContext();
    const trials = evaluation.trials ?? [];
    const focus = evaluation.current_trial ?? evaluation.next_trial ?? trials.length - 1;
    const from = showAll ? 0 : Math.max(0, focus - BEFORE);
    const to = showAll ? trials.length : Math.min(trials.length, focus + AFTER + 1);
    const shown = trials.slice(from, to);
    const { current, next } = currentAndNext(evaluation);

    return (
        <section className={classes.schedule} aria-label='Schedule'>
            <div className={classes.scheduleHeader}>
                <span className={classes.cardTitle}>Schedule</span>
                <span className={classes.muted}>Success / scored</span>
            </div>
            <div className={classes.scheduleBody}>
                <ol className={classes.trialList} start={from + 1}>
                    {shown.map((trial) => {
                        const status = statusOf(trial, current, next);
                        const model = evaluation.models.findIndex((candidate) => candidate.model_id === trial.model_id);
                        return (
                            <li
                                key={trial.index}
                                className={clsx(classes.trialRow, status.className)}
                                aria-current={status.label === 'Current' ? 'step' : undefined}
                            >
                                <span className={classes.trialStatus}>
                                    {status.label === 'Done' ? '✓ ' : status.label === 'Current' ? '▸ ' : ''}
                                    {status.label}
                                </span>
                                <span className={clsx(classes.trialIndex, shared.tabular)}>
                                    {trialNumber(trial.index)}
                                </span>
                                <span className={classes.trialScene}>{trialScene(evaluation, trial)?.name}</span>
                                <span className={classes.trialModel} title={evaluation.models[model]?.name}>
                                    <span className={clsx(classes.modelChip, classes[`model${model}`])} aria-hidden>
                                        {String.fromCharCode(65 + Math.max(0, model))}
                                    </span>
                                    <span className={classes.truncate}>{evaluation.models[model]?.name}</span>
                                </span>
                                <TrialState
                                    evaluation={evaluation}
                                    trial={trial}
                                    previous={trials[trial.index - 1]}
                                    live={liveTrial}
                                />
                            </li>
                        );
                    })}
                </ol>
                <ModelScores evaluation={evaluation} />
            </div>
            {trials.length > shown.length || showAll ? (
                <Button variant='secondary' isQuiet onPress={() => setShowAll(!showAll)}>
                    {showAll ? 'Show fewer' : `Show all ${trials.length} trials`}
                </Button>
            ) : null}
        </section>
    );
};
