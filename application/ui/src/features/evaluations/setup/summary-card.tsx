import { ReactNode, useState } from 'react';

import {
    Button,
    Content,
    ContextualHelp,
    Heading,
    Item,
    Picker,
    Text,
    Tooltip,
    TooltipTrigger,
} from '@geti-ui/ui';
import { Add, Remove } from '@geti-ui/ui/icons';

import { SchemaExecutionConfig, SchemaModel } from '../../../api/openapi-spec';
import { countSceneChanges, countSwaps, distinctOrders, ORDER_LABELS, planSchedule, ScheduleOrder } from '../schedule';
import { LabelColor } from '../labels';
import { SlotSwatch } from '../slot-swatch';
import { executionModeShort } from './models-card';
import { DraftBody } from './use-evaluation-draft';

import classes from './setup-page.module.css';

const EXECUTION_MODES: { id: SchemaExecutionConfig['mode']; label: string }[] = [
    { id: 'sync', label: 'Synchronous' },
    { id: 'async', label: 'Asynchronous' },
    { id: 'rtc', label: 'Real-time chunking (RTC)' },
];

const DEFAULT_CONTROL: NonNullable<DraftBody['control']> = {
    hz: 30,
    execution: { mode: 'sync', request_threshold: 0.5 },
    grace_s: 3,
};

/** The schedule shows this many scenes before "N more". */
export const SCHEDULE_ROWS = 3;
const TIME_STEP_S = 15;
/** What a trial costs besides its time limit: the reset between trials, roughly. */
const RESET_S = 20;

const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? '' : 's'}`;

export const changesText = (modelChanges: number, sceneChanges: number) =>
    `${plural(modelChanges, 'model change')} · ${plural(sceneChanges, 'scene change')}`;

/** "about 8 min": the trials at their time limit, plus a reset each. */
export const durationText = (total: number, timeLimit: number | null) =>
    `about ${Math.max(1, Math.round((total * ((timeLimit ?? 60) + RESET_S)) / 60))} min`;

const Help = ({ title, children }: { title: string; children: ReactNode }) => (
    <ContextualHelp variant='info'>
        <Heading>{title}</Heading>
        <Content>
            <Text>{children}</Text>
        </Content>
    </ContextualHelp>
);

const Stepper = ({
    label,
    help,
    value,
    text,
    onChange,
    min,
    max,
    step = 1,
}: {
    label: string;
    help?: { title: string; body: ReactNode };
    value: number;
    text: string;
    onChange: (value: number) => void;
    min: number;
    max: number;
    step?: number;
}) => (
    <div>
        <div className={classes.fieldHead}>
            <span className={classes.fieldLabel} id={`${label}-label`}>
                {label}
            </span>
            {help && <Help title={help.title}>{help.body}</Help>}
        </div>
        <div className={classes.stepper} role='group' aria-labelledby={`${label}-label`}>
            <button
                type='button'
                aria-label={`Less ${label.toLowerCase()}`}
                disabled={value <= min}
                onClick={() => onChange(Math.max(min, Number((value - step).toFixed(4))))}
            >
                <Remove width={14} height={14} />
            </button>
            <output aria-label={label}>{text}</output>
            <button
                type='button'
                aria-label={`More ${label.toLowerCase()}`}
                disabled={value >= max}
                onClick={() => onChange(Math.min(max, Number((value + step).toFixed(4))))}
            >
                <Add width={14} height={14} />
            </button>
        </div>
    </div>
);

/** The order of trials: scene by scene, the models in sequence ("s26c → r15"), three scenes then "N more". */
const Schedule = ({
    names,
    colors,
    plan,
    sceneCount,
}: {
    names: string[];
    colors: (LabelColor | null | undefined)[];
    plan: ReturnType<typeof planSchedule>;
    sceneCount: number;
}) => {
    const [isOpen, setIsOpen] = useState(false);
    const rows = Array.from({ length: sceneCount }, (_, sceneIndex) => {
        const runs = plan.filter((run) => run.sceneIndex === sceneIndex);
        const sequence: { modelIndex: number; count: number }[] = [];
        runs.forEach((run) => {
            const last = sequence.at(-1);
            if (last?.modelIndex === run.modelIndex) {
                last.count++;
            } else {
                sequence.push({ modelIndex: run.modelIndex, count: 1 });
            }
        });
        return { sceneIndex, sequence };
    });
    const shown = isOpen ? rows : rows.slice(0, SCHEDULE_ROWS);
    return (
        <div className={classes.schedule} aria-label='Schedule'>
            {shown.map(({ sceneIndex, sequence }) => (
                <div key={sceneIndex} className={classes.scheduleRow} data-testid='schedule-row'>
                    <span className={classes.muted}>Scene {sceneIndex + 1}</span>
                    <span className={classes.scheduleSeq}>
                        {sequence.map(({ modelIndex, count }, index) => (
                            <span key={index} className={classes.scheduleModel}>
                                {index > 0 && <span aria-hidden>→</span>}
                                <SlotSwatch slot={modelIndex} color={colors[modelIndex]} />
                                {names[modelIndex]}
                                {count > 1 && <span className={classes.muted}>×{count}</span>}
                            </span>
                        ))}
                    </span>
                </div>
            ))}
            {rows.length > SCHEDULE_ROWS && !isOpen && (
                <button type='button' className={classes.more} onClick={() => setIsOpen(true)}>
                    {rows.length - SCHEDULE_ROWS} more
                </button>
            )}
        </div>
    );
};

/** One device for every model; "Mixed" when a copied run's models ran on different ones. */
export const deviceSelection = (body: DraftBody): string => {
    const devices = new Set((body.models ?? []).map((model) => model.device ?? body.device ?? 'auto'));
    return devices.size > 1 ? 'mixed' : ([...devices][0] ?? body.device ?? 'auto');
};

const DEVICES = [
    { id: 'auto', label: 'Auto' },
    { id: 'CPU', label: 'CPU' },
    { id: 'GPU', label: 'GPU' },
    { id: 'NPU', label: 'NPU' },
];

export const SummaryCard = ({
    body,
    models,
    sceneCount,
    update,
    why,
    notice = null,
    isStarting,
    onStart,
    submitLabel = 'Start evaluation',
    runSettings,
}: {
    body: DraftBody;
    models: SchemaModel[];
    sceneCount: number;
    update: (change: (body: DraftBody) => DraftBody) => void;
    /** Why Start is off, or ``null``. */
    why: string | null;
    /** Why the last save or Start failed, beside Start (which stays on: it saves again first). */
    notice?: string | null;
    isStarting: boolean;
    onStart: () => void;
    /** Primary submit button label ("Start evaluation" for a new draft, "Save changes" when editing). */
    submitLabel?: string;
    /** Run again: the control loop the copied run used. */
    runSettings: ReactNode;
}) => {
    const picked = body.models ?? [];
    const control = body.control ?? DEFAULT_CONTROL;
    const execution = control.execution ?? DEFAULT_CONTROL.execution;
    const mode: SchemaExecutionConfig['mode'] = execution.mode ?? 'sync';
    const names = picked.map((entry) => {
        const baseName = models.find((model) => model.id === entry.model_id)?.name ?? '—';
        const isDup = picked.filter((o) => o.model_id === entry.model_id).length > 1;
        return isDup ? `${baseName} (${executionModeShort(entry.execution?.mode ?? mode)})` : baseName;
    });
    const colors = picked.map((entry) => entry.color);
    const perScene = body.trials_per_scene ?? 1;
    const timeLimit = body.time_limit_s ?? null;
    const orders = distinctOrders(sceneCount, picked.length, perScene);
    const order: ScheduleOrder = orders.includes(body.order ?? 'blocked') ? (body.order ?? 'blocked') : orders[0];
    const plan = planSchedule(sceneCount, picked.length, perScene, order);
    const total = plan.length;
    const device = deviceSelection(body);
    const hasThresholdModel =
        mode === 'sync' ||
        mode === 'async' ||
        picked.some((m) => m.execution?.mode === 'sync' || m.execution?.mode === 'async');
    const hasRtcModel = mode === 'rtc' || picked.some((m) => m.execution?.mode === 'rtc');
    const horizon = execution.execution_horizon ?? 25;
    const guidance = execution.max_guidance_weight ?? 5;
    const requestThreshold = execution.request_threshold ?? 0.5;
    const initialLatency = execution.initial_latency_s ?? null;
    const updateExecution = (change: Partial<SchemaExecutionConfig>) =>
        update((current) => {
            const base = current.control ?? DEFAULT_CONTROL;
            const nextShared = { ...(base.execution ?? DEFAULT_CONTROL.execution), ...change };
            // Propagate tuning parameter changes (not mode) to per-model overrides of the same mode
            const paramPatch: Partial<SchemaExecutionConfig> = { ...change };
            delete paramPatch.mode;
            const hasParamPatch = Object.keys(paramPatch).length > 0;
            return {
                ...current,
                control: {
                    ...base,
                    execution: nextShared,
                },
                ...(hasParamPatch
                    ? {
                          models: (current.models ?? []).map((m) =>
                              m.execution ? { ...m, execution: { ...m.execution, ...paramPatch } } : m
                          ),
                      }
                    : {}),
            };
        });
    const planFor = (candidate: ScheduleOrder) => planSchedule(sceneCount, picked.length, perScene, candidate);
    const swapsOf = (candidate: ScheduleOrder) => countSwaps(planFor(candidate).map((run) => run.modelIndex));

    return (
        <aside className={`${classes.card} ${classes.summary}`} aria-label='Summary'>
            <div className={classes.summaryScroll}>
                <div className={classes.two}>
                    <Stepper
                        label='Trials per scene'
                        help={{
                            title: 'Trials per scene',
                            body:
                                'How many times each model runs on each scene. Total trials = models × scenes × ' +
                                'trials per scene. More repeats tighten confidence intervals.',
                        }}
                        value={perScene}
                        text={String(perScene)}
                        min={1}
                        max={100}
                        onChange={(value) => update((current) => ({ ...current, trials_per_scene: value }))}
                    />
                    <Stepper
                        label='Time limit'
                        help={{
                            title: 'Per-trial time limit',
                            body:
                                'When the clock runs out, Studio stops the model, holds the arm, saves the episode, ' +
                                'and scores the trial as Fail with the Timeout label.',
                        }}
                        value={timeLimit ?? 60}
                        text={`${timeLimit ?? 60} s`}
                        min={TIME_STEP_S}
                        max={600}
                        step={TIME_STEP_S}
                        onChange={(value) => update((current) => ({ ...current, time_limit_s: value }))}
                    />
                </div>
                {picked.length > 1 && sceneCount > 0 && (
                    <div>
                        <div className={classes.fieldHead}>
                            <span className={classes.fieldLabel}>Order</span>
                            <Help title='Trial order'>
                                Interleaving reduces drift bias between models. Reverse each scene (AB / BA) keeps model
                                swaps low; Alternate (ABBA) swaps every trial for maximum fairness.
                            </Help>
                        </div>
                        <div className={classes.orders} role='radiogroup' aria-label='Order'>
                            {orders.map((candidate) => (
                                <button
                                    key={candidate}
                                    type='button'
                                    role='radio'
                                    aria-checked={candidate === order}
                                    className={classes.order}
                                    onClick={() => update((current) => ({ ...current, order: candidate }))}
                                >
                                    <span className={classes.radio} aria-hidden />
                                    <span>{ORDER_LABELS[candidate]}</span>
                                    <span className={classes.orderChanges}>
                                        {`${swapsOf(candidate)} model change${swapsOf(candidate) === 1 ? '' : 's'}`}
                                    </span>
                                </button>
                            ))}
                        </div>
                        <Schedule names={names} colors={colors} plan={plan} sceneCount={sceneCount} />
                        <span className={classes.muted}>
                            {changesText(countSwaps(plan.map((run) => run.modelIndex)), countSceneChanges(plan))}
                        </span>
                    </div>
                )}
                <div>
                    <div className={classes.fieldHead}>
                        <span className={classes.fieldLabel}>Device</span>
                        <Help title='Inference device'>
                            Hardware accelerator used to run each model. Auto selects the fastest available device
                            (typically GPU on this machine).
                        </Help>
                    </div>
                    <Picker
                        aria-label='Device'
                        width='100%'
                        items={device === 'mixed' ? [...DEVICES, { id: 'mixed', label: 'Mixed' }] : DEVICES}
                        disabledKeys={['mixed']}
                        selectedKey={device}
                        onSelectionChange={(key) =>
                            key !== null &&
                            key !== 'mixed' &&
                            update((current) => ({
                                ...current,
                                device: String(key),
                                models: (current.models ?? []).map((model) => ({ ...model, device: null })),
                            }))
                        }
                    >
                        {(item) => <Item key={item.id}>{item.label}</Item>}
                    </Picker>
                </div>
                <div>
                    <div className={classes.fieldHead}>
                        <span className={classes.fieldLabel}>Default execution</span>
                        <Help title='Default execution mode'>
                            Applies to every model unless overridden in its row under Models. Synchronous waits for each
                            new chunk before moving. Asynchronous requests the next chunk while the current one plays.
                            Real-time chunking (RTC) infers in the background and smoothly blends into the next chunk.
                        </Help>
                    </div>
                    <Picker
                        aria-label='Default execution'
                        width='100%'
                        items={EXECUTION_MODES}
                        selectedKey={mode}
                        onSelectionChange={(key) =>
                            key !== null &&
                            updateExecution({
                                mode: key as SchemaExecutionConfig['mode'],
                                ...(key === 'rtc'
                                    ? {
                                          execution_horizon: execution.execution_horizon ?? 25,
                                          max_guidance_weight: execution.max_guidance_weight ?? 5,
                                      }
                                    : {}),
                            })
                        }
                    >
                        {(item) => <Item key={item.id}>{item.label}</Item>}
                    </Picker>
                </div>
                {hasThresholdModel && (
                    <div className={classes.rtcBox}>
                        <Stepper
                            label='Request threshold'
                            help={{
                                title: 'Request threshold (0–1, Sync & Async)',
                                body:
                                    'Re-infers once this fraction of the current action chunk remains in the queue ' +
                                    '(used by both Synchronous and Asynchronous execution). Set to 0.00 to drain the ' +
                                    'entire chunk before requesting the next one; 0.50 re-infers halfway through.',
                            }}
                            value={requestThreshold}
                            text={requestThreshold.toFixed(2)}
                            min={0}
                            max={0.95}
                            step={0.05}
                            onChange={(value) => updateExecution({ request_threshold: value })}
                        />
                    </div>
                )}
                {hasRtcModel && (
                    <div className={classes.rtcBox}>
                        <div className={classes.two}>
                            <Stepper
                                label='RTC horizon'
                                help={{
                                    title: 'RTC horizon (steps)',
                                    body:
                                        'How many upcoming steps of the current chunk guide the start of the next ' +
                                        'chunk (capped at half the chunk). Higher = smoother handoff; ' +
                                        'lower = faster reaction.',
                                }}
                                value={horizon}
                                text={String(horizon)}
                                min={1}
                                max={100}
                                onChange={(value) => updateExecution({ execution_horizon: value })}
                            />
                            <Stepper
                                label='Guidance weight'
                                help={{
                                    title: 'Guidance weight',
                                    body:
                                        'How strongly the new chunk is pulled toward the remaining queued actions ' +
                                        'during handoff. Higher sticks closer to the old trajectory; ' +
                                        '0 turns guidance off.',
                                }}
                                value={guidance}
                                text={String(guidance)}
                                min={0}
                                max={10}
                                step={0.5}
                                onChange={(value) => updateExecution({ max_guidance_weight: value })}
                            />
                        </div>
                        <div>
                            <div className={classes.fieldHead}>
                                <span className={classes.fieldLabel}>Initial latency</span>
                                <Help title='Initial latency estimate (seconds)'>
                                    Starting estimate of model inference time so RTC predicts where the arm will be when
                                    the next chunk arrives. Auto measures it automatically during warmup. This does not
                                    add an artificial wait before starting.
                                </Help>
                            </div>
                            <div className={classes.latencyRow}>
                                <Picker
                                    aria-label='Initial latency mode'
                                    width='100%'
                                    items={[
                                        { id: 'auto', label: 'Auto (measured)' },
                                        { id: 'custom', label: 'Custom (seconds)' },
                                    ]}
                                    selectedKey={initialLatency === null ? 'auto' : 'custom'}
                                    onSelectionChange={(key) => {
                                        if (key === 'auto') {
                                            updateExecution({ initial_latency_s: null });
                                        } else if (key === 'custom') {
                                            updateExecution({ initial_latency_s: initialLatency ?? 0.15 });
                                        }
                                    }}
                                >
                                    {(item) => <Item key={item.id}>{item.label}</Item>}
                                </Picker>
                                {initialLatency !== null && (
                                    <div className={classes.stepper} role='group' aria-label='Initial latency seconds'>
                                        <button
                                            type='button'
                                            aria-label='Less initial latency'
                                            disabled={initialLatency <= 0.05}
                                            onClick={() =>
                                                updateExecution({
                                                    initial_latency_s: Math.max(
                                                        0.05,
                                                        Number((initialLatency - 0.05).toFixed(2))
                                                    ),
                                                })
                                            }
                                        >
                                            <Remove width={14} height={14} />
                                        </button>
                                        <output aria-label='Initial latency'>{`${initialLatency.toFixed(2)}s`}</output>
                                        <button
                                            type='button'
                                            aria-label='More initial latency'
                                            disabled={initialLatency >= 5}
                                            onClick={() =>
                                                updateExecution({
                                                    initial_latency_s: Math.min(
                                                        5,
                                                        Number((initialLatency + 0.05).toFixed(2))
                                                    ),
                                                })
                                            }
                                        >
                                            <Add width={14} height={14} />
                                        </button>
                                    </div>
                                )}
                            </div>
                        </div>
                    </div>
                )}
                {runSettings}
            </div>
            <div className={classes.footer}>
                <div className={classes.total} aria-label='Total'>
                    <b>{total}</b>
                    <span>{total ? `trials · ${durationText(total, timeLimit)}` : 'trials'}</span>
                </div>
                <TooltipTrigger isDisabled={why === null}>
                    <div>
                        <Button
                            variant='accent'
                            width='100%'
                            isDisabled={why !== null}
                            isPending={isStarting}
                            onPress={onStart}
                        >
                            {submitLabel}
                        </Button>
                    </div>
                    <Tooltip>{why ?? ''}</Tooltip>
                </TooltipTrigger>
                {why !== null && <span className={classes.why}>{why}</span>}
                {notice && (
                    <span className={classes.problem} role='alert'>
                        {notice}
                    </span>
                )}
            </div>
        </aside>
    );
};
