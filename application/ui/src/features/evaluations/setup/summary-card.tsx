import { ReactNode, useState } from 'react';

import { Button, Item, Picker, Tooltip, TooltipTrigger } from '@geti-ui/ui';
import { Add, Remove } from '@geti-ui/ui/icons';

import {
    SchemaDraftProblem,
    SchemaEnvironmentOutput,
    SchemaExecutionConfig,
    SchemaModel,
} from '../../../api/openapi-spec';
import { countSceneChanges, countSwaps, distinctOrders, ORDER_LABELS, planSchedule, ScheduleOrder } from '../schedule';
import { SlotSwatch } from '../slot-swatch';
import { problemsFor } from './models-card';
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

const Stepper = ({
    label,
    value,
    text,
    onChange,
    min,
    max,
    step = 1,
}: {
    label: string;
    value: number;
    text: string;
    onChange: (value: number) => void;
    min: number;
    max: number;
    step?: number;
}) => (
    <div>
        <span className={classes.fieldLabel} id={`${label}-label`}>
            {label}
        </span>
        <div className={classes.stepper} role='group' aria-labelledby={`${label}-label`}>
            <button
                type='button'
                aria-label={`Less ${label.toLowerCase()}`}
                disabled={value <= min}
                onClick={() => onChange(Math.max(min, value - step))}
            >
                <Remove width={14} height={14} />
            </button>
            <output aria-label={label}>{text}</output>
            <button
                type='button'
                aria-label={`More ${label.toLowerCase()}`}
                disabled={value >= max}
                onClick={() => onChange(Math.min(max, value + step))}
            >
                <Add width={14} height={14} />
            </button>
        </div>
    </div>
);

/** The order of trials: scene by scene, the models in sequence ("s26c → r15"), three scenes then "N more". */
const Schedule = ({
    names,
    plan,
    sceneCount,
}: {
    names: string[];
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
                                <SlotSwatch slot={modelIndex} />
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
    problems,
    environments,
    models,
    sceneCount,
    update,
    why,
    notice = null,
    isStarting,
    onStart,
    runSettings,
}: {
    body: DraftBody;
    problems: SchemaDraftProblem[];
    environments: SchemaEnvironmentOutput[];
    models: SchemaModel[];
    sceneCount: number;
    update: (change: (body: DraftBody) => DraftBody) => void;
    /** Why Start is off, or ``null``. */
    why: string | null;
    /** Why the last save or Start failed, beside Start (which stays on: it saves again first). */
    notice?: string | null;
    isStarting: boolean;
    onStart: () => void;
    /** Run again: the control loop the copied run used. */
    runSettings: ReactNode;
}) => {
    const picked = body.models ?? [];
    const names = picked.map(({ model_id }) => models.find((model) => model.id === model_id)?.name ?? '—');
    const perScene = body.trials_per_scene ?? 1;
    const timeLimit = body.time_limit_s ?? null;
    const orders = distinctOrders(sceneCount, picked.length, perScene);
    const order: ScheduleOrder = orders.includes(body.order ?? 'blocked') ? (body.order ?? 'blocked') : orders[0];
    const plan = planSchedule(sceneCount, picked.length, perScene, order);
    const total = plan.length;
    const device = deviceSelection(body);
    const control = body.control ?? DEFAULT_CONTROL;
    const execution = control.execution ?? DEFAULT_CONTROL.execution;
    const mode: SchemaExecutionConfig['mode'] = execution.mode ?? 'sync';
    const horizon = execution.execution_horizon ?? 25;
    const guidance = execution.max_guidance_weight ?? 5;
    const updateExecution = (change: Partial<SchemaExecutionConfig>) =>
        update((current) => {
            const base = current.control ?? DEFAULT_CONTROL;
            return {
                ...current,
                control: {
                    ...base,
                    execution: { ...(base.execution ?? DEFAULT_CONTROL.execution), ...change },
                },
            };
        });
    const robotProblem = problemsFor(problems, 'environment_id').find((item) => item.code !== 'no_environment');
    const planFor = (candidate: ScheduleOrder) => planSchedule(sceneCount, picked.length, perScene, candidate);
    const swapsOf = (candidate: ScheduleOrder) => countSwaps(planFor(candidate).map((run) => run.modelIndex));

    return (
        <aside className={`${classes.card} ${classes.summary}`} aria-label='Summary'>
            <div className={classes.summaryScroll}>
                <div>
                    <Picker
                        label='Robot'
                        width='100%'
                        placeholder='Pick a robot'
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
                </div>
                <div className={classes.two}>
                    <Stepper
                        label='Trials per scene'
                        value={perScene}
                        text={String(perScene)}
                        min={1}
                        max={100}
                        onChange={(value) => update((current) => ({ ...current, trials_per_scene: value }))}
                    />
                    <Stepper
                        label='Time limit'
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
                        <span className={classes.fieldLabel}>Order</span>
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
                        <Schedule names={names} plan={plan} sceneCount={sceneCount} />
                        <span className={classes.muted}>
                            {changesText(countSwaps(plan.map((run) => run.modelIndex)), countSceneChanges(plan))}
                        </span>
                    </div>
                )}
                <Picker
                    label='Device'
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
                <Picker
                    label='Execution'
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
                {mode === 'rtc' && (
                    <div className={classes.two}>
                        <Stepper
                            label='RTC horizon'
                            value={horizon}
                            text={String(horizon)}
                            min={1}
                            max={100}
                            onChange={(value) => updateExecution({ execution_horizon: value })}
                        />
                        <Stepper
                            label='Guidance weight'
                            value={guidance}
                            text={String(guidance)}
                            min={0}
                            max={10}
                            step={0.5}
                            onChange={(value) => updateExecution({ max_guidance_weight: value })}
                        />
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
                            Start evaluation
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
