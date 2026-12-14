import { CSSProperties } from 'react';

import {
    ActionButton,
    Content,
    Dialog,
    DialogTrigger,
    Heading,
    Icon,
    Item,
    Picker,
    Text,
    Tooltip,
    TooltipTrigger,
} from '@geti-ui/ui';
import { Add, Close } from '@geti-ui/ui/icons';

import {
    SchemaDraftModel,
    SchemaDraftProblem,
    SchemaExecutionConfig,
    SchemaModel,
} from '../../../api/openapi-spec';
import { defaultBackend } from '../../models/backend-selection/backend-selection';
import { INFERENCE_BACKENDS } from '../../models/inference-backends';
import { LABEL_COLORS, LabelColor } from '../labels';
import { COLOR_HEX, SlotSwatch } from '../slot-swatch';
import { DraftBody } from './use-evaluation-draft';

import classes from './setup-page.module.css';

/** At most this many models in one evaluation: the slots have four colours, and the backend refuses a fifth. */
export const MAX_MODELS = 4;

export const backendLabel = (backend: string) => INFERENCE_BACKENDS[backend]?.label ?? backend;

export const executionModeShort = (mode: SchemaExecutionConfig['mode'] | undefined): string => {
    if (mode === 'rtc') {
        return 'RTC';
    }
    if (mode === 'async') {
        return 'Async';
    }
    return 'Sync';
};

/** Build a per-model execution override starting from the evaluation's shared execution parameters. */
const executionOverride = (
    mode: SchemaExecutionConfig['mode'],
    shared: SchemaExecutionConfig | undefined
): SchemaExecutionConfig => {
    if (mode === 'rtc') {
        return {
            mode: 'rtc',
            request_threshold: shared?.request_threshold ?? 0.5,
            execution_horizon: shared?.execution_horizon ?? 25,
            max_guidance_weight: shared?.max_guidance_weight ?? 5,
            initial_latency_s: shared?.initial_latency_s ?? null,
        };
    }
    if (mode === 'async') {
        return {
            mode: 'async',
            request_threshold: shared?.request_threshold ?? 0.5,
        };
    }
    return {
        mode: 'sync',
        request_threshold: shared?.request_threshold ?? 0.5,
    };
};

/** Pick a distinct execution mode when adding the same model a second time so comparing Sync vs RTC is one click. */
const nextExecutionForDuplicate = (
    existing: SchemaDraftModel[],
    modelId: string,
    shared: SchemaExecutionConfig | undefined
): SchemaExecutionConfig | null => {
    const sameModel = existing.filter((m) => m.model_id === modelId);
    if (sameModel.length === 0) {
        return null;
    }
    const defaultMode = shared?.mode ?? 'sync';
    const usedModes = new Set(sameModel.map((m) => m.execution?.mode ?? defaultMode));
    const candidate = (['rtc', 'sync', 'async'] as const).find((m) => !usedModes.has(m));
    return candidate ? executionOverride(candidate, shared) : null;
};

/** The model as a draft lists it: its default format, original weights, the draft's device and execution. */
export const draftModel = (model: SchemaModel): SchemaDraftModel => ({
    model_id: model.id ?? '',
    backend: model.available_backends.includes(defaultBackend)
        ? defaultBackend
        : (model.available_backends.at(0) ?? defaultBackend),
    variant: 'original',
    device: null,
    color: null,
    execution: null,
});

export const problemsFor = (problems: SchemaDraftProblem[], field: string) =>
    problems.filter((problem) => problem.field === field || problem.field.startsWith(`${field}[`));

const ModelColorPicker = ({
    slot,
    name,
    color,
    onChange,
}: {
    slot: number;
    name: string;
    color: LabelColor | null | undefined;
    onChange: (next: LabelColor | null) => void;
}) => (
    <DialogTrigger type='popover'>
        <ActionButton
            isQuiet
            UNSAFE_className={classes.modelColorButton}
            aria-label={`Color of ${name}`}
        >
            <SlotSwatch slot={slot} color={color} />
        </ActionButton>
        {(close) => (
            <Dialog size='S'>
                <Heading>Model color</Heading>
                <Content>
                    <div className={classes.colorSwatches} role='group' aria-label={`Color palette for ${name}`}>
                        {LABEL_COLORS.map((tone) => (
                            <button
                                key={tone}
                                type='button'
                                className={classes.colorSwatch}
                                style={{ '--tone': COLOR_HEX[tone] } as CSSProperties}
                                aria-label={tone}
                                aria-pressed={color === tone}
                                onClick={() => {
                                    onChange(tone);
                                    close();
                                }}
                            />
                        ))}
                    </div>
                </Content>
            </Dialog>
        )}
    </DialogTrigger>
);

const ModelRow = ({
    slot,
    choice,
    model,
    parent,
    sharedExecution,
    problem,
    onChange,
    onRemove,
}: {
    slot: number;
    choice: SchemaDraftModel;
    model: SchemaModel | undefined;
    parent: SchemaModel | undefined;
    sharedExecution: SchemaExecutionConfig | undefined;
    problem: string | null;
    onChange: (choice: SchemaDraftModel) => void;
    onRemove: () => void;
}) => {
    const backends = model?.available_backends ?? [];
    const name = model?.name ?? 'Unknown model';
    const defaultMode = sharedExecution?.mode ?? 'sync';
    const selectedExecutionKey = choice.execution?.mode ?? 'default';
    const executionItems = [
        { id: 'default', label: `Default (${executionModeShort(defaultMode)})` },
        { id: 'sync', label: 'Sync' },
        { id: 'async', label: 'Async' },
        { id: 'rtc', label: 'RTC' },
    ];

    return (
        <div
            className={classes.modelRowWrap}
            data-problem={problem !== null}
            data-testid={`model-row-${choice.model_id}`}
            data-slot={slot}
        >
            <div className={classes.modelRowInner}>
                <ModelColorPicker
                    slot={slot}
                    name={name}
                    color={choice.color}
                    onChange={(color) => onChange({ ...choice, color })}
                />
                <div style={{ minWidth: 0 }}>
                    <span className={classes.modelName} title={name}>
                        {name}
                    </span>
                    <span className={classes.muted}>
                        {[model?.policy.toUpperCase(), parent ? `from ${parent.name}` : null]
                            .filter(Boolean)
                            .join(' · ')}
                    </span>
                </div>
                {backends.length > 1 ? (
                    <Picker
                        aria-label={`Format of ${name}`}
                        isQuiet
                        width='100%'
                        items={backends.map((backend) => ({ id: backend, label: backendLabel(backend) }))}
                        selectedKey={choice.backend}
                        onSelectionChange={(key) => key !== null && onChange({ ...choice, backend: String(key) })}
                    >
                        {(item) => <Item key={item.id}>{item.label}</Item>}
                    </Picker>
                ) : (
                    <span className={classes.muted}>{backendLabel(choice.backend)}</span>
                )}
                <Picker
                    aria-label={`Execution of ${name}`}
                    isQuiet
                    width='100%'
                    items={executionItems}
                    selectedKey={selectedExecutionKey}
                    onSelectionChange={(key) => {
                        if (key === null) {
                            return;
                        }
                        if (key === 'default') {
                            onChange({ ...choice, execution: null });
                        } else {
                            onChange({
                                ...choice,
                                execution: executionOverride(key as SchemaExecutionConfig['mode'], sharedExecution),
                            });
                        }
                    }}
                >
                    {(item) => <Item key={item.id}>{item.label}</Item>}
                </Picker>
                <TooltipTrigger>
                    <ActionButton isQuiet aria-label={`Remove ${name}`} onPress={onRemove}>
                        <Close />
                    </ActionButton>
                    <Tooltip>Remove</Tooltip>
                </TooltipTrigger>
            </div>
            {problem !== null && <span className={classes.modelProblemLine}>{problem}</span>}
        </div>
    );
};

/** The models to compare, in pick order (their slot colours); same model allowed for Sync vs RTC comparison. */
export const ModelsCard = ({
    body,
    models,
    problems,
    update,
}: {
    body: DraftBody;
    models: SchemaModel[];
    problems: SchemaDraftProblem[];
    update: (change: (body: DraftBody) => DraftBody) => void;
}) => {
    const picked = body.models ?? [];
    const byId = new Map(models.map((model) => [model.id, model]));
    const isFull = picked.length >= MAX_MODELS;
    const sharedExecution = body.control?.execution;
    const add = (model: SchemaModel | undefined) => {
        if (!model) {
            return;
        }
        update((current) => {
            const existing = current.models ?? [];
            const nextExec = nextExecutionForDuplicate(existing, model.id ?? '', current.control?.execution);
            return {
                ...current,
                models: [...existing, { ...draftModel(model), execution: nextExec }],
            };
        });
    };
    const parents = [
        ...new Set(
            picked
                .map((choice) => byId.get(choice.model_id)?.parent_model_id)
                .filter((id): id is string => !!id && byId.has(id) && !picked.some((choice) => choice.model_id === id))
        ),
    ];
    const rowProblem = (index: number) => problemsFor(problems, `models[${index}]`)[0]?.message ?? null;
    const listProblem = problems.find((problem) => problem.field === 'models' && problem.code === 'too_many_models');

    return (
        <section className={classes.card} aria-label='Models'>
            <div className={classes.cardHead}>
                <h3 className={classes.cardTitle}>Models</h3>
                {isFull && <span className={classes.muted}>max {MAX_MODELS}</span>}
            </div>
            {picked.length > 0 ? (
                <>
                    <div className={classes.modelHead} aria-hidden>
                        <span />
                        <span />
                        <span>Format</span>
                        <span>Execution</span>
                        <span />
                    </div>
                    {picked.map((choice, index) => {
                        const model = byId.get(choice.model_id);
                        return (
                            <ModelRow
                                key={`${choice.model_id}-${index}`}
                                slot={index}
                                choice={choice}
                                model={model}
                                parent={model?.parent_model_id ? byId.get(model.parent_model_id) : undefined}
                                sharedExecution={sharedExecution}
                                problem={rowProblem(index)}
                                onChange={(changed) =>
                                    update((current) => ({
                                        ...current,
                                        models: (current.models ?? []).map((other, idx) =>
                                            idx === index ? changed : other
                                        ),
                                    }))
                                }
                                onRemove={() =>
                                    update((current) => ({
                                        ...current,
                                        models: (current.models ?? []).filter((_, idx) => idx !== index),
                                    }))
                                }
                            />
                        );
                    })}
                </>
            ) : (
                <div className={classes.empty}>
                    <Text>Pick models to compare</Text>
                </div>
            )}
            {listProblem && <span className={classes.problem}>{listProblem.message}</span>}
            <div className={classes.addRow}>
                <TooltipTrigger isDisabled={!isFull}>
                    <div>
                        <Picker
                            aria-label='Add model'
                            placeholder='Add model'
                            width='size-2400'
                            isDisabled={isFull}
                            items={models}
                            disabledKeys={models
                                .filter((model) => model.available_backends.length === 0)
                                .map((model) => model.id ?? '')}
                            selectedKey={null}
                            onSelectionChange={(key) => add(models.find((model) => model.id === key))}
                        >
                            {(model) => {
                                const alreadyAdded = picked.some((choice) => choice.model_id === model.id);
                                return (
                                    <Item key={model.id} textValue={model.name}>
                                        {`${model.name} · ${model.policy.toUpperCase()}${
                                            model.available_backends.length === 0
                                                ? ' · no export'
                                                : alreadyAdded
                                                  ? ' · compare execution'
                                                  : ''
                                        }`}
                                    </Item>
                                );
                            }}
                        </Picker>
                    </div>
                    <Tooltip>Up to {MAX_MODELS} models</Tooltip>
                </TooltipTrigger>
                <span className={classes.spacer} />
                {!isFull &&
                    parents.map((id) => (
                        <TooltipTrigger key={id}>
                            <ActionButton onPress={() => add(byId.get(id))} aria-label={`Add ${byId.get(id)?.name}`}>
                                <Icon>
                                    <Add />
                                </Icon>
                                <Text>{byId.get(id)?.name}</Text>
                            </ActionButton>
                            <Tooltip>Parent</Tooltip>
                        </TooltipTrigger>
                    ))}
            </div>
        </section>
    );
};
