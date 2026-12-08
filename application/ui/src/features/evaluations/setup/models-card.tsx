import { ActionButton, Icon, Item, Picker, Text, Tooltip, TooltipTrigger } from '@geti-ui/ui';
import { Add, Close } from '@geti-ui/ui/icons';

import { SchemaDraftModel, SchemaDraftProblem, SchemaModel } from '../../../api/openapi-spec';
import { defaultBackend } from '../../models/backend-selection/backend-selection';
import { INFERENCE_BACKENDS } from '../../models/inference-backends';
import { SlotSwatch } from '../slot-swatch';
import { DraftBody } from './use-evaluation-draft';

import classes from './setup-page.module.css';

/** At most this many models in one evaluation: the slots have four colours, and the backend refuses a fifth. */
export const MAX_MODELS = 4;

export const backendLabel = (backend: string) => INFERENCE_BACKENDS[backend]?.label ?? backend;

/** The model as a draft lists it: its default format, original weights, the draft's device. */
export const draftModel = (model: SchemaModel): SchemaDraftModel => ({
    model_id: model.id ?? '',
    backend: model.available_backends.includes(defaultBackend)
        ? defaultBackend
        : (model.available_backends.at(0) ?? defaultBackend),
    variant: 'original',
    device: null,
});

export const problemsFor = (problems: SchemaDraftProblem[], field: string) =>
    problems.filter((problem) => problem.field === field || problem.field.startsWith(`${field}[`));

const ModelRow = ({
    slot,
    choice,
    model,
    parent,
    problem,
    onChange,
    onRemove,
}: {
    slot: number;
    choice: SchemaDraftModel;
    model: SchemaModel | undefined;
    parent: SchemaModel | undefined;
    problem: string | null;
    onChange: (choice: SchemaDraftModel) => void;
    onRemove: () => void;
}) => {
    const backends = model?.available_backends ?? [];
    const name = model?.name ?? 'Unknown model';
    return (
        <div className={classes.modelRow} data-problem={problem !== null} data-testid={`model-row-${choice.model_id}`}>
            <SlotSwatch slot={slot} />
            <div style={{ minWidth: 0 }}>
                <span className={classes.modelName} title={name}>
                    {name}
                </span>
                <span className={classes.muted}>
                    {[model?.policy.toUpperCase(), parent ? `from ${parent.name}` : null].filter(Boolean).join(' · ')}
                </span>
            </div>
            {problem !== null ? (
                <span className={classes.problem}>{problem}</span>
            ) : backends.length > 1 ? (
                <Picker
                    aria-label={`Format of ${name}`}
                    isQuiet
                    items={backends.map((backend) => ({ id: backend, label: backendLabel(backend) }))}
                    selectedKey={choice.backend}
                    onSelectionChange={(key) => key !== null && onChange({ ...choice, backend: String(key) })}
                >
                    {(item) => <Item key={item.id}>{item.label}</Item>}
                </Picker>
            ) : (
                <span className={classes.muted}>{backendLabel(choice.backend)}</span>
            )}
            <TooltipTrigger>
                <ActionButton isQuiet aria-label={`Remove ${name}`} onPress={onRemove}>
                    <Close />
                </ActionButton>
                <Tooltip>Remove</Tooltip>
            </TooltipTrigger>
        </div>
    );
};

/** The models to compare, in pick order (their slot colours), and a way to add one. */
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
    const add = (model: SchemaModel | undefined) =>
        model && update((current) => ({ ...current, models: [...(current.models ?? []), draftModel(model)] }));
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
                        <span />
                    </div>
                    {picked.map((choice, index) => {
                        const model = byId.get(choice.model_id);
                        return (
                            <ModelRow
                                key={choice.model_id}
                                slot={index}
                                choice={choice}
                                model={model}
                                parent={model?.parent_model_id ? byId.get(model.parent_model_id) : undefined}
                                problem={rowProblem(index)}
                                onChange={(changed) =>
                                    update((current) => ({
                                        ...current,
                                        models: (current.models ?? []).map((other) =>
                                            other.model_id === changed.model_id ? changed : other
                                        ),
                                    }))
                                }
                                onRemove={() =>
                                    update((current) => ({
                                        ...current,
                                        models: (current.models ?? []).filter(
                                            (other) => other.model_id !== choice.model_id
                                        ),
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
                                .filter(
                                    (model) =>
                                        model.available_backends.length === 0 ||
                                        picked.some((choice) => choice.model_id === model.id)
                                )
                                .map((model) => model.id ?? '')}
                            selectedKey={null}
                            onSelectionChange={(key) => add(models.find((model) => model.id === key))}
                        >
                            {(model) => (
                                <Item key={model.id} textValue={model.name}>
                                    {`${model.name} · ${model.policy.toUpperCase()}${
                                        model.available_backends.length === 0 ? ' · no export' : ''
                                    }`}
                                </Item>
                            )}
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
