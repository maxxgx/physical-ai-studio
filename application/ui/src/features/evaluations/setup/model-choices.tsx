import { ActionButton, Flex, Item, Picker, Text, Tooltip, TooltipTrigger, View } from '@geti-ui/ui';
import { Close } from '@geti-ui/ui/icons';

import { $api } from '../../../api/client';
import { SchemaModel } from '../../../api/openapi-spec';
import { defaultBackend, getSupportedInferenceDevices } from '../../models/backend-selection/backend-selection';
import { INFERENCE_BACKENDS } from '../../models/inference-backends';
import { modelLetter } from '../schedule';

import classes from './setup.module.css';

export const MAX_MODELS = 4;

export interface ModelChoice {
    model_id: string;
    backend: string;
    device: string;
}

export const modelDisplayName = (model: Pick<SchemaModel, 'name' | 'version'>) =>
    (model.version ?? 1) > 1 ? `${model.name} v${model.version}` : model.name;

export const defaultChoice = (model: SchemaModel): ModelChoice => ({
    model_id: model.id ?? '',
    backend: model.available_backends.includes(defaultBackend)
        ? defaultBackend
        : (model.available_backends.at(0) ?? defaultBackend),
    device: 'auto',
});

const backendLabel = (backend: string) => INFERENCE_BACKENDS[backend]?.label ?? backend;

const ModelChoiceRow = ({
    letter,
    model,
    choice,
    onChange,
    onRemove,
}: {
    letter: string;
    model: SchemaModel | undefined;
    choice: ModelChoice;
    onChange: (choice: ModelChoice) => void;
    onRemove: () => void;
}) => {
    const { data: devices = [] } = $api.useQuery('get', '/api/system/devices/inference');
    const supported = getSupportedInferenceDevices(devices, choice.backend);
    const deviceItems = [
        { id: 'auto', label: 'Auto' },
        ...supported.map(({ device, name }) => ({ id: device, label: `${name} (${device})` })),
    ];
    const backends = (model?.available_backends ?? []).map((id) => ({ id, label: backendLabel(id) }));

    return (
        <View UNSAFE_className={classes.modelRow}>
            <Flex direction='column' gap='size-50'>
                <Flex alignItems='center' gap='size-100'>
                    <span className={classes.modelLetter} aria-hidden>
                        {letter}
                    </span>
                    <Flex direction='column' flex minWidth={0}>
                        <Text UNSAFE_className={classes.modelName}>{model ? modelDisplayName(model) : 'Unknown'}</Text>
                        <Text UNSAFE_className={classes.hint}>{model?.policy.toUpperCase()} · original weights</Text>
                    </Flex>
                    <TooltipTrigger>
                        <ActionButton isQuiet aria-label={`Remove ${model?.name ?? 'model'}`} onPress={onRemove}>
                            <Close />
                        </ActionButton>
                        <Tooltip>Remove</Tooltip>
                    </TooltipTrigger>
                </Flex>
                <Flex gap='size-100'>
                    <Picker
                        label='Format'
                        flex
                        items={backends}
                        selectedKey={choice.backend}
                        onSelectionChange={(key) =>
                            key !== null && onChange({ ...choice, backend: String(key), device: 'auto' })
                        }
                    >
                        {(item) => <Item key={item.id}>{item.label}</Item>}
                    </Picker>
                    <Picker
                        label='Device'
                        flex
                        items={deviceItems}
                        selectedKey={choice.device}
                        onSelectionChange={(key) => key !== null && onChange({ ...choice, device: String(key) })}
                    >
                        {(item) => <Item key={item.id}>{item.label}</Item>}
                    </Picker>
                </Flex>
            </Flex>
        </View>
    );
};

/** The 2–4 models to compare, each with the format and device it runs on. */
export const ModelChoices = ({
    models,
    choices,
    onChange,
}: {
    models: SchemaModel[];
    choices: ModelChoice[];
    onChange: (choices: ModelChoice[]) => void;
}) => {
    // A model without an export cannot run.
    const available = models.filter(
        (model) => model.available_backends.length > 0 && !choices.some((choice) => choice.model_id === model.id)
    );
    const isFull = choices.length >= MAX_MODELS;

    return (
        <Flex direction='column' gap='size-100'>
            {choices.map((choice, index) => (
                <ModelChoiceRow
                    key={choice.model_id}
                    letter={modelLetter(index)}
                    model={models.find(({ id }) => id === choice.model_id)}
                    choice={choice}
                    onChange={(changed) => onChange(choices.with(index, changed))}
                    onRemove={() => onChange(choices.filter((_, at) => at !== index))}
                />
            ))}
            <Picker
                aria-label='Add a model'
                placeholder={isFull ? `Up to ${MAX_MODELS} models` : 'Add a model…'}
                width='100%'
                items={available}
                selectedKey={null}
                isDisabled={isFull || available.length === 0}
                onSelectionChange={(key) => {
                    const model = models.find(({ id }) => id === key);
                    if (model) {
                        onChange([...choices, defaultChoice(model)]);
                    }
                }}
            >
                {(model) => (
                    <Item key={model.id} textValue={modelDisplayName(model)}>
                        {`${modelDisplayName(model)} · ${model.policy.toUpperCase()}`}
                    </Item>
                )}
            </Picker>
        </Flex>
    );
};
