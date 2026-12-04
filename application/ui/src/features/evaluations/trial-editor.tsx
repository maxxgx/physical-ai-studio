import { useState } from 'react';

import {
    Button,
    ButtonGroup,
    Content,
    Dialog,
    DialogTrigger,
    Divider,
    Heading,
    Radio,
    RadioGroup,
    Text,
    TextArea,
} from '@geti-ui/ui';

import { $api } from '../../api/client';
import { SchemaEvaluation, SchemaEvaluationTrial } from '../../api/openapi-spec';
import { useProjectId } from '../projects/use-project';
import { errorMessage, evaluationInvalidates } from './api';
import { LabelChip } from './label-chip';
import { TrialResult } from './labels';
import { trialModel, trialNumber, trialScene } from './run/trial-phase';

import shared from './evaluations.module.css';

const RESULT = '/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/result';

/**
 * The result, labels and note of one trial, by its index: never "whichever trial is current". Saving sends them
 * together; a failed save keeps what was typed and says why.
 */
const TrialEditorDialog = ({
    evaluation,
    trial,
    close,
}: {
    evaluation: SchemaEvaluation;
    trial: SchemaEvaluationTrial;
    close: () => void;
}) => {
    const { project_id } = useProjectId();
    const evaluation_id = evaluation.id ?? '';
    const [result, setResult] = useState<TrialResult | null>(trial.result ?? null);
    const [labelIds, setLabelIds] = useState<string[]>(trial.label_ids ?? []);
    const [notes, setNotes] = useState(trial.notes ?? '');
    const [error, setError] = useState<string | null>(null);
    const save = $api.useMutation('post', RESULT, {
        meta: { awaits: evaluationInvalidates(project_id, evaluation_id) },
    });

    const toggle = (id: string) =>
        setLabelIds((ids) => (ids.includes(id) ? ids.filter((other) => other !== id) : [...ids, id]));

    const submit = async () => {
        if (result === null) {
            return;
        }
        setError(null);
        try {
            await save.mutateAsync({
                params: { path: { project_id, evaluation_id, index: trial.index } },
                body: { result, attempt: trial.attempt ?? 0, label_ids: labelIds, notes },
            });
            close();
        } catch (failure) {
            setError(errorMessage(failure, 'The trial was not saved.'));
        }
    };

    const scene = trialScene(evaluation, trial)?.name;
    const model = trialModel(evaluation, trial)?.name;
    return (
        <Dialog size='M'>
            <Heading>
                Trial {trialNumber(trial.index)} · {scene} · {model}
            </Heading>
            <Divider />
            <Content>
                <RadioGroup
                    label='Result'
                    orientation='horizontal'
                    value={result ?? ''}
                    onChange={(value) => setResult(value as TrialResult)}
                    isRequired
                >
                    <Radio value='success'>Success</Radio>
                    <Radio value='fail'>Fail</Radio>
                </RadioGroup>
                {trial.ended_by === 'time_limit' && (
                    <Text UNSAFE_className={shared.editorHint}>The time limit ended this trial.</Text>
                )}
                <div className={shared.editorSection} role='group' aria-label='Labels'>
                    <Text UNSAFE_className={shared.editorLabel}>Labels</Text>
                    <div className={shared.chips}>
                        {evaluation.labels.map((label) => (
                            <LabelChip
                                key={label.id}
                                label={label}
                                showKey={false}
                                isOn={labelIds.includes(label.id)}
                                onToggle={() => toggle(label.id)}
                            />
                        ))}
                    </div>
                </div>
                <TextArea label='Note' width='100%' value={notes} onChange={setNotes} maxLength={5000} />
                {error !== null && (
                    <div className={shared.editorError} role='alert'>
                        {error}
                    </div>
                )}
            </Content>
            <ButtonGroup>
                <Button variant='secondary' onPress={close}>
                    Cancel
                </Button>
                <Button
                    variant='accent'
                    isDisabled={result === null}
                    isPending={save.isPending}
                    onPress={() => void submit()}
                >
                    {error !== null ? 'Retry save' : 'Save'}
                </Button>
            </ButtonGroup>
        </Dialog>
    );
};

/** Opens the editor of one trial; Esc closes it and never aborts or starts a trial (the dialog owns the keys). */
export const EditTrialButton = ({
    evaluation,
    trial,
    label = 'Edit / note',
    isDisabled = false,
    isQuiet = false,
}: {
    evaluation: SchemaEvaluation;
    trial: SchemaEvaluationTrial;
    label?: string;
    isDisabled?: boolean;
    isQuiet?: boolean;
}) => (
    <DialogTrigger type='modal'>
        <Button
            variant='secondary'
            isQuiet={isQuiet}
            isDisabled={isDisabled}
            aria-label={`${label}: trial ${trialNumber(trial.index)}`}
        >
            {label}
        </Button>
        {(close) => <TrialEditorDialog evaluation={evaluation} trial={trial} close={close} />}
    </DialogTrigger>
);
