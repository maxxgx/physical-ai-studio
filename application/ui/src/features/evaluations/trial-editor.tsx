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
import { editableLabels, TrialResult } from './labels';
import { isMultiEval, ItemOutcome, MAX_MULTI_EVAL_ITEMS, trialItemOutcomes, trialTargetCount } from './multi-eval';
import { modelDisplayName, trialNumber, trialScene, trialSlot } from './run/run-model';
import { SlotSwatch } from './slot-swatch';

import shared from './evaluations.module.css';

const RESULT = '/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/result';
const RESET_TRIAL = '/api/projects/{project_id}/evaluations/{evaluation_id}/trials/{index}/reset';

/**
 * The result, labels and note of one attempt of one trial, frozen when the editor opens: never "whichever trial is
 * current", even if a newer trial is saved meanwhile. Saving is one request for that attempt: the result, the labels
 * the operator put on or took off (never a snapshot, so a label the server added meanwhile, Timeout, stays) and the
 * note if it changed; it applies whole or not at all. A failed save keeps what was typed, and a retry sends what the
 * dialog shows then. Timeout is offered only to take it off a trial the time limit ended (only the time limit adds it).
 */
export const TrialEditorDialog = ({
    evaluation,
    trial,
    close,
    onRerun,
}: {
    evaluation: SchemaEvaluation;
    trial: SchemaEvaluationTrial;
    close: () => void;
    /** Optional callback invoked after resetting this trial back to pending so it can be re-run. */
    onRerun?: () => void;
}) => {
    const { project_id } = useProjectId();
    const evaluation_id = evaluation.id ?? '';
    const attempt = trial.attempt ?? 0;
    const opened = trial.label_ids ?? [];
    const multi = isMultiEval(evaluation);
    const targetCount = multi ? trialTargetCount(evaluation.multi_eval, trial.scene_id) : null;
    const initialItems = multi ? trialItemOutcomes(trial, evaluation.multi_eval) : [];
    const [result, setResult] = useState<TrialResult | null>(trial.result ?? null);
    const [itemOutcomes, setItemOutcomes] = useState<ItemOutcome[]>(initialItems);
    const [labelIds, setLabelIds] = useState<string[]>(opened);
    const [notes, setNotes] = useState(trial.notes ?? '');
    const [vibe, setVibe] = useState<number | null>(trial.vibe_score ?? null);
    const [error, setError] = useState<string | null>(null);
    const save = $api.useMutation('post', RESULT, {
        meta: { awaits: evaluationInvalidates(project_id, evaluation_id) },
    });
    const resetTrial = $api.useMutation('post', RESET_TRIAL, {
        meta: { awaits: evaluationInvalidates(project_id, evaluation_id) },
    });

    const toggle = (id: string) =>
        setLabelIds((ids) => (ids.includes(id) ? ids.filter((other) => other !== id) : [...ids, id]));

    const add_label_ids = labelIds.filter((id) => !opened.includes(id));
    const remove_label_ids = opened.filter((id) => !labelIds.includes(id));
    const notesChanged = notes !== (trial.notes ?? '');
    const vibeChanged = vibe !== (trial.vibe_score ?? null);
    const itemsChanged = multi && JSON.stringify(itemOutcomes) !== JSON.stringify(initialItems);
    // An unchanged result on a scored trial is left out (null): a correction made elsewhere since must stand.
    const resultChanged = result !== trial.result || trial.status !== 'scored';

    const submit = async () => {
        if (!multi && result === null) {
            return;
        }
        setError(null);
        try {
            await save.mutateAsync({
                params: { path: { project_id, evaluation_id, index: trial.index } },
                body: {
                    result: multi ? null : resultChanged ? result : null,
                    attempt,
                    add_label_ids,
                    remove_label_ids,
                    ...(notesChanged ? { notes } : {}),
                    ...(vibeChanged ? { vibe_score: vibe } : {}),
                    ...(multi && (itemsChanged || trial.status !== 'scored') ? { item_outcomes: itemOutcomes } : {}),
                },
            });
            close();
        } catch (failure) {
            setError(errorMessage(failure, 'The trial was not saved.'));
        }
    };

    const rerun = async () => {
        if (attempt < 1) {
            return;
        }
        setError(null);
        try {
            await resetTrial.mutateAsync({
                params: { path: { project_id, evaluation_id, index: trial.index } },
                body: { attempt },
            });
            close();
            onRerun?.();
        } catch (failure) {
            setError(errorMessage(failure, 'Could not reset this trial to re-run.'));
        }
    };

    const scene = trialScene(evaluation, trial)?.name;
    const slot = trialSlot(evaluation, trial);
    const model = evaluation.models[slot];
    const displayName = modelDisplayName(evaluation, slot);
    return (
        <Dialog size='M'>
            <Heading>
                <SlotSwatch slot={slot} color={model?.color} /> Trial {trialNumber(trial.index)} · {scene} ·{' '}
                {displayName}
            </Heading>
            <Divider />
            <Content>
                {multi ? (
                    <div className={shared.editorSection} role='group' aria-label='Item outcomes'>
                        <Text UNSAFE_className={shared.editorLabel}>
                            {`Items (${itemOutcomes.filter((o) => o === 'success').length}/${
                                targetCount ?? itemOutcomes.length
                            } succeeded)`}
                        </Text>
                        <div className={shared.chips}>
                            {(targetCount !== null
                                ? Array.from({ length: targetCount }, (_, i) => itemOutcomes[i] ?? 'fail')
                                : itemOutcomes
                            ).map((outcome, idx) => (
                                <Button
                                    key={idx}
                                    variant={outcome === 'success' ? 'accent' : 'secondary'}
                                    onPress={() => {
                                        const base: ItemOutcome[] =
                                            targetCount !== null
                                                ? Array.from(
                                                      { length: targetCount },
                                                      (_, i) => itemOutcomes[i] ?? 'fail'
                                                  )
                                                : [...itemOutcomes];
                                        base[idx] = base[idx] === 'success' ? 'fail' : 'success';
                                        setItemOutcomes(base);
                                    }}
                                >
                                    {`#${idx + 1} ${outcome === 'success' ? '✓' : '✕'}`}
                                </Button>
                            ))}
                            {targetCount === null && itemOutcomes.length < MAX_MULTI_EVAL_ITEMS && (
                                <>
                                    <Button
                                        variant='secondary'
                                        onPress={() => setItemOutcomes((cur) => [...cur, 'success'])}
                                    >
                                        +1 OK
                                    </Button>
                                    <Button
                                        variant='secondary'
                                        onPress={() => setItemOutcomes((cur) => [...cur, 'fail'])}
                                    >
                                        +1 Fail
                                    </Button>
                                </>
                            )}
                            {targetCount === null && itemOutcomes.length > 0 && (
                                <Button
                                    variant='secondary'
                                    isQuiet
                                    onPress={() => setItemOutcomes((cur) => cur.slice(0, -1))}
                                >
                                    Remove last
                                </Button>
                            )}
                        </div>
                    </div>
                ) : (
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
                )}
                {trial.ended_by === 'time_limit' && (
                    <Text UNSAFE_className={shared.editorHint}>The time limit ended this trial.</Text>
                )}
                <div className={shared.editorSection} role='group' aria-label='Labels'>
                    <Text UNSAFE_className={shared.editorLabel}>Labels</Text>
                    <div className={shared.chips}>
                        {editableLabels(evaluation, trial).map((label) => (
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
                <div className={shared.editorSection} role='group' aria-label='Vibe score'>
                    <Text UNSAFE_className={shared.editorLabel}>Vibe score (optional)</Text>
                    <div className={shared.chips}>
                        {[1, 2, 3, 4, 5].map((score) => (
                            <Button
                                key={score}
                                variant={vibe === score ? 'accent' : 'secondary'}
                                onPress={() => setVibe(vibe === score ? null : score)}
                            >
                                {String(score)}
                            </Button>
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
                {attempt >= 1 && (trial.status === 'scored' || trial.status === 'stopped') && (
                    <Button variant='negative' isPending={resetTrial.isPending} onPress={() => void rerun()}>
                        Re-run trial
                    </Button>
                )}
                <Button variant='secondary' onPress={close}>
                    Cancel
                </Button>
                <Button
                    variant='accent'
                    isDisabled={!multi && result === null}
                    isPending={save.isPending}
                    onPress={() => void submit()}
                >
                    {error !== null ? 'Retry save' : 'Save'}
                </Button>
            </ButtonGroup>
        </Dialog>
    );
};

/**
 * Opens the editor of one trial. The trial is the one shown when it opened, kept while it is open even if the
 * button moves on to a newer trial. Esc closes it and never aborts or starts a trial (the dialog owns the keys).
 */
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
}) => {
    const [target, setTarget] = useState<SchemaEvaluationTrial | null>(null);
    return (
        <DialogTrigger type='modal' onOpenChange={(isOpen) => setTarget(isOpen ? trial : null)}>
            <Button
                variant='secondary'
                isQuiet={isQuiet}
                isDisabled={isDisabled}
                aria-label={`${label}: trial ${trialNumber(trial.index)}`}
            >
                {label}
            </Button>
            {(close) => {
                const editing = target ?? trial;
                return (
                    <TrialEditorDialog
                        key={`${editing.index}:${editing.attempt ?? 0}`}
                        evaluation={evaluation}
                        trial={editing}
                        close={close}
                    />
                );
            }}
        </DialogTrigger>
    );
};
