import { useState } from 'react';

import { ActionButton, Button, Flex, Text, TextField } from '@geti-ui/ui';
import { Add, Close } from '@geti-ui/ui/icons';
import { clsx } from 'clsx';
import { v4 as uuidv4 } from 'uuid';

import { $api } from '../../../api/client';
import { SchemaLabelSuggestion, SchemaLabelWrite } from '../../../api/openapi-spec';
import { HotkeyActionId } from '../../hotkeys/hotkey-actions';
import { LabelChip, LabelTag } from '../label-chip';
import { LABEL_COLORS, LabelColor, labelKeyProblem, nextColor, PICK_AND_PLACE, TIMEOUT_LABEL } from '../labels';

import shared from '../evaluations.module.css';
import classes from './setup.module.css';

/** A label as setup edits it, before the evaluation takes its own copy. */
export interface LabelDraft {
    id: string;
    name: string;
    color: LabelColor;
    /** One letter or digit, or empty for none. */
    key: string;
}

const same = (a: string, b: string) => a.trim().toLocaleLowerCase() === b.trim().toLocaleLowerCase();

export const toLabelWrites = (labels: LabelDraft[]): SchemaLabelWrite[] =>
    labels.map(({ name, color, key }) => ({ name: name.trim(), color, key: key === '' ? null : key.toLowerCase() }));

/** Why a label's key cannot be used, by label id (only the ones with a problem). */
export const labelKeyProblems = (labels: LabelDraft[], bindings: Record<HotkeyActionId, string>) =>
    Object.fromEntries(
        labels.flatMap((label) => {
            const otherKeys = labels.filter(({ id }) => id !== label.id).flatMap(({ key }) => (key ? [key] : []));
            const problem = labelKeyProblem(label.key, { otherKeys, bindings });
            return problem === null ? [] : [[label.id, problem]];
        })
    );

/** An evaluation's labels, Timeout included (as the backend allows): setup takes one fewer of its own. */
export const MAX_LABELS = 32;

/** Why the labels cannot be saved with the evaluation, or ``null``; checked before the dataset is created. */
export const whyLabelsInvalid = (labels: LabelDraft[], bindings: Record<HotkeyActionId, string>) => {
    if (labels.length > MAX_LABELS - 1) {
        return `At most ${MAX_LABELS - 1} labels besides Timeout.`;
    }
    if (labels.some(({ name }) => name.trim() === '')) {
        return 'Every label needs a name.';
    }
    if (labels.some((label, index) => labels.findIndex((other) => same(other.name, label.name)) !== index)) {
        return 'Two labels have the same name.';
    }
    return Object.keys(labelKeyProblems(labels, bindings)).length > 0 ? 'Fix the label keys.' : null;
};

const draft = (labels: LabelDraft[], name: string, color?: LabelColor, key?: string | null): LabelDraft => ({
    id: uuidv4(),
    name: name.trim(),
    color: color ?? nextColor(labels.map((label) => label.color)),
    key: key ?? '',
});

/**
 * The Pick and place preset as setup adds it: a name the project's earlier evaluations used keeps its colour and
 * key there (its key first, the preset's default next); otherwise the default key and the next free colour.
 */
export const pickAndPlace = (suggestions: SchemaLabelSuggestion[]) =>
    PICK_AND_PLACE.map(({ name, key }) => {
        const earlier = suggestions.find((suggestion) => same(suggestion.name, name));
        return { name: earlier?.name ?? name, color: earlier?.color, keys: [earlier?.key, key] };
    });

export const useLabelSuggestions = (project_id: string) =>
    $api.useQuery('get', '/api/projects/{project_id}/evaluations/label-suggestions', {
        params: { path: { project_id } },
    });

/**
 * "Labels for this evaluation": the labels the project's earlier evaluations used (reuse all of them, or pick),
 * new ones typed in, or the Pick and place preset. Only a name is required; a colour is given, a key is optional.
 * The evaluation keeps its own copy: renaming a label later never changes another evaluation.
 */
export const LabelSetup = ({
    labels,
    onChange,
    suggestions,
    bindings,
}: {
    labels: LabelDraft[];
    onChange: (labels: LabelDraft[]) => void;
    suggestions: SchemaLabelSuggestion[];
    bindings: Record<HotkeyActionId, string>;
}) => {
    const [newName, setNewName] = useState('');
    const [message, setMessage] = useState<string | null>(null);
    const problems = labelKeyProblems(labels, bindings);
    const has = (name: string) => same(name, TIMEOUT_LABEL) || labels.some((label) => same(label.name, name));
    const offered = suggestions.filter((suggestion) => !has(suggestion.name));

    /**
     * Adds labels it does not have yet, up to the limit, and says which did not fit. Each takes the first of its keys
     * that no other label (or Studio) has, else none.
     */
    const add = (wanted: { name: string; color?: LabelColor; keys?: (string | null | undefined)[] }[]) => {
        const next = [...labels];
        const left: string[] = [];
        for (const { name, color, keys = [] } of wanted) {
            if (name.trim() === '' || same(name, TIMEOUT_LABEL) || next.some((label) => same(label.name, name))) {
                continue;
            }
            if (next.length >= MAX_LABELS - 1) {
                left.push(name.trim());
                continue;
            }
            const otherKeys = next.flatMap((label) => (label.key ? [label.key] : []));
            const usable = keys.find((key) => key && labelKeyProblem(key, { otherKeys, bindings }) === null);
            next.push(draft(next, name, color, usable ?? ''));
        }
        onChange(next);
        setMessage(
            left.length === 0
                ? null
                : `An evaluation has at most ${MAX_LABELS} labels, Timeout included. Not added: ${left.join(', ')}.`
        );
    };

    const addTyped = () => {
        const name = newName.trim();
        if (name === '') {
            return;
        }
        if (has(name)) {
            setMessage(same(name, TIMEOUT_LABEL) ? 'Timeout is always there.' : `This evaluation has ${name} already.`);
            return;
        }
        const suggestion = suggestions.find((candidate) => same(candidate.name, name));
        add([{ name: suggestion?.name ?? name, color: suggestion?.color, keys: [suggestion?.key] }]);
        setNewName('');
    };

    const update = (id: string, change: Partial<LabelDraft>) =>
        onChange(labels.map((label) => (label.id === id ? { ...label, ...change } : label)));

    return (
        <Flex direction='column' gap='size-150'>
            {offered.length > 0 && (
                <div className={classes.suggestions} role='group' aria-label='Labels from earlier evaluations'>
                    <Flex alignItems='center' justifyContent='space-between' gap='size-100'>
                        <Text UNSAFE_className={classes.hint}>From earlier evaluations</Text>
                        <Button
                            variant='secondary'
                            isQuiet
                            onPress={() => add(offered.map(({ name, color, key }) => ({ name, color, keys: [key] })))}
                        >
                            Reuse all {offered.length}
                        </Button>
                    </Flex>
                    <div className={shared.chips}>
                        {offered.map((suggestion) => (
                            <LabelChip
                                key={suggestion.name}
                                label={suggestion}
                                isOn={false}
                                onToggle={() =>
                                    add([{ name: suggestion.name, color: suggestion.color, keys: [suggestion.key] }])
                                }
                            />
                        ))}
                    </div>
                </div>
            )}

            <ul className={classes.labelList} aria-label='Labels for this evaluation'>
                {labels.map((label) => {
                    const colorIndex = LABEL_COLORS.indexOf(label.color);
                    return (
                        <li key={label.id} className={classes.labelRow}>
                            <ActionButton
                                isQuiet
                                aria-label={`Colour of ${label.name || 'the label'}: ${label.color}. Change it`}
                                onPress={() =>
                                    update(label.id, { color: LABEL_COLORS[(colorIndex + 1) % LABEL_COLORS.length] })
                                }
                                UNSAFE_className={shared[`label_${label.color}`]}
                            >
                                <span className={clsx(shared.swatch, classes.bigSwatch)} />
                            </ActionButton>
                            <TextField
                                aria-label='Label name'
                                width='100%'
                                isRequired
                                maxLength={64}
                                value={label.name}
                                onChange={(name) => update(label.id, { name })}
                                validationState={label.name.trim() === '' ? 'invalid' : undefined}
                            />
                            <TextField
                                aria-label={`Key for ${label.name || 'the label'}`}
                                placeholder='Key'
                                width='size-700'
                                maxLength={1}
                                value={label.key.toUpperCase()}
                                onChange={(key) => update(label.id, { key: key.toLowerCase() })}
                                validationState={problems[label.id] ? 'invalid' : undefined}
                                errorMessage={problems[label.id]}
                            />
                            <ActionButton
                                isQuiet
                                aria-label={`Remove ${label.name || 'the label'}`}
                                onPress={() => onChange(labels.filter(({ id }) => id !== label.id))}
                            >
                                <Close />
                            </ActionButton>
                        </li>
                    );
                })}
                <li className={classes.labelRow}>
                    <LabelTag label={{ name: TIMEOUT_LABEL, color: 'gray' }} />
                    <Text UNSAFE_className={classes.hint}>
                        Always there: a trial that runs out of time is Fail with it.
                    </Text>
                </li>
            </ul>

            <Flex gap='size-100' alignItems='end'>
                <TextField
                    label='New label'
                    width='100%'
                    maxLength={64}
                    value={newName}
                    onChange={(name) => {
                        setNewName(name);
                        setMessage(null);
                    }}
                    onKeyDown={(event) => {
                        if (event.key === 'Enter') {
                            addTyped();
                        } else {
                            event.continuePropagation();
                        }
                    }}
                    placeholder='Slip'
                />
                <Button variant='secondary' isDisabled={newName.trim() === ''} onPress={addTyped}>
                    <Add />
                    <Text>Add</Text>
                </Button>
            </Flex>
            {message !== null && <Text UNSAFE_className={classes.hint}>{message}</Text>}
            <Flex>
                <Button
                    variant='secondary'
                    isQuiet
                    onPress={() => add(pickAndPlace(suggestions))}
                    isDisabled={PICK_AND_PLACE.every(({ name }) => has(name))}
                >
                    Add the Pick and place preset
                </Button>
            </Flex>
        </Flex>
    );
};
