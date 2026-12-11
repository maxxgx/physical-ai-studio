import { useState } from 'react';

import {
    ActionButton,
    Button,
    ButtonGroup,
    Content,
    Dialog,
    DialogTrigger,
    Divider,
    Heading,
    Icon,
    Item,
    Picker,
    Text,
    TextField,
} from '@geti-ui/ui';
import { Add, TimeSmall } from '@geti-ui/ui/icons';
import { clsx } from 'clsx';

import { SchemaDraftProblem, SchemaEvaluationSummary, SchemaLabelWrite } from '../../../api/openapi-spec';
import { evaluationWhen, formatWhen } from '../format';
import { LABEL_COLORS, LabelColor, nextColor } from '../labels';
import { labelKeyClash, labelNameClash } from '../run-keys';
import { DraftBody } from './use-evaluation-draft';

import shared from '../evaluations.module.css';
import classes from './setup-page.module.css';

/** The label being edited: a copy until Done. ``index`` is ``null`` for a new one. */
interface Editing {
    index: number | null;
    name: string;
    key: string;
    color: LabelColor;
}

const LabelEditor = ({
    editing,
    labels,
    close,
    onDone,
    onRemove,
}: {
    editing: Editing;
    labels: SchemaLabelWrite[];
    close: () => void;
    onDone: (label: SchemaLabelWrite) => void;
    onRemove: () => void;
}) => {
    const [name, setName] = useState(editing.name);
    const [key, setKey] = useState(editing.key);
    const [color, setColor] = useState<LabelColor>(editing.color);
    const others = labels.filter((_, index) => index !== editing.index);
    const candidate = { name, key: key || null };
    const nameProblem = name.trim() === '' ? null : labelNameClash(candidate, others);
    const keyProblem = labelKeyClash(candidate, others);
    const canSave = name.trim() !== '' && nameProblem === null && keyProblem === null;

    return (
        <Dialog size='S'>
            <Heading>{editing.index === null ? 'New label' : 'Label'}</Heading>
            <Divider />
            <Content>
                <TextField
                    label='Name'
                    width='100%'
                    value={name}
                    onChange={setName}
                    validationState={nameProblem ? 'invalid' : undefined}
                    errorMessage={nameProblem ?? undefined}
                />
                <TextField
                    label='Key'
                    width='size-1200'
                    maxLength={1}
                    value={key.toUpperCase()}
                    onChange={(value) => setKey(value.slice(-1).toLowerCase())}
                    validationState={keyProblem ? 'invalid' : undefined}
                    errorMessage={keyProblem ?? undefined}
                />
                <div style={{ marginTop: 12 }}>
                    <span className={classes.fieldLabel}>Color</span>
                    <div className={classes.colorSwatches} role='group' aria-label='Label color'>
                        {LABEL_COLORS.map((swatch) => (
                            <button
                                key={swatch}
                                type='button'
                                aria-label={`Color ${swatch}`}
                                aria-pressed={color === swatch}
                                className={clsx(classes.colorSwatch, shared[`label_${swatch}`])}
                                onClick={() => setColor(swatch)}
                            />
                        ))}
                    </div>
                </div>
            </Content>
            <ButtonGroup>
                {editing.index !== null && (
                    <Button variant='negative' onPress={onRemove}>
                        Remove
                    </Button>
                )}
                <Button variant='secondary' onPress={close}>
                    Cancel
                </Button>
                <Button
                    variant='accent'
                    isDisabled={!canSave}
                    onPress={() => onDone({ name: name.trim(), key: key === '' ? null : key, color })}
                >
                    {editing.index === null ? 'Add' : 'Done'}
                </Button>
            </ButtonGroup>
        </Dialog>
    );
};

/** A problem the server found with label ``index`` (its name or key), shown on its chip. */
const labelProblem = (problems: SchemaDraftProblem[], index: number) =>
    problems.find((problem) => problem.field.startsWith(`labels[${index}]`))?.message ?? null;

export const LabelsCard = ({
    body,
    problems,
    evaluations,
    update,
}: {
    body: DraftBody;
    problems: SchemaDraftProblem[];
    /** Earlier evaluations, newest first, to copy labels from. */
    evaluations: SchemaEvaluationSummary[];
    update: (change: (body: DraftBody) => DraftBody) => void;
}) => {
    const labels = body.labels ?? [];
    const [editing, setEditing] = useState<Editing | null>(null);
    const [copiedFrom, setCopiedFrom] = useState<string | null>(null);
    const sources = evaluations.filter((evaluation) => evaluation.labels.some((label) => !label.builtin));
    const setLabels = (next: SchemaLabelWrite[]) => update((current) => ({ ...current, labels: next }));
    const firstProblem = labels.map((_, index) => labelProblem(problems, index)).find((problem) => problem !== null);

    const colorOf = (label: SchemaLabelWrite, index: number): LabelColor =>
        label.color ?? LABEL_COLORS[index % LABEL_COLORS.length];

    const chip = (label: SchemaLabelWrite, index: number) => {
        const problem = labelProblem(problems, index) ?? labelKeyClash(label, labels);
        const chipColor = colorOf(label, index);
        return (
            <DialogTrigger
                key={`${label.name}-${index}`}
                type='popover'
                isOpen={editing?.index === index}
                onOpenChange={(isOpen) =>
                    setEditing(isOpen ? { index, name: label.name, key: label.key ?? '', color: chipColor } : null)
                }
            >
                <ActionButton
                    UNSAFE_className={clsx(classes.label, shared[`label_${chipColor}`])}
                    data-problem={problem !== null}
                    aria-label={`Edit ${label.name}`}
                >
                    <span className={classes.labelDot} aria-hidden />
                    <span>{label.name}</span>
                    {label.key && <kbd>{label.key.toUpperCase()}</kbd>}
                </ActionButton>
                {editing?.index === index ? (
                    <LabelEditor
                        editing={editing}
                        labels={labels}
                        close={() => setEditing(null)}
                        onDone={(changed) => {
                            setLabels(labels.map((other, at) => (at === index ? { ...other, ...changed } : other)));
                            setEditing(null);
                        }}
                        onRemove={() => {
                            setLabels(labels.filter((_, at) => at !== index));
                            setEditing(null);
                        }}
                    />
                ) : (
                    <></>
                )}
            </DialogTrigger>
        );
    };

    return (
        <section className={classes.card} aria-label='Labels'>
            <div className={classes.cardHead}>
                <h3 className={classes.cardTitle}>Labels</h3>
                <span className={classes.spacer} />
                {sources.length > 0 && (
                    <Picker
                        aria-label='Labels from'
                        placeholder='Labels from…'
                        width='size-2400'
                        items={sources}
                        selectedKey={copiedFrom}
                        onSelectionChange={(key) => {
                            const source = sources.find((evaluation) => evaluation.id === key);
                            if (source) {
                                setCopiedFrom(String(key));
                                setLabels(
                                    source.labels
                                        .filter((label) => !label.builtin)
                                        .map(({ name, key: labelKey, color }) => ({
                                            name,
                                            key: labelKey ?? null,
                                            color: color ?? null,
                                        }))
                                );
                            }
                        }}
                    >
                        {(item) => (
                            <Item key={item.id} textValue={`Labels from ${formatWhen(evaluationWhen(item))}`}>
                                {`Labels from ${formatWhen(evaluationWhen(item))}`}
                            </Item>
                        )}
                    </Picker>
                )}
            </div>
            <div className={classes.labels}>
                {labels.map(chip)}
                <span className={`${classes.label} ${classes.builtin}`} title='Added when the time runs out'>
                    <TimeSmall aria-hidden width={14} height={14} />
                    Timeout
                </span>
                <DialogTrigger
                    type='popover'
                    isOpen={editing?.index === null}
                    onOpenChange={(isOpen) =>
                        setEditing(
                            isOpen
                                ? {
                                      index: null,
                                      name: '',
                                      key: '',
                                      color: nextColor(labels.map((label, idx) => colorOf(label, idx))),
                                  }
                                : null
                        )
                    }
                >
                    <ActionButton isQuiet>
                        <Icon>
                            <Add />
                        </Icon>
                        <Text>Label</Text>
                    </ActionButton>
                    {editing?.index === null ? (
                        <LabelEditor
                            editing={editing}
                            labels={labels}
                            close={() => setEditing(null)}
                            onDone={(added) => {
                                setLabels([...labels, added]);
                                setEditing(null);
                            }}
                            onRemove={() => setEditing(null)}
                        />
                    ) : (
                        <></>
                    )}
                </DialogTrigger>
            </div>
            {firstProblem && <span className={classes.problem}>{firstProblem}</span>}
        </section>
    );
};
