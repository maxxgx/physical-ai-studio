import { useEffect, useRef, useState } from 'react';

import {
    ActionButton,
    AlertDialog,
    Button,
    Checkbox,
    DialogContainer,
    DialogTrigger,
    Icon,
    Item,
    Key,
    Menu,
    MenuTrigger,
    Text,
    View,
} from '@geti-ui/ui';
import { MoreMenu, Play } from '@geti-ui/ui/icons';

import { SchemaLineageNode, SchemaModel, SchemaModelLineage, SchemaTrainJob } from '../../../api/openapi-spec';
import { Table } from '../../../components/table/table';
import { formatDay } from '../../evaluations/format';
import { PeftBadge } from '../shared/peft-badge';
import { Score } from '../shared/score';
import { SnapflowBadge } from '../shared/snapflow-badge';
import { ancestryText } from '../use-lineage';
import { ModelDownloadDialog } from './model-download-dialog';
import { ModelRowContent } from './model-row-content';
import { StartInferenceDialog } from './start-inference-dialog';

import classes from './model-table.module.css';

/** "from sim_r25" (a link to it in the lineage) or "from pi05 base (assumed)". */
const FromLine = ({
    node,
    lineage,
    models,
    onShowInLineage,
}: {
    node: SchemaLineageNode | undefined;
    lineage: SchemaModelLineage | undefined;
    models: SchemaModel[];
    onShowInLineage?: (modelId: string) => void;
}) => {
    const names = new Map(models.flatMap((model) => (model.id ? [[model.id, model.name] as const] : [])));
    const bases = new Map((lineage?.bases ?? []).map((base) => [base.id, base.name]));
    const from = ancestryText(node, names, bases);
    if (from === null) {
        return null;
    }
    const parentId = from.parentId;
    return (
        <span className={classes.from}>
            from{' '}
            {parentId !== null && onShowInLineage ? (
                <button
                    type='button'
                    className={classes.fromLink}
                    onClick={(event) => {
                        event.stopPropagation();
                        onShowInLineage(parentId);
                    }}
                >
                    {from.text}
                </button>
            ) : (
                from.text
            )}
        </span>
    );
};

export const ModelRow = ({
    model,
    models = [],
    node,
    lineage,
    scoreSource,
    isSelected = false,
    onSelectedChange,
    isFocused = false,
    trainingJob: _trainingJob,
    onDelete,
    onRetrain,
    onShowInLineage,
}: {
    model: SchemaModel;
    /** Every model of the project, to name parents. */
    models?: SchemaModel[];
    /** The model in the lineage: its ancestry and its score on the picked scene set. */
    node?: SchemaLineageNode;
    lineage?: SchemaModelLineage;
    /** The scene set the score comes from, for its tooltip. */
    scoreSource?: string;
    isSelected?: boolean;
    onSelectedChange?: (isSelected: boolean) => void;
    /** Open this row and scroll to it (a lineage node or a link chose it). */
    isFocused?: boolean;
    trainingJob?: SchemaTrainJob;
    onDelete: () => void;
    onRetrain: () => void;
    onShowInLineage?: (modelId: string) => void;
}) => {
    const [isDownloadDialogOpen, setDownloadDialogOpen] = useState(false);
    const [isDeleteOpen, setDeleteOpen] = useState(false);
    const rowRef = useRef<HTMLDivElement>(null);

    useEffect(() => {
        if (isFocused) {
            rowRef.current?.scrollIntoView?.({ block: 'center' });
        }
    }, [isFocused]);

    const onAction = (key: Key) => {
        switch (key.toString()) {
            case 'fine-tune':
                onRetrain();
                break;
            case 'download':
                setDownloadDialogOpen(true);
                break;
            case 'delete':
                setDeleteOpen(true);
                break;
        }
    };

    const version = model.version ?? 1;

    return (
        <Table.ExpandableRow
            id={model.id}
            label={model.name}
            defaultExpanded={isFocused}
            leading={
                onSelectedChange && (
                    <Checkbox
                        aria-label={`Select ${model.name}`}
                        isSelected={isSelected}
                        onChange={onSelectedChange}
                        UNSAFE_style={{ padding: 0, minHeight: 0 }}
                    />
                )
            }
            detail={
                <ModelRowContent model={model} models={models} lineage={lineage} onShowInLineage={onShowInLineage} />
            }
        >
            <div className={classes.modelCell} ref={rowRef}>
                <div className={classes.nameCell}>
                    <Text UNSAFE_className={classes.name}>{model.name}</Text>
                    {version > 1 && <Text UNSAFE_className={classes.versionBadge}>v{version}</Text>}
                    <PeftBadge isEnabled={model.lora_enabled} isDora={model.lora_use_dora} />
                    <SnapflowBadge isEnabled={model.snapflow_enabled} />
                </div>
                <FromLine node={node} lineage={lineage} models={models} onShowInLineage={onShowInLineage} />
            </div>
            <span className={classes.policy}>{model.policy.toUpperCase()}</span>
            <span data-testid='score-cell'>
                {node?.score ? (
                    <Score score={node.score} source={scoreSource} />
                ) : (
                    <span className={classes.rowInfo}>—</span>
                )}
            </span>
            <Text UNSAFE_className={classes.rowInfo}>
                {model.train_job_id ? 'Trained' : 'Imported'} {formatDay(model.created_at)}
            </Text>
            <div onClick={(e) => e.stopPropagation()}>
                <DialogTrigger>
                    <Button variant='secondary'>
                        <Icon>
                            <Play />
                        </Icon>
                        <Text>Run model</Text>
                    </Button>
                    {(close) => <StartInferenceDialog close={close} model={model} />}
                </DialogTrigger>
            </div>
            <View>
                <MenuTrigger direction='left'>
                    <ActionButton isQuiet aria-label='More'>
                        <MoreMenu />
                    </ActionButton>
                    <Menu onAction={onAction}>
                        <Item key='fine-tune'>Fine-tune…</Item>
                        <Item key='download'>Download</Item>
                        <Item key='delete'>Delete</Item>
                    </Menu>
                </MenuTrigger>
                <ModelDownloadDialog
                    modelId={model.id!}
                    isOpen={isDownloadDialogOpen}
                    onClose={() => setDownloadDialogOpen(false)}
                />
                <DialogContainer onDismiss={() => setDeleteOpen(false)}>
                    {isDeleteOpen && (
                        <AlertDialog
                            title={`Delete ${model.name}?`}
                            variant='destructive'
                            primaryActionLabel='Delete'
                            cancelLabel='Cancel'
                            onPrimaryAction={onDelete}
                        >
                            {model.name}
                        </AlertDialog>
                    )}
                </DialogContainer>
            </View>
        </Table.ExpandableRow>
    );
};
