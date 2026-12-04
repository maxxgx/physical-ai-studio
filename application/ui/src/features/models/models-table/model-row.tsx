import { useEffect, useRef, useState } from 'react';

import {
    ActionButton,
    Button,
    DialogContainer,
    DialogTrigger,
    Item,
    Key,
    Menu,
    MenuTrigger,
    Text,
    View,
} from '@geti-ui/ui';
import { MoreMenu } from '@geti-ui/ui/icons';
import { createSearchParams, useNavigate } from 'react-router';

import { SchemaModel, SchemaTrainJob } from '../../../api/openapi-spec';
import { Table } from '../../../components/table/table';
import { paths } from '../../../paths';
import { useDatasetQuery, useEnvironmentQuery } from '../api/queries';
import { SetParentDialog } from '../lineage/set-parent-dialog';
import { durationBetween } from '../shared/duration';
import { PeftBadge } from '../shared/peft-badge';
import { SnapflowBadge } from '../shared/snapflow-badge';
import { getTrainerLabel } from '../shared/trainer';
import { ModelDownloadDialog } from './model-download-dialog';
import { ModelRowContent } from './model-row-content';
import { RenameModelDialog } from './rename-model-dialog';
import { StartInferenceDialog } from './start-inference-dialog';

import classes from './model-table.module.css';

export const ModelRow = ({
    model,
    models = [],
    isFocused = false,
    trainingJob,
    onDelete,
    onRetrain,
    onViewLogs,
    onShowInLineage,
}: {
    model: SchemaModel;
    /** Every model of the project: Set parent picks among them. */
    models?: SchemaModel[];
    /** Open this row and scroll to it (a lineage node or a link chose it). */
    isFocused?: boolean;
    trainingJob?: SchemaTrainJob;
    onDelete: () => void;
    onRetrain: () => void;
    onViewLogs?: () => void;
    onShowInLineage?: () => void;
}) => {
    const [isDownloadDialogOpen, setDownloadDialogOpen] = useState(false);
    const [isRenameDialogOpen, setRenameDialogOpen] = useState(false);
    const [isSetParentDialogOpen, setSetParentDialogOpen] = useState(false);
    const rowRef = useRef<HTMLDivElement>(null);

    useEffect(() => {
        if (isFocused) {
            rowRef.current?.scrollIntoView?.({ block: 'center' });
        }
    }, [isFocused]);
    const { data: dataset } = useDatasetQuery(model.dataset_id);
    const { data: environment } = useEnvironmentQuery(model.project_id, dataset?.environment_id);

    const trainer = getTrainerLabel(trainingJob?.payload);
    const navigate = useNavigate();

    const onAction = (key: Key) => {
        const action = key.toString();
        if (action === 'delete') {
            onDelete();
        }
        if (action === 'retrain') {
            onRetrain();
        }
        if (action === 'logs') {
            onViewLogs?.();
        }
        if (action === 'download') {
            setDownloadDialogOpen(true);
        }
        if (action === 'rename') {
            setRenameDialogOpen(true);
        }
        if (action === 'set-parent') {
            setSetParentDialogOpen(true);
        }
        if (action === 'lineage') {
            onShowInLineage?.();
        }
        if (action === 'evaluate') {
            // The Evaluate workspace, with this model selected in its setup.
            navigate({
                pathname: paths.project.evaluate({ project_id: model.project_id }),
                search: createSearchParams({ model_id: model.id ?? '' }).toString(),
            });
        }
    };

    const duration =
        trainingJob?.start_time && trainingJob?.end_time
            ? durationBetween(trainingJob.start_time, trainingJob.end_time)
            : null;

    // Disable logs if we don't know the training job; a model without an export cannot be evaluated.
    const disabledKeys = [
        ...(!model.train_job_id ? ['logs'] : []),
        ...(model.available_backends.length === 0 ? ['evaluate'] : []),
        ...(onShowInLineage ? [] : ['lineage']),
    ];

    const version = model.version ?? 1;

    return (
        <Table.ExpandableRow
            id={model.id}
            label={model.name}
            defaultExpanded={isFocused}
            detail={
                <ModelRowContent
                    model={model}
                    models={models}
                    onSetParent={() => setSetParentDialogOpen(true)}
                    onShowInLineage={onShowInLineage}
                />
            }
        >
            <div className={classes.nameCell} ref={rowRef}>
                <Text>{model.name}</Text>
                {version > 1 && <Text UNSAFE_className={classes.versionBadge}>v{version}</Text>}
                <PeftBadge isEnabled={model.lora_enabled} isDora={model.lora_use_dora} />
                <SnapflowBadge isEnabled={model.snapflow_enabled} />
            </div>
            <Text>{model.policy.toUpperCase()}</Text>
            <Text data-testid='dataset-cell'>{dataset?.name ?? '-'}</Text>
            <Text data-testid='environment-cell'>{environment?.name ?? '-'}</Text>
            <Text data-testid='trainer-cell'>{trainer || '-'}</Text>
            <Text>{new Date(model.created_at!).toLocaleString()}</Text>
            <Text UNSAFE_className={duration ? undefined : classes.rowInfo}>{duration ?? '—'}</Text>
            <div onClick={(e) => e.stopPropagation()}>
                <DialogTrigger>
                    <Button variant='secondary'>Run model</Button>
                    {(close) => <StartInferenceDialog close={close} model={model} />}
                </DialogTrigger>
            </div>
            <View>
                <MenuTrigger direction='left'>
                    <ActionButton isQuiet aria-label='options'>
                        <MoreMenu />
                    </ActionButton>
                    <Menu onAction={onAction} disabledKeys={disabledKeys}>
                        <Item key='evaluate'>Evaluate…</Item>
                        <Item key='logs'>Logs</Item>
                        <Item key='download'>Download</Item>
                        <Item key='retrain'>Retrain</Item>
                        <Item key='rename'>Rename</Item>
                        <Item key='set-parent'>Set parent…</Item>
                        <Item key='lineage'>Show in lineage</Item>
                        <Item key='delete'>Delete</Item>
                    </Menu>
                </MenuTrigger>
                <ModelDownloadDialog
                    modelId={model.id!}
                    isOpen={isDownloadDialogOpen}
                    onClose={() => setDownloadDialogOpen(false)}
                />
                <DialogContainer onDismiss={() => setRenameDialogOpen(false)}>
                    {isRenameDialogOpen && <RenameModelDialog model={model} close={() => setRenameDialogOpen(false)} />}
                </DialogContainer>
                <DialogContainer onDismiss={() => setSetParentDialogOpen(false)}>
                    {isSetParentDialogOpen && (
                        <SetParentDialog
                            model={model}
                            models={models.length > 0 ? models : [model]}
                            close={() => setSetParentDialogOpen(false)}
                        />
                    )}
                </DialogContainer>
            </View>
        </Table.ExpandableRow>
    );
};
