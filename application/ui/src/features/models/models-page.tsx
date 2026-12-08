import { useState } from 'react';

import {
    ActionGroup,
    Button,
    DialogContainer,
    DialogTrigger,
    Flex,
    Icon,
    Item,
    SearchField,
    Text,
    Tooltip,
    TooltipTrigger,
    View,
} from '@geti-ui/ui';
import { Import, List, ScoreMetric } from '@geti-ui/ui/icons';
import { useNavigate, useSearchParams } from 'react-router';

import { $api } from '../../api/client';
import { SchemaModel } from '../../api/openapi-spec';
import { newEvaluationUrl } from '../evaluations/urls';
import { useJobCache } from '../jobs/use-job-cache';
import { LogsDialog } from '../logs/logs-dialog';
import { useProjectId } from '../projects/use-project';
import { ImportModelDialog } from './import-model-dialog';
import { JobList } from './job-table/job-list';
import { LineageView } from './lineage/lineage-view';
import { ModelsList } from './models-table/models-list';
import { NoModelsPlaceholder } from './no-models-placeholder';
import { ScoreSetPicker } from './score-set-picker';
import { SchemaTrainJob, TrainModelDialog } from './train-model-dialog/train-model-dialog';
import { ModelsView, readModelsSearch } from './urls';
import { useLineage } from './use-lineage';
import { useProjectTrainingJobs } from './use-project-training-jobs';

import classes from './models-page.module.css';

const isActiveJob = (job: SchemaTrainJob) => job.status === 'running' || job.status === 'pending';

/** An evaluation compares up to this many models. */
export const MAX_EVALUATION_MODELS = 4;

/** "Evaluate…", "Evaluate 1 model", "Evaluate 2 models": one counted action for the selection. */
const EvaluateButton = ({ selection }: { selection: string[] }) => {
    const { project_id } = useProjectId();
    const navigate = useNavigate();
    const count = selection.length;
    const tooMany = count > MAX_EVALUATION_MODELS;
    const label = count === 0 ? 'Evaluate…' : `Evaluate ${count} model${count === 1 ? '' : 's'}`;
    const button = (
        <Button
            variant={count > 0 ? 'accent' : 'secondary'}
            isDisabled={tooMany}
            onPress={() => navigate(newEvaluationUrl(project_id, { modelIds: selection }))}
        >
            <Icon>
                <ScoreMetric />
            </Icon>
            <Text>{label}</Text>
        </Button>
    );
    if (!tooMany) {
        return button;
    }
    return (
        <TooltipTrigger>
            {/* A disabled button gets no hover: the wrapper carries the tooltip. */}
            <span
                role='button'
                tabIndex={0}
                aria-disabled='true'
                aria-label={`${label}: up to ${MAX_EVALUATION_MODELS} models`}
            >
                {button}
            </span>
            <Tooltip>Up to {MAX_EVALUATION_MODELS} models</Tooltip>
        </TooltipTrigger>
    );
};

export const ModelsPage = () => {
    const { project_id } = useProjectId();
    const { data: models } = $api.useSuspenseQuery('get', '/api/projects/{project_id}/models', {
        params: { path: { project_id } },
    });

    const jobs = useProjectTrainingJobs(project_id);
    const activeJobs = jobs.filter(isActiveJob);

    const [retrainModel, setRetrainModel] = useState<SchemaModel | null>(null);
    const [logsSourceId, setLogsSourceId] = useState<string | undefined>();
    const [isImporting, setIsImporting] = useState(false);
    const [query, setQuery] = useState('');
    const [selection, setSelection] = useState<string[]>([]);

    const { addJob } = useJobCache();

    // ?view=lineage shows the tree; ?set= picks the scene set scores come from (both views); ?selected= opens a
    // model's row, or selects it in the tree.
    const [searchParams, setSearchParams] = useSearchParams();
    const { view, set, selected } = readModelsSearch(searchParams);
    const { data: lineage } = useLineage(project_id, set);
    const update = (next: { view?: ModelsView; set?: string | null; selected?: string | null }) => {
        const params = new URLSearchParams(searchParams);
        params.delete('model');
        const apply = (key: string, value: string | null | undefined) => {
            if (value === undefined) {
                return;
            }
            if (value === null || value === '' || (key === 'view' && value === 'list')) {
                params.delete(key);
            } else {
                params.set(key, value);
            }
        };
        apply('view', next.view);
        apply('set', next.set);
        apply('selected', next.selected);
        setSearchParams(params, { replace: true });
    };

    const hasModels = models.length > 0;
    const showIllustratedMessage = !hasModels && activeJobs.length === 0;
    const needle = query.trim().toLowerCase();
    const shown = needle ? models.filter((model) => model.name.toLowerCase().includes(needle)) : models;

    return (
        <View height='100%' padding={'size-300'} UNSAFE_style={{ overflowY: 'auto' }}>
            <Flex direction={'column'} height={'100%'} gap='size-200'>
                {showIllustratedMessage ? (
                    <NoModelsPlaceholder onJobCreated={addJob} />
                ) : (
                    <>
                        <div className={classes.toolbar}>
                            <ActionGroup
                                aria-label='View'
                                selectionMode='single'
                                disallowEmptySelection
                                selectedKeys={[view]}
                                onSelectionChange={(keys) => {
                                    const [key] = [...keys];
                                    if (key !== undefined) {
                                        update({ view: String(key) as ModelsView });
                                    }
                                }}
                            >
                                <Item key='list' textValue='List'>
                                    <Icon>
                                        <List />
                                    </Icon>
                                    <Text>List</Text>
                                </Item>
                                <Item key='lineage' textValue='Lineage'>
                                    <Icon>
                                        <ScoreMetric />
                                    </Icon>
                                    <Text>Lineage</Text>
                                </Item>
                            </ActionGroup>
                            <SearchField
                                aria-label='Search models'
                                placeholder='Search models'
                                width='size-3600'
                                value={query}
                                onChange={setQuery}
                            />
                            <ScoreSetPicker lineage={lineage} onChange={(key) => update({ set: key })} />
                            <span className={classes.spacer} />
                            {view === 'list' && <EvaluateButton selection={selection} />}
                            <Button variant='secondary' onPress={() => setIsImporting(true)}>
                                <Icon>
                                    <Import />
                                </Icon>
                                <Text>Import</Text>
                            </Button>
                            <DialogTrigger>
                                <Button variant='accent'>Train model</Button>
                                {(close) => (
                                    <TrainModelDialog
                                        close={(job) => {
                                            if (job) addJob(job);
                                            close();
                                        }}
                                    />
                                )}
                            </DialogTrigger>
                        </div>
                        {view === 'list' ? (
                            <Flex direction={'column'} minHeight={0} gap={'size-400'}>
                                <JobList jobs={activeJobs} onViewLogs={(job) => setLogsSourceId(job.id)} />
                                {hasModels && (
                                    <ModelsList
                                        models={shown}
                                        allModels={models}
                                        jobs={jobs}
                                        lineage={lineage}
                                        selection={selection}
                                        onSelectionChange={setSelection}
                                        focusModelId={selected}
                                        onRetrain={setRetrainModel}
                                        onShowInLineage={(modelId) => update({ view: 'lineage', selected: modelId })}
                                    />
                                )}
                            </Flex>
                        ) : (
                            <View flex minHeight={0}>
                                <LineageView
                                    set={set}
                                    query={query}
                                    selectedId={selected}
                                    onSelect={(modelId) => update({ selected: modelId })}
                                    onOpen={(modelId) => update({ view: 'list', selected: modelId })}
                                />
                            </View>
                        )}
                    </>
                )}
            </Flex>

            <DialogContainer onDismiss={() => setRetrainModel(null)}>
                {retrainModel && (
                    <TrainModelDialog
                        baseModel={retrainModel}
                        close={(job) => {
                            if (job) addJob(job);
                            setRetrainModel(null);
                        }}
                    />
                )}
            </DialogContainer>
            <DialogContainer onDismiss={() => setIsImporting(false)}>
                {isImporting && <ImportModelDialog close={() => setIsImporting(false)} />}
            </DialogContainer>
            <DialogContainer type='fullscreen' onDismiss={() => setLogsSourceId(undefined)}>
                {logsSourceId != null && (
                    <LogsDialog close={() => setLogsSourceId(undefined)} initialSourceId={`job-${logsSourceId}`} />
                )}
            </DialogContainer>
        </View>
    );
};
