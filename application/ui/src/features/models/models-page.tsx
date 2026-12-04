import { useState } from 'react';

import { Button, DialogContainer, DialogTrigger, Flex, Item, TabList, TabPanels, Tabs, View } from '@geti-ui/ui';
import { useSearchParams } from 'react-router';

import { $api } from '../../api/client';
import { SchemaModel } from '../../api/openapi-spec';
import { useJobCache } from '../jobs/use-job-cache';
import { LogsDialog } from '../logs/logs-dialog';
import { useProjectId } from '../projects/use-project';
import { JobList } from './job-table/job-list';
import { LineageView } from './lineage/lineage-view';
import { ModelsList } from './models-table/models-list';
import { NoModelsPlaceholder } from './no-models-placeholder';
import { SchemaTrainJob, TrainModelDialog } from './train-model-dialog/train-model-dialog';
import { useProjectTrainingJobs } from './use-project-training-jobs';

const isActiveJob = (job: SchemaTrainJob) => job.status === 'running' || job.status === 'pending';

type ModelsView = 'models' | 'lineage';

export const ModelsPage = () => {
    const { project_id } = useProjectId();
    const { data: models } = $api.useSuspenseQuery('get', '/api/projects/{project_id}/models', {
        params: { path: { project_id } },
    });

    const jobs = useProjectTrainingJobs(project_id);
    const activeJobs = jobs.filter(isActiveJob);

    const [retrainModel, setRetrainModel] = useState<SchemaModel | null>(null);
    const [logsSourceId, setLogsSourceId] = useState<string | undefined>();

    const { addJob } = useJobCache();

    // ?view=lineage shows the tree; ?model=<id> opens that model's row, or centres it in the tree.
    const [searchParams, setSearchParams] = useSearchParams();
    const view: ModelsView = searchParams.get('view') === 'lineage' ? 'lineage' : 'models';
    const focusModelId = searchParams.get('model');
    const showView = (next: ModelsView, modelId?: string | null) => {
        const params = new URLSearchParams(searchParams);
        params.set('view', next);
        if (modelId) {
            params.set('model', modelId);
        } else if (modelId === null) {
            params.delete('model');
        }
        setSearchParams(params, { replace: true });
    };

    const handleViewLogs = (model: SchemaModel) => {
        if (!model.train_job_id) {
            return;
        }

        setLogsSourceId(model.train_job_id);
    };

    const hasModels = models.length > 0;

    const showIllustratedMessage = !hasModels && activeJobs.length === 0;

    return (
        <View height='100%' padding={'size-300'} UNSAFE_style={{ overflowY: 'auto' }}>
            <Flex direction={'column'} height={'100%'}>
                {showIllustratedMessage ? (
                    <NoModelsPlaceholder onJobCreated={addJob} />
                ) : (
                    <Tabs
                        aria-label='Models views'
                        selectedKey={view}
                        onSelectionChange={(key) => showView(key as ModelsView, null)}
                        height='100%'
                        minHeight={0}
                    >
                        <Flex justifyContent={'space-between'} alignItems={'end'} gap={'size-200'}>
                            <TabList flex={1}>
                                <Item key='models'>Models</Item>
                                <Item key='lineage'>Lineage</Item>
                            </TabList>
                            <DialogTrigger>
                                <Button variant='accent' marginBottom={'size-100'}>
                                    Train model
                                </Button>
                                {(close) => (
                                    <TrainModelDialog
                                        close={(job) => {
                                            if (job) addJob(job);
                                            close();
                                        }}
                                    />
                                )}
                            </DialogTrigger>
                        </Flex>
                        <TabPanels minHeight={0} UNSAFE_style={{ border: 'none' }}>
                            <Item key='models'>
                                <Flex
                                    direction={'column'}
                                    height={'100%'}
                                    minHeight={0}
                                    gap={'size-600'}
                                    marginTop={'size-300'}
                                    UNSAFE_style={{
                                        overflowY: 'auto',
                                        scrollbarGutter: 'stable',
                                        paddingLeft: 'var(--spectrum-global-dimension-size-350)',
                                    }}
                                >
                                    <JobList
                                        jobs={activeJobs}
                                        onViewLogs={(job) => {
                                            setLogsSourceId(job.id);
                                        }}
                                    />
                                    {hasModels && (
                                        <ModelsList
                                            models={models}
                                            jobs={jobs}
                                            focusModelId={focusModelId}
                                            onRetrain={setRetrainModel}
                                            onViewLogs={handleViewLogs}
                                            onShowInLineage={(model) => showView('lineage', model.id)}
                                        />
                                    )}
                                </Flex>
                            </Item>
                            <Item key='lineage'>
                                <View height={'100%'} minHeight={0} marginTop={'size-300'}>
                                    <LineageView
                                        selectedId={focusModelId}
                                        onOpen={(modelId) => showView('models', modelId)}
                                    />
                                </View>
                            </Item>
                        </TabPanels>
                    </Tabs>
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
            <DialogContainer type='fullscreen' onDismiss={() => setLogsSourceId(undefined)}>
                {logsSourceId != null && (
                    <LogsDialog close={() => setLogsSourceId(undefined)} initialSourceId={`job-${logsSourceId}`} />
                )}
            </DialogContainer>
        </View>
    );
};
