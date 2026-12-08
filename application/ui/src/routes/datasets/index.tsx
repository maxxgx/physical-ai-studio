import { Suspense } from 'react';

import { ActionButton, Flex, Heading, IllustratedMessage, Loading, Text } from '@geti-ui/ui';
import { ScoreMetric } from '@geti-ui/ui/icons';
import { TabPanel, Tabs } from 'react-aria-components';
import { Navigate, useNavigate, useParams } from 'react-router';

import { SchemaDatasetOutput } from '../../api/openapi-spec';
import { DatasetTabs } from '../../features/datasets/dataset-tabs';
import { isTrainingDataset, useEvaluationRecordings } from '../../features/datasets/recordings';
import { useProject, useProjectId } from '../../features/projects/use-project';
import { paths } from '../../paths';
import { ReactComponent as EmptyIllustration } from './../../assets/illustration.svg';
import { DatasetProvider } from './dataset-provider';
import { DatasetViewer } from './dataset-viewer';
import { DatasetImportButton } from './import/dataset-import-button';
import { NewDatasetLink } from './new-dataset.component';

interface DatasetsProps {
    datasets: SchemaDatasetOutput[];
}

/** A quiet way to the evaluation recordings, which are never tabs. */
export const RecordingsLink = ({ count }: { count: number }) => {
    const { project_id } = useProjectId();
    const navigate = useNavigate();
    return (
        <ActionButton isQuiet onPress={() => navigate(paths.project.datasets.recordings({ project_id }))}>
            <ScoreMetric />
            <Text>Evaluation recordings · {count}</Text>
        </ActionButton>
    );
};

const Datasets = ({ datasets: all }: DatasetsProps) => {
    const { project_id } = useProjectId();
    const navigate = useNavigate();
    const params = useParams();
    const dataset_id = params.dataset_id;
    const { data: recordings = [] } = useEvaluationRecordings(project_id);
    // Tabs are training datasets only: recordings and model links never come back as tabs.
    const datasets = all.filter(isTrainingDataset);
    const opened = all.find(({ id }) => id === dataset_id);

    if (opened !== undefined && !isTrainingDataset(opened) && opened.id) {
        return <Navigate replace to={paths.project.datasets.recording({ project_id, dataset_id: opened.id })} />;
    }

    if (datasets.length === 0) {
        return (
            <Flex margin={'size-200'} direction={'column'} flex height='100%'>
                <IllustratedMessage>
                    <EmptyIllustration />
                    <Heading>No datasets yet</Heading>
                    <Flex direction='column' alignItems='center' gap='size-200' marginTop={'size-200'}>
                        <Flex gap='size-100'>
                            <NewDatasetLink project_id={project_id} />
                            <DatasetImportButton />
                        </Flex>
                        {recordings.length > 0 && <RecordingsLink count={recordings.length} />}
                    </Flex>
                </IllustratedMessage>
            </Flex>
        );
    }

    return (
        <Flex
            height='100%'
            width='100%'
            minWidth={0}
            UNSAFE_style={{ padding: 'var(--spectrum-global-dimension-size-200)' }}
        >
            <Tabs
                aria-label='Datasets'
                selectedKey={dataset_id}
                onSelectionChange={(key) => {
                    navigate(paths.project.datasets.show({ project_id, dataset_id: String(key) }));
                }}
                style={{
                    display: 'flex',
                    flex: 1,
                    width: '100%',
                    minWidth: 0,
                    flexDirection: 'column',
                }}
            >
                <DatasetTabs datasets={datasets} selectedDatasetId={dataset_id} recordingsCount={recordings.length} />
                <TabPanel
                    id={dataset_id}
                    style={{
                        display: 'flex',
                        minHeight: 0,
                        flex: 1,
                        marginTop: 'var(--spectrum-global-dimension-size-200)',
                    }}
                >
                    <Flex height='100%' flex>
                        {dataset_id === undefined ? (
                            <Text>No datasets yet...</Text>
                        ) : (
                            <Suspense fallback={<Loading />}>
                                <DatasetProvider dataset_id={dataset_id}>
                                    <DatasetViewer />
                                </DatasetProvider>
                            </Suspense>
                        )}
                    </Flex>
                </TabPanel>
            </Tabs>
        </Flex>
    );
};

export const Index = () => {
    const project = useProject();
    return <Datasets datasets={project.datasets} />;
};
