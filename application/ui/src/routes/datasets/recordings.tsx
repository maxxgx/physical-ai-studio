import { Suspense, useState } from 'react';

import { Breadcrumbs, Button, DialogContainer, Flex, Item, Loading, Text } from '@geti-ui/ui';
import { Lock } from '@geti-ui/ui/icons';
import { useParams } from 'react-router';

import { $api } from '../../api/client';
import { SchemaEvaluationRecording } from '../../api/openapi-spec';
import { recordingTitle, useEvaluationRecordings } from '../../features/datasets/recordings';
import { TrainModelDialog } from '../../features/models/train-model-dialog/train-model-dialog';
import { useProjectId } from '../../features/projects/use-project';
import { paths } from '../../paths';
import { pluralize } from '../../utils';
import { DatasetProvider } from './dataset-provider';
import { DatasetViewer } from './dataset-viewer';

import classes from './recordings.module.css';

const Trail = ({ current }: { current?: string }) => {
    const { project_id } = useProjectId();
    return (
        <Breadcrumbs size='L' UNSAFE_className={classes.trail}>
            {[
                <Item key='datasets' href={paths.project.datasets.index({ project_id })}>
                    Datasets
                </Item>,
                <Item key='recordings' href={paths.project.datasets.recordings({ project_id })}>
                    Evaluation recordings
                </Item>,
                ...(current !== undefined ? [<Item key='current'>{current}</Item>] : []),
            ]}
        </Breadcrumbs>
    );
};

const episodesText = (episodes: number) =>
    episodes ? `${episodes} ${pluralize(episodes, 'episode', 'episodes')}` : 'Empty';

const RecordingRow = ({ recording }: { recording: SchemaEvaluationRecording }) => {
    const { project_id } = useProjectId();
    const { dataset, episodes, evaluation_id, status } = recording;
    return (
        <li className={classes.row} aria-label={recordingTitle(recording)}>
            <span className={classes.rowText}>
                <span className={classes.rowTitle}>{recordingTitle(recording)}</span>
                <span className={classes.rowName} title={dataset.name}>
                    {dataset.name}
                </span>
            </span>
            <span className={classes.rowEpisodes}>{episodesText(episodes)}</span>
            <span className={classes.rowActions}>
                {episodes > 0 && dataset.id && (
                    <Button
                        variant='secondary'
                        href={paths.project.datasets.recording({ project_id, dataset_id: dataset.id })}
                    >
                        Open
                    </Button>
                )}
                {status === 'linked' && evaluation_id && (
                    <Button
                        variant='secondary'
                        isQuiet
                        href={paths.project.evaluations.show({ project_id, evaluation_id })}
                    >
                        Evaluation →
                    </Button>
                )}
            </span>
        </li>
    );
};

/** ``/datasets/recordings``: every evaluation's recordings, one row each; kept, never tabs, never deleted here. */
export const EvaluationRecordingsPage = () => {
    const { project_id } = useProjectId();
    const { data: recordings, isPending } = useEvaluationRecordings(project_id);

    return (
        <div className={classes.page}>
            <Trail />
            {isPending ? (
                <Loading mode='inline' />
            ) : (recordings ?? []).length === 0 ? (
                <Text>No evaluation recordings</Text>
            ) : (
                <ul className={classes.rows} aria-label='Evaluation recordings'>
                    {(recordings ?? []).map((recording) => (
                        <RecordingRow key={recording.dataset.id} recording={recording} />
                    ))}
                </ul>
            )}
        </div>
    );
};

/** ``/datasets/recordings/:dataset_id``: one recording, read-only, so trial ↔ episode links never shift. */
export const EvaluationRecordingPage = () => {
    const { project_id } = useProjectId();
    const { dataset_id = '' } = useParams<{ dataset_id: string }>();
    const { data: recordings = [] } = useEvaluationRecordings(project_id);
    const { data: dataset } = $api.useQuery('get', '/api/dataset/{dataset_id}', {
        params: { path: { dataset_id } },
    });
    const [isTraining, setIsTraining] = useState(false);
    const recording = recordings.find((candidate) => candidate.dataset.id === dataset_id);
    const title = recording ? recordingTitle(recording).split(' · ')[0] : (dataset?.name ?? '');
    const evaluation_id = recording?.status === 'linked' ? recording.evaluation_id : null;

    return (
        <div className={classes.page}>
            <Trail current={title} />
            <Flex alignItems='center' gap='size-150' marginBottom='size-150'>
                <span className={classes.readOnly}>
                    <Lock />
                    Read-only · {dataset?.name}
                </span>
                {recording && <Text UNSAFE_className={classes.muted}>{episodesText(recording.episodes)}</Text>}
                <span className={classes.spacer} />
                {evaluation_id && (
                    <Button variant='secondary' href={paths.project.evaluations.show({ project_id, evaluation_id })}>
                        Open evaluation →
                    </Button>
                )}
                <Button variant='accent' onPress={() => setIsTraining(true)}>
                    Train on these…
                </Button>
            </Flex>
            <div className={classes.viewer}>
                <Suspense fallback={<Loading />}>
                    <DatasetProvider dataset_id={dataset_id}>
                        <DatasetViewer />
                    </DatasetProvider>
                </Suspense>
            </div>
            <DialogContainer onDismiss={() => setIsTraining(false)}>
                {isTraining && <TrainModelDialog initialDatasetId={dataset_id} close={() => setIsTraining(false)} />}
            </DialogContainer>
        </div>
    );
};
