import { $api } from '../../api/client';
import { SchemaDatasetOutput, SchemaEvaluationRecording } from '../../api/openapi-spec';
import { formatWhen } from '../evaluations/format';

/** A dataset as the project lists it (``read_only`` is on the dataset's own read only). */
export type ProjectDataset = Omit<SchemaDatasetOutput, 'read_only'>;

export const RECORDINGS = '/api/projects/{project_id}/evaluation-recordings';

/** The project's evaluation recordings, newest first (as the server orders them). */
export const useEvaluationRecordings = (project_id: string) =>
    $api.useQuery('get', RECORDINGS, { params: { path: { project_id } } });

/** Datasets a model trains on and the tabs show: recordings and model links live elsewhere. */
export const isTrainingDataset = (dataset: Pick<SchemaDatasetOutput, 'kind'>) =>
    (dataset.kind ?? 'training') === 'training';

/** When Studio's Start named it (``Eval · <set> · YYYY-MM-DD HH.MM``), as an ISO string; ``null`` otherwise. */
const startedFromName = (name: string): string | null => {
    const match = /(\d{4})-(\d{2})-(\d{2}) (\d{2})\.(\d{2})\s*$/.exec(name);
    return match ? `${match[1]}-${match[2]}-${match[3]}T${match[4]}:${match[5]}:00` : null;
};

/** When the recording's evaluation started: from its origin, else from Studio's name for it. */
export const recordingWhen = (dataset: ProjectDataset) =>
    dataset.origin?.evaluation_started_at ?? startedFromName(dataset.name);

/** "7 Dec, 21:00 · Desk twin", "From deleted 7 Dec, 21:00 · Desk twin", "4 Dec, 10:20 · not part of an evaluation". */
export const recordingTitle = ({ dataset, status }: Pick<SchemaEvaluationRecording, 'dataset' | 'status'>) => {
    const when = recordingWhen(dataset);
    const date = when === null ? dataset.name : formatWhen(when);
    const set = dataset.origin?.scene_set_name;
    if (status === 'unlinked') {
        return `${date} · not part of an evaluation`;
    }
    const head = status === 'from_deleted' ? `From deleted ${date}` : date;
    return set ? `${head} · ${set}` : head;
};

/** "7 Dec, 21:00 · Desk twin": a recording's name in the Train picker. */
export const recordingOptionName = (dataset: ProjectDataset) => {
    const when = recordingWhen(dataset);
    const set = dataset.origin?.scene_set_name;
    if (when === null) {
        return dataset.name;
    }
    return set ? `${formatWhen(when)} · ${set}` : formatWhen(when);
};
