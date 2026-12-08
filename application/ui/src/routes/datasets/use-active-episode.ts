import { useCallback, useEffect } from 'react';

import { useNavigate, useParams } from 'react-router';

import { paths } from '../../paths';
import { useDataset } from './dataset-provider';

export function useActiveEpisode(): [number | null, (idx: number) => void] {
    const navigate = useNavigate();
    const { project_id, dataset_id, episode_index } = useParams<{
        project_id: string;
        dataset_id: string;
        episode_index: string;
    }>();
    const { episodes, dataset } = useDataset();
    // A recording keeps its own address: its episodes never open among the training tabs.
    const episodePath =
        (dataset.kind ?? 'training') === 'training'
            ? paths.project.datasets.showEpisode
            : paths.project.datasets.recordingEpisode;

    if (project_id === undefined) {
        throw new Error('Unknown project_id parameter');
    }
    if (dataset_id === undefined) {
        throw new Error('Unknown dataset_id parameter');
    }

    const parsedIndex = episode_index === undefined ? null : Number(episode_index);
    const isValid =
        parsedIndex !== null &&
        !Number.isNaN(parsedIndex) &&
        episodes.some((episode) => episode.episode_index === parsedIndex);

    const activeEpisodeIndex = isValid ? parsedIndex : null;

    useEffect(() => {
        if (episodes.length > 0 && !isValid) {
            navigate(
                episodePath({
                    project_id,
                    dataset_id,
                    episode_index: String(Math.max(...episodes.map((episode) => episode.episode_index))),
                }),
                { replace: true }
            );
        }
    }, [episodes, isValid, project_id, dataset_id, navigate, episodePath]);

    const setActiveEpisodeIndex = useCallback(
        (idx: number) => {
            navigate(
                episodePath({
                    project_id,
                    dataset_id,
                    episode_index: String(idx),
                })
            );
        },
        [navigate, project_id, dataset_id, episodePath]
    );

    return [activeEpisodeIndex, setActiveEpisodeIndex];
}
