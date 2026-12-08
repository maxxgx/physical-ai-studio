import { Loading } from '@geti-ui/ui';
import { useParams } from 'react-router';

import { $api } from '../../../api/client';
import { paths } from '../../../paths';
import { useProjectId } from '../../projects/use-project';
import { WorkspaceHeader } from '../workspace/evaluate-workspace';

/** ``/evaluations/scene-sets/:scene_set_id`` (``new`` for a new set): the scene set editor, in the workspace. */
export const SceneSetPage = () => {
    const { project_id } = useProjectId();
    const { scene_set_id } = useParams<{ scene_set_id: string }>();
    const isNew = scene_set_id === undefined || scene_set_id === 'new';
    const { data: sceneSet, isPending } = $api.useQuery(
        'get',
        '/api/projects/{project_id}/scene-sets/{scene_set_id}',
        { params: { path: { project_id, scene_set_id: scene_set_id ?? '' } } },
        { enabled: !isNew }
    );

    if (!isNew && isPending) {
        return <Loading mode='inline' />;
    }
    return (
        <>
            <WorkspaceHeader
                backHref={paths.project.evaluations.new({ project_id })}
                title={isNew ? 'New scene set' : (sceneSet?.name ?? 'Scene set')}
            />
            <div />
        </>
    );
};
