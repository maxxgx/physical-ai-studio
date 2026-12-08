import { $api } from '../../api/client';
import { SchemaLineageNode, SchemaLineageScore } from '../../api/openapi-spec';

export const LINEAGE = '/api/projects/{project_id}/models/lineage';

/**
 * The lineage with each model's latest score on scene set ``set`` (the server's choice when ``null``). Read again
 * whenever it shows: trials are scored and models come and go.
 */
export const useLineage = (project_id: string, set: string | null) =>
    $api.useQuery(
        'get',
        LINEAGE,
        { params: { path: { project_id }, query: set ? { scene_set: set } : {} } },
        { staleTime: 0 }
    );

/** A score's share of successes, for sorting; ``-1`` without a scored trial. */
export const scoreRate = (score: SchemaLineageScore | null | undefined) =>
    score && score.n > 0 ? score.successes / score.n : -1;

/** "from sim_r25", "from pi05 base (assumed)", or nothing when nothing is known. */
export const ancestryText = (
    node: SchemaLineageNode | undefined,
    names: Map<string, string>,
    bases: Map<string, string>
): { text: string; parentId: string | null } | null => {
    const ancestry = node?.ancestry;
    if (ancestry?.kind === 'parent') {
        const name = names.get(ancestry.parent_model_id);
        return name ? { text: name, parentId: ancestry.parent_model_id } : null;
    }
    if (ancestry?.kind === 'base') {
        const name = bases.get(ancestry.base_id) ?? ancestry.base_id;
        return { text: ancestry.confirmed ? name : `${name} (assumed)`, parentId: null };
    }
    return null;
};
