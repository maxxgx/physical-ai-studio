import { Checkbox } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { SchemaTrainJob as SchemaJob, SchemaModel, SchemaModelLineage } from '../../../api/openapi-spec';
import { Table, TableColumn } from '../../../components/table/table';
import { useProjectId } from '../../projects/use-project';
import { scoreRate } from '../use-lineage';
import { ModelRow } from './model-row';

interface ModelsListProps {
    /** The models to show: the search already applied. */
    models: SchemaModel[];
    /** Every model of the project, to name parents. */
    allModels?: SchemaModel[];
    jobs: SchemaJob[];
    lineage?: SchemaModelLineage;
    /** The selected models, in pick order. */
    selection: string[];
    onSelectionChange: (selection: string[]) => void;
    /** A model to open and scroll to, as the lineage tree or a link asks. */
    focusModelId?: string | null;
    onRetrain: (model: SchemaModel) => void;
    onShowInLineage?: (modelId: string) => void;
}

/** Best score first; a model without a score on the set after them, newest first. */
export const sortByScore = (models: SchemaModel[], lineage: SchemaModelLineage | undefined) => {
    const rate = new Map((lineage?.nodes ?? []).map((node) => [node.model_id, scoreRate(node.score)]));
    return models.toSorted(
        (a, b) =>
            (rate.get(b.id ?? '') ?? -1) - (rate.get(a.id ?? '') ?? -1) ||
            new Date(b.created_at ?? 0).getTime() - new Date(a.created_at ?? 0).getTime()
    );
};

/**
 * The header checkbox: on when every row you can see is selected. Pressing it selects the visible rows (or clears
 * them when they all were), never rows a search hides.
 */
export const toggleVisible = (selection: string[], visible: string[]) => {
    const allOn = visible.length > 0 && visible.every((id) => selection.includes(id));
    return allOn
        ? selection.filter((id) => !visible.includes(id))
        : [...selection, ...visible.filter((id) => !selection.includes(id))];
};

export const ModelsList = ({
    models,
    allModels = models,
    jobs,
    lineage,
    selection,
    onSelectionChange,
    focusModelId,
    onRetrain,
    onShowInLineage,
}: ModelsListProps) => {
    const sortedModels = sortByScore(models, lineage);
    const visible = sortedModels.flatMap(({ id }) => (id ? [id] : []));
    const selectedVisible = visible.filter((id) => selection.includes(id));
    const jobsById = new Map(jobs.map((j) => [j.id, j]));
    const nodes = new Map((lineage?.nodes ?? []).map((node) => [node.model_id, node]));
    const setName = lineage?.scene_sets.find(({ key }) => key === lineage.selected_scene_set)?.name;

    const { project_id } = useProjectId();
    const deleteModelMutation = $api.useMutation('delete', '/api/models/{model_id}', {
        meta: {
            invalidates: [
                ['get', '/api/projects/{project_id}/models', { params: { path: { project_id } } }],
                ['get', '/api/projects/{project_id}/models/lineage', { params: { path: { project_id } } }],
            ],
        },
    });

    const columns: TableColumn[] = [
        {
            width: 'max-content',
            header: (
                <Checkbox
                    aria-label='Select all shown'
                    isSelected={visible.length > 0 && selectedVisible.length === visible.length}
                    isIndeterminate={selectedVisible.length > 0 && selectedVisible.length < visible.length}
                    onChange={() => onSelectionChange(toggleVisible(selection, visible))}
                    UNSAFE_style={{ padding: 0, minHeight: 0 }}
                />
            ),
        },
        { width: 'max-content' },
        { width: 'minmax(0, 3fr)', header: 'Model' },
        { width: 'minmax(0, 1fr)', header: 'Policy' },
        { width: 'minmax(0, 2fr)', header: 'Score ↓' },
        { width: 'minmax(0, 1fr)', header: 'Added' },
        { width: 'max-content' },
        { width: 'max-content', align: 'end' },
    ];

    return (
        <Table columns={columns}>
            {sortedModels.map((model) => (
                <ModelRow
                    key={model.id}
                    model={model}
                    models={allModels}
                    node={nodes.get(model.id ?? '')}
                    lineage={lineage}
                    scoreSource={setName}
                    isSelected={selection.includes(model.id ?? '')}
                    onSelectedChange={(on) =>
                        onSelectionChange(
                            on ? [...selection, model.id ?? ''] : selection.filter((id) => id !== model.id)
                        )
                    }
                    isFocused={model.id === focusModelId}
                    onShowInLineage={onShowInLineage}
                    trainingJob={model.train_job_id ? jobsById.get(model.train_job_id) : undefined}
                    onDelete={() => deleteModelMutation.mutate({ params: { path: { model_id: model.id! } } })}
                    onRetrain={() => onRetrain(model)}
                />
            ))}
        </Table>
    );
};
