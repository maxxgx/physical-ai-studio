import { useEffect, useMemo, useState } from 'react';

import { Button, DialogContainer, Flex, Item, Loading, Picker } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { getApiErrorMessage } from '../../../api/errors';
import { SchemaEvaluationSummary } from '../../../api/openapi-spec';
import { useEvaluations } from '../../evaluations/api';
import { useProjectId } from '../../projects/use-project';
import { InlineAlert } from '../../robots/setup-wizard/shared/inline-alert';
import { LineageTree, MIX_PARTS } from './lineage-tree';
import { SetParentDialog } from './set-parent-dialog';

import classes from './lineage.module.css';

const LINEAGE = '/api/projects/{project_id}/models/lineage';
/** The picker's choice for a tree without scores. */
const NO_EVALUATION = 'none';

const newestFirst = (evaluations: readonly SchemaEvaluationSummary[]) =>
    evaluations.toSorted((a, b) => new Date(b.created_at ?? 0).getTime() - new Date(a.created_at ?? 0).getTime());

/** The backend's 404 for an evaluation id it does not have (``ResourceNotFoundError``: "Evaluation_not_found"). */
const isEvaluationNotFound = (error: unknown) => {
    const code = typeof error === 'object' && error !== null ? (error as { error_code?: unknown }).error_code : null;
    return typeof code === 'string' && code.toLowerCase() === 'evaluation_not_found';
};

/** The latest evaluation that compares at least two models, else the latest; null without any. */
export const defaultEvaluationId = (evaluations: readonly SchemaEvaluationSummary[]): string | null => {
    const ordered = newestFirst(evaluations);
    return (ordered.find((evaluation) => evaluation.models.length >= 2) ?? ordered[0])?.id ?? null;
};

const evaluationLabel = (evaluation: SchemaEvaluationSummary) => {
    const date = evaluation.created_at ? new Date(evaluation.created_at).toLocaleDateString() : '';
    const models = `${evaluation.models.length} model${evaluation.models.length === 1 ? '' : 's'}`;
    return [evaluation.name, models, `${evaluation.n_scored}/${evaluation.n_trials} scored`, date]
        .filter(Boolean)
        .join(' · ');
};

interface LineageViewProps {
    selectedId?: string | null;
    /** Open the model in the Models list. */
    onOpen: (modelId: string) => void;
}

/**
 * The project's model lineage with one evaluation's scores on every model.
 *
 * Scores come from the one evaluation picked above the tree, never from each model's latest run, so two numbers on
 * the screen are always comparable. A model not in that evaluation shows "—".
 */
export const LineageView = ({ selectedId, onOpen }: LineageViewProps) => {
    const { project_id } = useProjectId();
    const evaluationsQuery = useEvaluations(project_id);
    const evaluations = useMemo(() => newestFirst(evaluationsQuery.data ?? []), [evaluationsQuery.data]);
    const [picked, setPicked] = useState<string | null>(null);
    // A picked evaluation that was deleted since falls back to the default, rather than a request that 404s.
    const pickedExists = picked === NO_EVALUATION || evaluations.some((evaluation) => evaluation.id === picked);
    const evaluationId =
        picked === null || !pickedExists ? defaultEvaluationId(evaluations) : picked === NO_EVALUATION ? null : picked;

    const lineageQuery = $api.useQuery(
        'get',
        LINEAGE,
        { params: { path: { project_id }, query: evaluationId ? { evaluation_id: evaluationId } : {} } },
        // Scores change as trials are scored, models come and go: read it again whenever the view shows.
        { enabled: !evaluationsQuery.isPending, staleTime: 0 }
    );
    // The evaluation was deleted since the list was read (it may be minutes old): read the list again. The pick is
    // kept, and a spinner shown, until the fresh list arrives; only then does a pick it no longer has fall back to
    // the default of that fresh list (``pickedExists``). Clearing it earlier would show the stale list's default
    // for a moment, then switch again.
    const evaluationGone = evaluationId !== null && lineageQuery.isError && isEvaluationNotFound(lineageQuery.error);
    const [recovering, setRecovering] = useState<string | null>(null);
    const refetchEvaluations = evaluationsQuery.refetch;
    useEffect(() => {
        if (!evaluationGone || evaluationId === null) {
            return;
        }
        setRecovering(evaluationId);
        void refetchEvaluations().finally(() =>
            setRecovering((current) => (current === evaluationId ? null : current))
        );
    }, [evaluationGone, evaluationId, refetchEvaluations]);
    const isRecovering = recovering !== null || (evaluationGone && evaluationsQuery.isFetching);
    const modelsQuery = $api.useQuery('get', '/api/projects/{project_id}/models', {
        params: { path: { project_id } },
    });
    const [parentFor, setParentFor] = useState<string | null>(null);
    const parentModel = modelsQuery.data?.find((model) => model.id === parentFor);

    // Only a tree scored from the picked evaluation is drawn: never another run's numbers under this name.
    const lineage =
        lineageQuery.data && (lineageQuery.data.evaluation?.id ?? null) === evaluationId ? lineageQuery.data : null;
    const evaluation = lineage?.evaluation ?? null;

    return (
        <div className={classes.view}>
            <div className={classes.toolbar}>
                <Picker
                    label='Scores from'
                    width='size-6000'
                    isDisabled={evaluationsQuery.isPending}
                    selectedKey={evaluationId ?? NO_EVALUATION}
                    onSelectionChange={(key) => key !== null && setPicked(String(key))}
                    items={[
                        ...evaluations.map((item) => ({ id: item.id!, label: evaluationLabel(item) })),
                        { id: NO_EVALUATION, label: evaluations.length ? 'No evaluation' : 'No evaluations yet' },
                    ]}
                >
                    {(item) => <Item key={item.id}>{item.label}</Item>}
                </Picker>
                <span className={classes.caption} data-testid='lineage-caption'>
                    {evaluation
                        ? `Success over the scored trials of ${evaluation.name}, the same run for every model; ` +
                          '— = not in this evaluation.'
                        : 'Pick an evaluation to put its scores on the models.'}
                </span>
            </div>
            {isRecovering ? (
                <Loading mode='inline' />
            ) : lineageQuery.isError || evaluationsQuery.isError ? (
                <Flex direction='column' alignItems='start' gap='size-150' data-testid='lineage-error'>
                    <InlineAlert variant='error'>
                        {`The lineage could not be loaded: ${
                            getApiErrorMessage(lineageQuery.error ?? evaluationsQuery.error) ?? 'the request failed.'
                        }`}
                    </InlineAlert>
                    <Button
                        variant='secondary'
                        onPress={() => {
                            void evaluationsQuery.refetch();
                            void lineageQuery.refetch();
                        }}
                    >
                        Retry
                    </Button>
                </Flex>
            ) : lineage === null ? (
                <Loading mode='inline' />
            ) : (
                <LineageTree
                    nodes={lineage.nodes}
                    evaluationName={evaluation?.name ?? null}
                    selectedId={selectedId}
                    onOpen={onOpen}
                    onSetParent={setParentFor}
                />
            )}
            <div className={classes.legend}>
                {MIX_PARTS.map((part) => (
                    <span key={part.key}>
                        <i className={`${classes.swatch} ${part.className}`} />
                        {part.label}
                    </span>
                ))}
                <span>
                    Bar: episodes of the model&apos;s training snapshot (validation included) or linked dataset now, by
                    how they were recorded; not what it trained on
                </span>
                <span>Edge: child&apos;s dataset · training steps, thicker = more steps, dashed = imported</span>
            </div>
            <DialogContainer onDismiss={() => setParentFor(null)}>
                {parentModel && modelsQuery.data && (
                    <SetParentDialog model={parentModel} models={modelsQuery.data} close={() => setParentFor(null)} />
                )}
            </DialogContainer>
        </div>
    );
};
