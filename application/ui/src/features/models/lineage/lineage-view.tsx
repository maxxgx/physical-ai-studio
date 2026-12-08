import { useState } from 'react';

import { Button, DialogContainer, Flex, Loading } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { getApiErrorMessage } from '../../../api/errors';
import { useProjectId } from '../../projects/use-project';
import { InlineAlert } from '../../robots/setup-wizard/shared/inline-alert';
import { useLineage } from '../use-lineage';
import { LineageTree, MIX_PARTS } from './lineage-tree';
import { SetParentDialog } from './set-parent-dialog';

import classes from './lineage.module.css';

interface LineageViewProps {
    /** The scene set scores come from (the server's choice when ``null``), picked above the view. */
    set?: string | null;
    /** The search above the view. */
    query?: string;
    selectedId?: string | null;
    onSelect?: (modelId: string | null) => void;
    /** Open the model in the Models list. */
    onOpen: (modelId: string) => void;
}

/** The project's model lineage with each model's latest score on one scene set. */
export const LineageView = ({
    set = null,
    query: _query,
    onSelect: _onSelect,
    selectedId,
    onOpen,
}: LineageViewProps) => {
    const { project_id } = useProjectId();
    const lineageQuery = useLineage(project_id, set);
    const modelsQuery = $api.useQuery('get', '/api/projects/{project_id}/models', {
        params: { path: { project_id } },
    });
    const [parentFor, setParentFor] = useState<string | null>(null);
    const parentModel = modelsQuery.data?.find((model) => model.id === parentFor);
    const lineage = lineageQuery.data ?? null;
    const sceneSet = lineage?.scene_sets.find(({ key }) => key === lineage.selected_scene_set) ?? null;

    return (
        <div className={classes.view}>
            {lineageQuery.isError ? (
                <Flex direction='column' alignItems='start' gap='size-150' data-testid='lineage-error'>
                    <InlineAlert variant='error'>
                        {`The lineage could not be loaded: ${
                            getApiErrorMessage(lineageQuery.error) ?? 'the request failed.'
                        }`}
                    </InlineAlert>
                    <Button variant='secondary' onPress={() => void lineageQuery.refetch()}>
                        Retry
                    </Button>
                </Flex>
            ) : lineage === null ? (
                <Loading mode='inline' />
            ) : (
                <LineageTree
                    nodes={lineage.nodes}
                    evaluationName={sceneSet?.name ?? null}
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
