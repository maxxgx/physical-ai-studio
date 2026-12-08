import { useState } from 'react';

import { Button, DialogContainer, Flex, Item, Loading, Picker } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { getApiErrorMessage } from '../../../api/errors';
import { useProjectId } from '../../projects/use-project';
import { InlineAlert } from '../../robots/setup-wizard/shared/inline-alert';
import { LineageTree, MIX_PARTS } from './lineage-tree';
import { SetParentDialog } from './set-parent-dialog';

import classes from './lineage.module.css';

const LINEAGE = '/api/projects/{project_id}/models/lineage';

interface LineageViewProps {
    selectedId?: string | null;
    /** Open the model in the Models list. */
    onOpen: (modelId: string) => void;
}

/** The project's model lineage with each model's latest score on one scene set. */
export const LineageView = ({ selectedId, onOpen }: LineageViewProps) => {
    const { project_id } = useProjectId();
    const [picked, setPicked] = useState<string | null>(null);
    const lineageQuery = $api.useQuery(
        'get',
        LINEAGE,
        { params: { path: { project_id }, query: picked ? { scene_set: picked } : {} } },
        // Scores change as trials are scored, models come and go: read it again whenever the view shows.
        { staleTime: 0 }
    );
    const modelsQuery = $api.useQuery('get', '/api/projects/{project_id}/models', {
        params: { path: { project_id } },
    });
    const [parentFor, setParentFor] = useState<string | null>(null);
    const parentModel = modelsQuery.data?.find((model) => model.id === parentFor);
    const lineage = lineageQuery.data ?? null;
    const sceneSet = lineage?.scene_sets.find(({ key }) => key === lineage.selected_scene_set) ?? null;

    return (
        <div className={classes.view}>
            <div className={classes.toolbar}>
                <Picker
                    label='Scores from'
                    width='size-6000'
                    isDisabled={lineage === null || lineage.scene_sets.length === 0}
                    selectedKey={lineage?.selected_scene_set ?? null}
                    onSelectionChange={(key) => key !== null && setPicked(String(key))}
                    items={lineage?.scene_sets ?? []}
                >
                    {(item) => <Item key={item.key}>{item.name}</Item>}
                </Picker>
            </div>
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
