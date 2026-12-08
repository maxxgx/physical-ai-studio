import { useEffect, useRef, useState } from 'react';

import { Button, DialogContainer, Flex, Loading, toast } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { getApiErrorMessage } from '../../../api/errors';
import { useEvaluations } from '../../evaluations/api';
import { useProjectId } from '../../projects/use-project';
import { InlineAlert } from '../../robots/setup-wizard/shared/inline-alert';
import { LINEAGE, useLineage } from '../use-lineage';
import { LineageInspector } from './lineage-inspector';
import { DropTarget, LineageTree } from './lineage-tree';
import { SetParentDialog } from './set-parent-dialog';

import classes from './lineage.module.css';

/** What the inspector covers on the right, kept clear when a selection is framed. */
const INSPECTOR_WIDTH = 360;

/** A change made here, and what Undo (or Ctrl/⌘Z) puts back. */
type Change =
    | { kind: 'base'; modelId: string; name: string }
    | { kind: 'parent'; modelId: string; name: string; parent: string | null; confirmed: boolean };

const isTyping = (target: EventTarget | null) =>
    target instanceof HTMLElement &&
    (target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement || target.isContentEditable);

interface LineageViewProps {
    /** The scene set scores come from (the server's choice when ``null``), picked above the view. */
    set?: string | null;
    /** The search above the view: models that don't match dim. */
    query?: string;
    selectedId?: string | null;
    onSelect?: (modelId: string | null) => void;
    /** Show the model in the List. */
    onOpen: (modelId: string) => void;
}

/**
 * The project's model lineage: bases above the models that descend from them, each model's latest score on one
 * scene set, and an inspector for the selected model. Reparent by dragging a model's top handle onto its new
 * parent (lines pan the view), or with the Parent picker; confirm an assumed base with one click. Undo or Ctrl/⌘Z
 * puts the last change back.
 */
export const LineageView = ({ set = null, query = '', selectedId = null, onSelect, onOpen }: LineageViewProps) => {
    const { project_id } = useProjectId();
    const lineageQuery = useLineage(project_id, set);
    const modelsQuery = $api.useQuery('get', '/api/projects/{project_id}/models', {
        params: { path: { project_id } },
    });
    const { data: evaluations = [] } = useEvaluations(project_id);
    const [localSelected, setLocalSelected] = useState<string | null>(selectedId);
    const selected = onSelect ? selectedId : localSelected;
    const select = (id: string | null) => (onSelect ? onSelect(id) : setLocalSelected(id));
    const [parentFor, setParentFor] = useState<string | null>(null);
    const [status, setStatus] = useState<{ text: string; canUndo: boolean } | null>(null);
    const changes = useRef<Change[]>([]);

    const baseMutation = $api.useMutation('put', '/api/models/{model_id}/base', {
        meta: {
            invalidates: [
                ['get', LINEAGE, { params: { path: { project_id } } }],
                ['get', '/api/projects/{project_id}/models', { params: { path: { project_id } } }],
            ],
        },
    });
    const parentMutation = $api.useMutation('put', '/api/models/{model_id}/parent', {
        meta: {
            invalidates: [
                ['get', LINEAGE, { params: { path: { project_id } } }],
                ['get', '/api/projects/{project_id}/models', { params: { path: { project_id } } }],
            ],
        },
    });

    const lineage = lineageQuery.data ?? null;
    const nodes = lineage?.nodes ?? [];
    const bases = lineage?.bases ?? [];
    const byId = new Map(nodes.map((node) => [node.model_id, node]));
    const baseName = (modelId: string) => {
        const ancestry = byId.get(modelId)?.ancestry;
        const id = ancestry?.kind === 'base' ? ancestry.base_id : null;
        return bases.find((base) => base.id === id)?.name ?? bases[0]?.name ?? 'its base';
    };

    const run = async (work: () => Promise<unknown>, done: string, change: Change | null) => {
        try {
            await work();
            if (change) {
                changes.current.push(change);
            }
            setStatus({ text: done, canUndo: change !== null });
        } catch (error) {
            toast.negative(getApiErrorMessage(error) ?? 'Could not save the change.');
        }
    };

    const putBase = (modelId: string, confirmed: boolean) =>
        baseMutation.mutateAsync({ params: { path: { model_id: modelId } }, body: { confirmed } });
    const putParent = (modelId: string, parent: string | null) =>
        parentMutation.mutateAsync({ params: { path: { model_id: modelId } }, body: { parent_model_id: parent } });

    /** One click on "assumed": the model descends from its base. Records no direct parent. */
    const confirmBase = (modelId: string) => {
        const name = byId.get(modelId)?.name ?? 'Model';
        void run(() => putBase(modelId, true), `${name} confirmed from ${baseName(modelId)}`, {
            kind: 'base',
            modelId,
            name,
        });
    };

    const reparent = (modelId: string, target: DropTarget) => {
        const node = byId.get(modelId);
        if (!node) {
            return;
        }
        const before: Change = {
            kind: 'parent',
            modelId,
            name: node.name,
            parent: node.parent_model_id ?? null,
            confirmed: node.ancestry?.kind === 'base' && node.ancestry.confirmed === true,
        };
        if (target.kind === 'model') {
            const parentName = byId.get(target.id)?.name ?? 'model';
            void run(() => putParent(modelId, target.id), `${node.name}: parent ${parentName}`, before);
            return;
        }
        const name = bases.find(({ id }) => id === target.id)?.name ?? 'base';
        void run(
            async () => {
                if (node.parent_model_id) {
                    await putParent(modelId, null);
                }
                await putBase(modelId, true);
            },
            `${node.name}: parent ${name}`,
            before
        );
    };

    /** A parent picked in the Parent picker (the dialog saved it): Undo puts the one before back. */
    const pickedParent = (modelId: string, before: string | null, after: string | null) => {
        const node = byId.get(modelId);
        const name = node?.name ?? 'Model';
        changes.current.push({
            kind: 'parent',
            modelId,
            name,
            parent: before,
            confirmed: node?.ancestry?.kind === 'base' && node.ancestry.confirmed === true,
        });
        const parentName = after ? (byId.get(after)?.name ?? 'model') : 'none';
        setStatus({ text: `${name}: parent ${parentName}`, canUndo: true });
    };

    const undo = async () => {
        const change = changes.current.pop();
        if (!change) {
            return;
        }
        if (change.kind === 'base') {
            await run(() => putBase(change.modelId, false), `Undone · ${change.name} assumed again`, null);
            return;
        }
        await run(
            async () => {
                await putParent(change.modelId, change.parent);
                if (change.parent === null && change.confirmed) {
                    await putBase(change.modelId, true);
                }
            },
            `Undone · ${change.name}`,
            null
        );
    };
    const undoRef = useRef(undo);
    undoRef.current = undo;

    useEffect(() => {
        const onKeyDown = (event: KeyboardEvent) => {
            if (isTyping(event.target) || document.querySelector('[role="dialog"]')) {
                return;
            }
            if ((event.ctrlKey || event.metaKey) && !event.shiftKey && event.key.toLowerCase() === 'z') {
                event.preventDefault();
                void undoRef.current();
            }
        };
        window.addEventListener('keydown', onKeyDown);
        return () => window.removeEventListener('keydown', onKeyDown);
    }, []);

    const selectedNode = selected ? byId.get(selected) : undefined;
    const parentModel = modelsQuery.data?.find((model) => model.id === parentFor);

    return (
        <div
            className={classes.view}
            onKeyDown={(event) => {
                if (event.key === 'Escape' && selected) {
                    select(null);
                }
            }}
        >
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
                <div className={classes.stage}>
                    <LineageTree
                        nodes={nodes}
                        bases={bases}
                        selectedId={selected}
                        query={query}
                        insetRight={selectedNode ? INSPECTOR_WIDTH : 0}
                        onSelect={select}
                        onConfirmBase={confirmBase}
                        onReparent={reparent}
                    />
                    {selectedNode && (
                        <LineageInspector
                            node={selectedNode}
                            model={modelsQuery.data?.find((model) => model.id === selectedNode.model_id)}
                            nodes={nodes}
                            bases={bases}
                            evaluations={evaluations}
                            onClose={() => select(null)}
                            onPickParent={() => setParentFor(selectedNode.model_id)}
                            onConfirmBase={() => confirmBase(selectedNode.model_id)}
                            onShowInList={() => onOpen(selectedNode.model_id)}
                        />
                    )}
                    {status && (
                        <div className={classes.status} role='status'>
                            <span>{status.text}</span>
                            {status.canUndo && (
                                <Button variant='secondary' isQuiet onPress={() => void undo()}>
                                    Undo
                                </Button>
                            )}
                        </div>
                    )}
                </div>
            )}
            <DialogContainer onDismiss={() => setParentFor(null)}>
                {parentModel && modelsQuery.data && (
                    <SetParentDialog
                        model={parentModel}
                        models={modelsQuery.data}
                        close={() => setParentFor(null)}
                        onSaved={({ before, after }) => pickedParent(parentModel.id ?? '', before, after)}
                    />
                )}
            </DialogContainer>
        </div>
    );
};
