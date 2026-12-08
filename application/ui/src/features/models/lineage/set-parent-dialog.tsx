import { useMemo, useState, type FormEvent } from 'react';

import {
    Button,
    ButtonGroup,
    Content,
    Dialog,
    Divider,
    Heading,
    Item,
    ListBox,
    SearchField,
    Text,
    View,
} from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { getApiErrorMessage } from '../../../api/errors';
import { SchemaModel } from '../../../api/openapi-spec';
import { InlineAlert } from '../../robots/setup-wizard/shared/inline-alert';
import { descendantsOf } from './lineage-layout';

const LINEAGE = '/api/projects/{project_id}/models/lineage';

const optionLabel = (model: SchemaModel) =>
    `${model.name}${(model.version ?? 1) > 1 ? ` v${model.version}` : ''} · ${model.id?.slice(0, 8)}`;

/**
 * Set, replace or clear a model's parent: a searchable list of the project's other models of the same policy.
 *
 * Left out, as the server refuses them too: the model and everything below it (a cycle), and models of another
 * policy (a model is fine-tuned only from one of its own architecture). The list sits in the dialog, not in a
 * popover, so it never covers the dialog's buttons.
 */
export const SetParentDialog = ({
    model,
    models,
    close,
    onSaved,
}: {
    model: SchemaModel;
    /** Every model of the project. */
    models: SchemaModel[];
    close: () => void;
    /** After the server took the change: the parent before and after, for Undo. */
    onSaved?: (change: { before: string | null; after: string | null }) => void;
}) => {
    const current = model.parent_model_id ?? null;
    const [parentId, setParentId] = useState<string | null>(current);
    const [search, setSearch] = useState('');
    const policy = model.policy.toUpperCase();
    const excluded = useMemo(() => descendantsOf(models, model.id!), [models, model.id]);
    const candidates = useMemo(
        () =>
            models
                .filter((candidate) => candidate.id && !excluded.has(candidate.id) && candidate.policy === model.policy)
                .toSorted((a, b) => new Date(b.created_at ?? 0).getTime() - new Date(a.created_at ?? 0).getTime()),
        [models, excluded, model.policy]
    );
    const needle = search.trim().toLowerCase();
    const shown = needle
        ? candidates.filter((candidate) => optionLabel(candidate).toLowerCase().includes(needle))
        : candidates;
    const currentParent = models.find((candidate) => candidate.id === current);

    const mutation = $api.useMutation('put', '/api/models/{model_id}/parent', {
        meta: {
            invalidates: [
                ['get', '/api/projects/{project_id}/models', { params: { path: { project_id: model.project_id } } }],
                ['get', '/api/models/{model_id}', { params: { path: { model_id: model.id! } } }],
                // The lineage under every evaluation (a partial key): the tree changed whichever scores it shows.
                ['get', LINEAGE, { params: { path: { project_id: model.project_id } } }],
            ],
        },
    });

    const save = (parent: string | null) =>
        mutation.mutate(
            { params: { path: { model_id: model.id! } }, body: { parent_model_id: parent } },
            {
                onSuccess: () => {
                    onSaved?.({ before: current, after: parent });
                    close();
                },
            }
        );

    const onSubmit = (event: FormEvent<HTMLFormElement>) => {
        event.preventDefault();
        if (parentId !== null && parentId !== current) {
            save(parentId);
        }
    };

    return (
        <form onSubmit={onSubmit}>
            <Dialog width='size-6000'>
                <Heading>Set parent of {model.name}</Heading>
                <Divider />
                <Content>
                    <Text>
                        {currentParent
                            ? `Fine-tuned from ${currentParent.name}.`
                            : current
                              ? 'Its parent is not a model of this project.'
                              : 'No parent recorded.'}{' '}
                        Pick the model it was fine-tuned from. This changes the lineage only: the model&apos;s weights
                        and its past scores stay as they are.
                    </Text>
                    <SearchField
                        // eslint-disable-next-line jsx-a11y/no-autofocus
                        autoFocus
                        label='Parent model'
                        description={`${policy} models only: a model is fine-tuned from one of its own policy.`}
                        width='100%'
                        marginTop='size-200'
                        value={search}
                        onChange={setSearch}
                    />
                    <View
                        marginTop='size-100'
                        height='size-2400'
                        borderWidth='thin'
                        borderColor='gray-400'
                        borderRadius='regular'
                        overflow='auto'
                    >
                        {shown.length === 0 ? (
                            <View padding='size-150'>
                                <Text>
                                    {candidates.length === 0
                                        ? `No other ${policy} model of this project can be its parent.`
                                        : 'No model matches.'}
                                </Text>
                            </View>
                        ) : (
                            <ListBox
                                aria-label='Parent model'
                                width='100%'
                                items={shown}
                                selectionMode='single'
                                selectedKeys={parentId ? [parentId] : []}
                                onSelectionChange={(keys) => {
                                    const [key] = keys === 'all' ? [] : [...keys];
                                    if (key !== undefined) setParentId(String(key));
                                }}
                            >
                                {(candidate: SchemaModel) => <Item key={candidate.id}>{optionLabel(candidate)}</Item>}
                            </ListBox>
                        )}
                    </View>
                    {mutation.isError && (
                        <InlineAlert variant='error'>
                            {getApiErrorMessage(mutation.error) ?? 'The parent could not be saved. Try again.'}
                        </InlineAlert>
                    )}
                </Content>
                <ButtonGroup>
                    <Button variant='secondary' onPress={close} isDisabled={mutation.isPending}>
                        Cancel
                    </Button>
                    {current !== null && (
                        <Button variant='negative' onPress={() => save(null)} isDisabled={mutation.isPending}>
                            Clear parent
                        </Button>
                    )}
                    <Button
                        variant='accent'
                        type='submit'
                        isDisabled={parentId === null || parentId === current || mutation.isPending}
                        isPending={mutation.isPending}
                    >
                        Save
                    </Button>
                </ButtonGroup>
            </Dialog>
        </form>
    );
};
