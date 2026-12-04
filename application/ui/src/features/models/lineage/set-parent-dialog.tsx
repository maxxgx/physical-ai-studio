import { useMemo, useState, type FormEvent } from 'react';

import { Button, ButtonGroup, ComboBox, Content, Dialog, Divider, Heading, Item, Text } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { getApiErrorMessage } from '../../../api/errors';
import { SchemaModel } from '../../../api/openapi-spec';
import { InlineAlert } from '../../robots/setup-wizard/shared/inline-alert';
import { descendantsOf } from './lineage-layout';

const LINEAGE = '/api/projects/{project_id}/models/lineage';

const optionLabel = (model: SchemaModel) =>
    `${model.name}${(model.version ?? 1) > 1 ? ` v${model.version}` : ''} · ${model.id?.slice(0, 8)}`;

/**
 * Set, replace or clear a model's parent: a searchable list of the project's other models.
 *
 * The model and everything below it are left out (the server refuses them too): a parent there would make a cycle.
 */
export const SetParentDialog = ({
    model,
    models,
    close,
}: {
    model: SchemaModel;
    /** Every model of the project. */
    models: SchemaModel[];
    close: () => void;
}) => {
    const current = model.parent_model_id ?? null;
    const [parentId, setParentId] = useState<string | null>(current);
    const excluded = useMemo(() => descendantsOf(models, model.id!), [models, model.id]);
    const candidates = useMemo(
        () =>
            models
                .filter((candidate) => candidate.id && !excluded.has(candidate.id))
                .toSorted((a, b) => new Date(b.created_at ?? 0).getTime() - new Date(a.created_at ?? 0).getTime()),
        [models, excluded]
    );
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
        onSuccess: close,
    });

    const save = (parent: string | null) =>
        mutation.mutate({ params: { path: { model_id: model.id! } }, body: { parent_model_id: parent } });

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
                    <ComboBox
                        // eslint-disable-next-line jsx-a11y/no-autofocus
                        autoFocus
                        label='Parent model'
                        width='100%'
                        marginTop='size-200'
                        defaultItems={candidates}
                        selectedKey={parentId}
                        onSelectionChange={(key) => setParentId(key === null ? null : String(key))}
                        menuTrigger='focus'
                    >
                        {(candidate: SchemaModel) => <Item key={candidate.id}>{optionLabel(candidate)}</Item>}
                    </ComboBox>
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
