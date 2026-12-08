import { useState } from 'react';

import {
    ActionButton,
    Button,
    ButtonGroup,
    Content,
    Dialog,
    Divider,
    Flex,
    Heading,
    Item,
    Picker,
    TextField,
    toast,
    Tooltip,
    TooltipTrigger,
} from '@geti-ui/ui';
import { Copy } from '@geti-ui/ui/icons';

import { useProject } from '../projects/use-project';

import classes from './import-model-dialog.module.css';

/** The CLI command that imports a model from the Hugging Face Hub into this project (shell-quoted). */
export const importCommand = ({
    repository,
    subfolder,
    revision,
    project_id,
    dataset_id,
}: {
    repository: string;
    subfolder: string;
    revision: string;
    project_id: string;
    dataset_id: string | null;
}) => {
    const quote = (value: string) => (/^[\w./:@+-]+$/.test(value) ? value : `'${value.replaceAll("'", `'\\''`)}'`);
    return [
        'physicalai-studio hf model import',
        quote(repository.trim() || 'owner/name'),
        `--project-id ${project_id}`,
        dataset_id ? `--dataset-id ${dataset_id}` : null,
        subfolder.trim() ? `--subfolder ${quote(subfolder.trim())}` : null,
        revision.trim() && revision.trim() !== 'main' ? `--revision ${quote(revision.trim())}` : null,
    ]
        .filter(Boolean)
        .join(' ');
};

/** Import from Hugging Face: Studio has no import job yet, so the dialog gives the command to run. */
export const ImportModelDialog = ({ close }: { close: () => void }) => {
    const project = useProject();
    const [repository, setRepository] = useState('');
    const [subfolder, setSubfolder] = useState('');
    const [revision, setRevision] = useState('main');
    const [datasetId, setDatasetId] = useState<string | null>(project.datasets[0]?.id ?? null);
    const command = importCommand({
        repository,
        subfolder,
        revision,
        project_id: project.id ?? '',
        dataset_id: datasetId,
    });

    const copy = async () => {
        try {
            await navigator.clipboard.writeText(command);
            toast.positive('Copied');
        } catch {
            toast.negative('Could not copy');
        }
    };

    return (
        <Dialog size='L'>
            <Heading>Import from Hugging Face</Heading>
            <Divider />
            <Content>
                <Flex direction='column' gap='size-200'>
                    <Flex gap='size-150'>
                        <TextField
                            label='Repository'
                            placeholder='owner/name'
                            flex={2}
                            value={repository}
                            onChange={setRepository}
                        />
                        <TextField label='Subfolder' flex={1} value={subfolder} onChange={setSubfolder} />
                        <TextField label='Revision' flex={1} value={revision} onChange={setRevision} />
                    </Flex>
                    <Picker
                        label='Dataset'
                        width='100%'
                        items={project.datasets}
                        selectedKey={datasetId}
                        onSelectionChange={(key) => setDatasetId(key === null ? null : String(key))}
                    >
                        {(dataset) => <Item key={dataset.id}>{dataset.name}</Item>}
                    </Picker>
                    <div className={classes.command}>
                        <code aria-label='Import command'>{command}</code>
                        <TooltipTrigger>
                            <ActionButton isQuiet aria-label='Copy command' onPress={() => void copy()}>
                                <Copy />
                            </ActionButton>
                            <Tooltip>Copy</Tooltip>
                        </TooltipTrigger>
                    </div>
                </Flex>
            </Content>
            <ButtonGroup>
                <Button variant='secondary' onPress={close}>
                    Close
                </Button>
            </ButtonGroup>
        </Dialog>
    );
};
