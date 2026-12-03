import { useState } from 'react';

import {
    ActionButton,
    Button,
    Flex,
    Heading,
    Item,
    Picker,
    Text,
    TextArea,
    TextField,
    toast,
    Tooltip,
    TooltipTrigger,
    View,
} from '@geti-ui/ui';
import { Add, DeleteOutline } from '@geti-ui/ui/icons';
import { v4 as uuidv4 } from 'uuid';

import { $api } from '../../../api/client';
import { SchemaSceneSet, SchemaSceneSetWrite } from '../../../api/openapi-spec';
import { useRuntimeSession } from '../../runtime-session/runtime-session-provider';
import { errorMessage, sceneSetInvalidates } from '../api';
import { ScenePhoto } from '../scene-photo';

import classes from './setup.module.css';

export interface SceneDraft {
    id: string;
    name: string;
    prompt: string;
    expected: string;
    /** Comma separated, as typed. */
    objects: string;
    photo: string | null;
}

export interface SceneSetDraft {
    id: string | null;
    name: string;
    scenes: SceneDraft[];
}

const newSceneId = () => uuidv4().replaceAll('-', '').slice(0, 8);

export const emptyScene = (): SceneDraft => ({
    id: newSceneId(),
    name: '',
    prompt: '',
    expected: '',
    objects: '',
    photo: null,
});

export const toDraft = (sceneSet: SchemaSceneSet | null): SceneSetDraft =>
    sceneSet === null
        ? { id: null, name: '', scenes: [emptyScene()] }
        : {
              id: sceneSet.id ?? null,
              name: sceneSet.name,
              scenes: sceneSet.scenes.map((scene) => ({
                  id: scene.id ?? newSceneId(),
                  name: scene.name,
                  prompt: scene.prompt,
                  expected: scene.expected,
                  objects: (scene.objects ?? []).join(', '),
                  photo: scene.photo ?? null,
              })),
          };

const toWrite = (draft: SceneSetDraft): SchemaSceneSetWrite => ({
    name: draft.name.trim(),
    scenes: draft.scenes.map((scene) => ({
        id: scene.id,
        name: scene.name.trim(),
        prompt: scene.prompt.trim(),
        expected: scene.expected.trim(),
        objects: scene.objects
            .split(',')
            .map((object) => object.trim())
            .filter((object) => object !== ''),
    })),
});

const isComplete = (scene: SceneDraft) => scene.name.trim() !== '' && scene.prompt.trim() !== '';

/** Why the draft cannot be saved yet, or ``null``. */
export const whyNotSavable = (draft: SceneSetDraft): string | null => {
    if (draft.name.trim() === '') {
        return 'Name the scene set.';
    }
    if (draft.scenes.length === 0) {
        return 'Add a scene.';
    }
    const incomplete = draft.scenes.findIndex((scene) => !isComplete(scene));
    if (incomplete >= 0) {
        return `Scene ${incomplete + 1} needs a spot label and a prompt.`;
    }
    return null;
};

/** Why a scene's photo cannot be taken yet: the photo belongs to a stored scene, so the set is saved first. */
const whyNoPhoto = (draft: SceneSetDraft, scene: SceneDraft): string | null => {
    if (draft.name.trim() === '') {
        return 'Name the scene set first.';
    }
    return isComplete(scene) ? null : 'Enter the spot label and the prompt first.';
};

/** What a photo saves: the complete scenes; the others stay in the draft until the set is saved. */
const savableForPhoto = (draft: SceneSetDraft): SceneSetDraft => ({
    ...draft,
    scenes: draft.scenes.filter(isComplete),
});

/** Pick the camera a photo is taken from; the overview camera if there is one. */
const useCameras = () => {
    const { state } = useRuntimeSession();
    const cameras = state?.environment?.cameras ?? [];
    const preferred = cameras.find((camera) => /overview|top|overhead/i.test(camera.name)) ?? cameras.at(0);
    return { cameras, preferred, session_id: state?.session_id ?? null };
};

const SceneEditor = ({
    project_id,
    number,
    scene,
    onChange,
    onRemove,
    onTakePhoto,
    isCapturing,
    canCapture,
}: {
    project_id: string;
    number: number;
    scene: SceneDraft;
    onChange: (scene: SceneDraft) => void;
    onRemove?: () => void;
    onTakePhoto: (camera_key: string) => void;
    isCapturing: boolean;
    canCapture: string | null;
}) => {
    const { cameras, preferred } = useCameras();
    const [cameraKey, setCameraKey] = useState<string | null>(preferred?.key ?? null);
    const camera = cameras.find(({ key }) => key === cameraKey) ?? preferred;
    const why = camera === undefined ? 'The environment has no camera.' : canCapture;

    return (
        <View UNSAFE_className={classes.sceneCard}>
            <Flex direction='column' gap='size-100'>
                <Flex alignItems='center' justifyContent='space-between'>
                    <Text UNSAFE_className={classes.sceneNumber}>Scene {number}</Text>
                    {onRemove && (
                        <TooltipTrigger>
                            <ActionButton isQuiet aria-label={`Remove scene ${number}`} onPress={onRemove}>
                                <DeleteOutline />
                            </ActionButton>
                            <Tooltip>Remove scene</Tooltip>
                        </TooltipTrigger>
                    )}
                </Flex>
                <Flex gap='size-150' alignItems='start'>
                    <Flex direction='column' gap='size-100' width='size-2000' flexShrink={0}>
                        <ScenePhoto
                            project_id={project_id}
                            photo={scene.photo}
                            alt={`Reference photo of ${scene.name}`}
                        />
                        <Picker
                            aria-label='Camera'
                            width='100%'
                            isQuiet
                            items={cameras}
                            selectedKey={camera?.key ?? null}
                            onSelectionChange={(key) => key !== null && setCameraKey(String(key))}
                            isDisabled={cameras.length < 2}
                        >
                            {(item) => <Item key={item.key}>{item.name}</Item>}
                        </Picker>
                        <TooltipTrigger isDisabled={why === null}>
                            <Button
                                variant='secondary'
                                isPending={isCapturing}
                                isDisabled={why !== null}
                                onPress={() => camera && onTakePhoto(camera.key)}
                            >
                                {scene.photo ? 'Retake' : 'Take photo'}
                            </Button>
                            <Tooltip>{why ?? ''}</Tooltip>
                        </TooltipTrigger>
                    </Flex>
                    <Flex direction='column' gap='size-50' flex minWidth={0}>
                        <TextField
                            label='Spot label'
                            width='100%'
                            isRequired
                            value={scene.name}
                            onChange={(name) => onChange({ ...scene, name })}
                            placeholder='S3 · battery'
                        />
                        <TextField
                            label='Objects'
                            width='100%'
                            value={scene.objects}
                            onChange={(objects) => onChange({ ...scene, objects })}
                            placeholder='Battery, blue box'
                        />
                        <TextField
                            label='Expected box'
                            width='100%'
                            value={scene.expected}
                            onChange={(expected) => onChange({ ...scene, expected })}
                            placeholder='Blue box'
                        />
                    </Flex>
                </Flex>
                <TextArea
                    label='Prompt'
                    width='100%'
                    isRequired
                    height='size-800'
                    value={scene.prompt}
                    onChange={(prompt) => onChange({ ...scene, prompt })}
                    description='Given to every model word for word.'
                />
            </Flex>
        </View>
    );
};

/**
 * Create or edit a scene set inline: its name, and per scene a spot label, the objects, the exact prompt, the
 * expected box and a reference photo taken from a live camera. Taking a photo saves the set first, as the photo
 * belongs to a stored scene.
 */
export const SceneSetEditor = ({
    project_id,
    initial,
    onSaved,
    onCancel,
}: {
    project_id: string;
    initial: SchemaSceneSet | null;
    onSaved: (sceneSet: SchemaSceneSet) => void;
    onCancel: () => void;
}) => {
    const [draft, setDraft] = useState<SceneSetDraft>(() => toDraft(initial));
    const [capturing, setCapturing] = useState<string | null>(null);
    const { session_id } = useCameras();
    const meta = { invalidates: sceneSetInvalidates(project_id) };
    const create = $api.useMutation('post', '/api/projects/{project_id}/scene-sets', { meta });
    const update = $api.useMutation('put', '/api/projects/{project_id}/scene-sets/{scene_set_id}', { meta });
    const capture = $api.useMutation(
        'post',
        '/api/projects/{project_id}/scene-sets/{scene_set_id}/scenes/{scene_id}/photo/capture',
        { meta }
    );
    const notSavable = whyNotSavable(draft);
    const isSaving = create.isPending || update.isPending;

    const save = async (toSave: SceneSetDraft = draft): Promise<SchemaSceneSet> => {
        const body = toWrite(toSave);
        const saved =
            draft.id === null
                ? await create.mutateAsync({ params: { path: { project_id } }, body })
                : await update.mutateAsync({ params: { path: { project_id, scene_set_id: draft.id } }, body });
        setDraft((previous) => ({ ...previous, id: saved.id ?? previous.id }));
        return saved;
    };

    const onSave = async () => {
        try {
            onSaved(await save());
        } catch (error) {
            toast.negative(errorMessage(error, 'Could not save the scene set.'));
        }
    };

    const takePhoto = async (scene_id: string, camera_key: string) => {
        if (session_id === null) {
            return;
        }
        setCapturing(scene_id);
        try {
            const saved = await save(savableForPhoto(draft));
            const updated = await capture.mutateAsync({
                params: { path: { project_id, scene_set_id: saved.id ?? '', scene_id } },
                body: { session_id, camera_key },
            });
            const photo = updated.scenes.find((scene) => scene.id === scene_id)?.photo ?? null;
            setDraft((previous) => ({
                ...previous,
                scenes: previous.scenes.map((scene) => (scene.id === scene_id ? { ...scene, photo } : scene)),
            }));
        } catch (error) {
            toast.negative(errorMessage(error, 'Could not take the photo.'));
        } finally {
            setCapturing(null);
        }
    };

    const setScene = (index: number, scene: SceneDraft) =>
        setDraft((previous) => ({ ...previous, scenes: previous.scenes.with(index, scene) }));

    return (
        <Flex direction='column' gap='size-150'>
            <Flex alignItems='center' justifyContent='space-between'>
                <Heading level={4} margin={0}>
                    {draft.id === null ? 'New scene set' : 'Edit scene set'}
                </Heading>
            </Flex>
            <TextField
                label='Scene set name'
                width='100%'
                isRequired
                value={draft.name}
                onChange={(name) => setDraft((previous) => ({ ...previous, name }))}
                placeholder='Bucket sort · tape marks'
            />
            {draft.scenes.map((scene, index) => (
                <SceneEditor
                    key={scene.id}
                    project_id={project_id}
                    number={index + 1}
                    scene={scene}
                    onChange={(changed) => setScene(index, changed)}
                    onRemove={
                        draft.scenes.length > 1
                            ? () =>
                                  setDraft((previous) => ({
                                      ...previous,
                                      scenes: previous.scenes.filter((_, at) => at !== index),
                                  }))
                            : undefined
                    }
                    onTakePhoto={(camera_key) => void takePhoto(scene.id, camera_key)}
                    isCapturing={capturing === scene.id}
                    canCapture={
                        session_id === null
                            ? 'Connect to the robot to take a photo.'
                            : capturing !== null
                              ? 'Taking a photo…'
                              : whyNoPhoto(draft, scene)
                    }
                />
            ))}
            <Flex>
                <ActionButton
                    onPress={() =>
                        setDraft((previous) => ({ ...previous, scenes: [...previous.scenes, emptyScene()] }))
                    }
                >
                    <Add />
                    <Text>Add scene</Text>
                </ActionButton>
            </Flex>
            <Flex gap='size-100' justifyContent='end' alignItems='center'>
                {notSavable !== null && <Text UNSAFE_className={classes.hint}>{notSavable}</Text>}
                <Button variant='secondary' onPress={onCancel}>
                    Cancel
                </Button>
                <Button
                    variant='accent'
                    isPending={isSaving && capturing === null}
                    isDisabled={notSavable !== null}
                    onPress={() => void onSave()}
                >
                    Save scene set
                </Button>
            </Flex>
        </Flex>
    );
};
