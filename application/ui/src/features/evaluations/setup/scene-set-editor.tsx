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
import { SchemaSceneSet, SchemaSceneSetWrite, SchemaSceneStart } from '../../../api/openapi-spec';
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
    /** How the scene starts (the arm's pose, a simulation's objects), taken with the photo. */
    start: SchemaSceneStart | null;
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
    start: null,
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
                  start: scene.start ?? null,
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
        // Left out, a stored scene keeps its own; a photo taken in the editor is saved with the set.
        ...(scene.photo !== null ? { photo: scene.photo } : {}),
        ...(scene.start !== null ? { start: scene.start } : {}),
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
    isUnsaved,
}: {
    project_id: string;
    number: number;
    scene: SceneDraft;
    onChange: (scene: SceneDraft) => void;
    onRemove?: () => void;
    onTakePhoto: (camera_key: string) => void;
    isCapturing: boolean;
    canCapture: string | null;
    /** The photo was taken since the set was saved: it is kept on Save, dropped on Cancel. */
    isUnsaved: boolean;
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
                        <div className={classes.photoFrame}>
                            <ScenePhoto
                                project_id={project_id}
                                photo={scene.photo}
                                alt={`Reference photo of ${scene.name}`}
                            />
                            {isUnsaved && <span className={classes.unsavedBadge}>Not saved yet</span>}
                        </div>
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
 * expected box and a reference photo taken from a live camera. Everything, photos included, stays a draft until
 * Save: a photo is stored on its own and the scene takes it when the set is saved.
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
    /** Scenes whose photo was taken since the set was last saved. */
    const [unsavedPhotos, setUnsavedPhotos] = useState<Set<string>>(() => new Set());
    const { session_id } = useCameras();
    const meta = { invalidates: sceneSetInvalidates(project_id) };
    const create = $api.useMutation('post', '/api/projects/{project_id}/scene-sets', { meta });
    const update = $api.useMutation('put', '/api/projects/{project_id}/scene-sets/{scene_set_id}', { meta });
    const capture = $api.useMutation('post', '/api/projects/{project_id}/scene-photos/capture');
    const notSavable = whyNotSavable(draft);
    const isSaving = create.isPending || update.isPending;
    const unsaved = draft.scenes.filter((scene) => unsavedPhotos.has(scene.id)).length;

    const save = async (): Promise<SchemaSceneSet> => {
        const body = toWrite(draft);
        const saved =
            draft.id === null
                ? await create.mutateAsync({ params: { path: { project_id } }, body })
                : await update.mutateAsync({ params: { path: { project_id, scene_set_id: draft.id } }, body });
        setDraft((previous) => ({ ...previous, id: saved.id ?? previous.id }));
        setUnsavedPhotos(new Set());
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
            const { photo, start } = await capture.mutateAsync({
                params: { path: { project_id } },
                body: { session_id, camera_key },
            });
            setDraft((previous) => ({
                ...previous,
                scenes: previous.scenes.map((scene) => (scene.id === scene_id ? { ...scene, photo, start } : scene)),
            }));
            setUnsavedPhotos((previous) => new Set(previous).add(scene_id));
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
                              : null
                    }
                    isUnsaved={unsavedPhotos.has(scene.id)}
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
                {notSavable !== null ? (
                    <Text UNSAFE_className={classes.hint}>{notSavable}</Text>
                ) : (
                    unsaved > 0 && (
                        <Text UNSAFE_className={classes.hint}>
                            {unsaved === 1 ? '1 new photo' : `${unsaved} new photos`} · kept when you save
                        </Text>
                    )
                )}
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
