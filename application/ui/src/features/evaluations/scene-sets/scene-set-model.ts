import { v4 as uuidv4 } from 'uuid';

import { SchemaSceneSet, SchemaSceneSetWrite, SchemaSceneStart } from '../../../api/openapi-spec';

export interface SceneDraft {
    id: string;
    /** Optional: the server names an unnamed scene "Scene N" when it saves it. */
    name: string;
    prompt: string;
    objects: string[];
    photo: string | null;
    /** How the scene starts (the arm's pose, a simulation's objects), taken with a photo or on its own. */
    start: SchemaSceneStart | null;
    /** The session camera the photo was taken with; ``null`` for an uploaded or older photo. Goes with ``photo``. */
    photo_camera: string | null;
    /** Every camera's frame taken with the photo, by camera key; ``null`` for an uploaded or older photo. */
    camera_photos: Record<string, string> | null;
}

export interface SceneSetDraft {
    id: string | null;
    name: string;
    scenes: SceneDraft[];
}

const newSceneId = () => uuidv4().replaceAll('-', '').slice(0, 8);

export const emptyScene = (prompt = ''): SceneDraft => ({
    id: newSceneId(),
    name: '',
    prompt,
    objects: [],
    photo: null,
    start: null,
    photo_camera: null,
    camera_photos: null,
});

export const toDraft = (sceneSet: SchemaSceneSet | null, defaultPrompt = ''): SceneSetDraft =>
    sceneSet === null
        ? { id: null, name: 'New scene set', scenes: [emptyScene(defaultPrompt)] }
        : {
              id: sceneSet.id ?? null,
              name: sceneSet.name,
              scenes: sceneSet.scenes.map((scene) => ({
                  id: scene.id ?? newSceneId(),
                  name: scene.name,
                  prompt: scene.prompt,
                  objects: scene.objects ?? [],
                  photo: scene.photo ?? null,
                  start: scene.start ?? null,
                  photo_camera: scene.photo_camera ?? null,
                  camera_photos: scene.camera_photos ?? null,
              })),
          };

export const toWrite = (draft: SceneSetDraft): SchemaSceneSetWrite => ({
    name: draft.name.trim(),
    scenes: draft.scenes.map((scene) => ({
        id: scene.id,
        name: scene.name.trim(),
        prompt: scene.prompt.trim(),
        objects: scene.objects,
        photo: scene.photo,
        start: scene.start,
        photo_camera: scene.photo_camera,
        camera_photos: scene.camera_photos,
    })),
});

/** What a scene is called in the editor: its name, else what the server will call it. */
export const sceneLabel = (scene: Pick<SceneDraft, 'name'>, index: number) => scene.name.trim() || `Scene ${index + 1}`;

const poseKey = (start: SchemaSceneStart | null) => JSON.stringify(start?.joints ?? null);

/**
 * The earlier scene this one repeats, or ``-1``: flagged only when the prompt, the photo and the start pose all match.
 * The same prompt over different layouts is normal and never flagged.
 */
export const sameAs = (scenes: SceneDraft[], index: number): number => {
    const scene = scenes[index];
    return scenes.findIndex(
        (other, at) =>
            at < index &&
            other.prompt.trim() !== '' &&
            other.prompt.trim() === scene.prompt.trim() &&
            other.photo === scene.photo &&
            poseKey(other.start) === poseKey(scene.start)
    );
};

/** Why the set cannot be saved, or ``null``. */
export const whyNotSavable = (draft: SceneSetDraft, isDirty: boolean): string | null => {
    if (draft.name.trim() === '') {
        return 'Name the scene set';
    }
    if (draft.scenes.length === 0) {
        return 'Add a scene';
    }
    const missing = draft.scenes.findIndex((scene) => scene.prompt.trim() === '');
    if (missing >= 0) {
        return `Scene ${missing + 1} needs a model prompt`;
    }
    return isDirty ? null : 'No changes';
};
