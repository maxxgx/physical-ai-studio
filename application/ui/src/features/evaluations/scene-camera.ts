import { SchemaScene, SchemaSessionCamera } from '../../api/openapi-spec';
import type { FixedReference } from '../camera-alignment';
import { scenePhotoUrl } from './api';

const OVERVIEW = /overview|overhead|top|front|scene/i;

/**
 * A scene's camera and the others: the camera its photo was taken with, so the scene can be laid out by its photo; a
 * photo without one (uploaded, or taken before cameras were kept) falls back to the overview, else the first camera.
 */
export const sceneCameras = (cameras: SchemaSessionCamera[], photoCamera: string | null | undefined) => {
    const main =
        cameras.find((camera) => photoCamera != null && camera.key === photoCamera) ??
        cameras.find((camera) => OVERVIEW.test(`${camera.name} ${camera.key}`)) ??
        cameras[0];
    return { main, others: cameras.filter((camera) => camera !== main) };
};

type ScenePhotos = Pick<SchemaScene, 'photo' | 'photo_camera' | 'camera_photos'>;

/**
 * The scene's frame of one camera, taken with its photo: the camera's own frame, else the photo itself for the camera
 * it was taken with (or, for a photo that does not say, the scene's camera, ``isMain``); ``null`` when there is none.
 */
export const cameraPhoto = (scene: ScenePhotos | null | undefined, cameraKey: string, isMain: boolean) => {
    if (!scene?.photo) {
        return null;
    }
    const own = scene.camera_photos?.[cameraKey];
    if (own) {
        return own;
    }
    const isPhotoCamera = scene.photo_camera != null ? scene.photo_camera === cameraKey : isMain;
    return isPhotoCamera ? scene.photo : null;
};

/** How a scene's frame is laid over a live camera: its edges, nothing else on top, so the live image stays clear. */
export const SCENE_OVERLAY = { mode: 'edges', guides: false } as const;

/** A scene frame as a camera's alignment reference, shown or not as the page says; ``undefined`` without a frame. */
export const frameReference = (
    project_id: string,
    photo: string | null | undefined,
    label: string,
    shown?: boolean
): FixedReference | undefined =>
    photo ? { url: scenePhotoUrl(project_id, photo), label, shown, settings: SCENE_OVERLAY } : undefined;
