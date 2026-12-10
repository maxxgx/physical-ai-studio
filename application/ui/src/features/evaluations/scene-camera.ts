import { SchemaSessionCamera } from '../../api/openapi-spec';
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

/** A scene's photo as a camera's alignment reference; ``undefined`` while the scene has none. */
export const photoReference = (
    project_id: string,
    photo: string | null | undefined,
    label: string
): FixedReference | undefined => (photo ? { url: scenePhotoUrl(project_id, photo), label } : undefined);
