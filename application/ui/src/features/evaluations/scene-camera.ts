import { useMemo, useState } from 'react';

import { SchemaScene, SchemaSessionCamera } from '../../api/openapi-spec';
import { AlignmentSettings, CameraAlignment, FixedReference, useCameraAlignment } from '../camera-alignment';
import { scenePhotoUrl } from './api';

const OVERVIEW = /overview|overhead|top|front|scene/i;

/** Shared alignment bucket for every evaluation camera of a project (separate from the Cameras page). */
const SCENE_ALIGNMENT_KEY = 'evaluate-scene';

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

/** Default scene overlay: edges, no guides, so every live camera stays readable from the start. */
export const SCENE_OVERLAY = { mode: 'edges', guides: false } as const;

/**
 * Shared scene alignment state for all live cameras on the Evaluate run page and Scene Set editor:
 * - starts visible (on) every time the page opens, toggled by C or the Align popover switch
 * - mode, opacity and guides are shared across all cameras and persisted in localStorage (default: edges, no guides)
 */
export const useSceneAlignment = (project_id: string): CameraAlignment => {
    const stored = useCameraAlignment(project_id, SCENE_ALIGNMENT_KEY, SCENE_OVERLAY);
    const [visible, setVisible] = useState(true);
    return useMemo(
        () => ({
            settings: stored.settings,
            update: stored.update,
            visible,
            setVisible,
        }),
        [stored.settings, stored.update, visible]
    );
};

/** A scene frame as a camera's alignment reference, shown with the shared scene alignment settings. */
export const frameReference = (
    project_id: string,
    photo: string | null | undefined,
    label: string,
    shown?: boolean,
    settings?: Partial<Pick<AlignmentSettings, 'mode' | 'opacity' | 'guides'>>
): FixedReference | undefined =>
    photo
        ? {
              url: scenePhotoUrl(project_id, photo),
              label,
              shown,
              settings: settings ?? SCENE_OVERLAY,
          }
        : undefined;
