// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { ComponentProps } from 'react';

import { cameraKey } from '../cameras/camera-key';
import { CameraView } from '../cameras/camera-view';
import { AlignmentControls } from './alignment-controls';
import { AlignmentOverlay } from './alignment-overlay';
import { FixedReference, useCameraAlignment } from './alignment-settings';

/**
 * The Align button of a camera, for the header above its view (not on the view, so the image keeps its full size).
 * `camera` may be the display name or the backend's key: settings and dataset matching use the key, so every view
 * and button of one camera share them.
 */
export const CameraAlignmentButton = ({
    projectId,
    camera,
    reference,
}: {
    projectId: string;
    camera: string;
    /** Line the camera up with this image (a scene's photo) instead of a reference chosen in the panel. */
    reference?: FixedReference;
}) => {
    const key = cameraKey(camera);
    const alignment = useCameraAlignment(projectId, key);
    return (
        <AlignmentControls
            projectId={projectId}
            camera={camera}
            cameraKey={key}
            alignment={alignment}
            reference={reference}
        />
    );
};

/** A camera view with the alignment reference over the image when shown. Its button is `CameraAlignmentButton`. */
export const CameraAlignmentView = ({
    projectId,
    camera,
    reference,
    ...view
}: {
    projectId: string;
    camera: string;
    /** Shown in place of the reference chosen in the panel (see `CameraAlignmentButton`). */
    reference?: FixedReference;
} & Omit<ComponentProps<typeof CameraView>, 'overlay'>) => {
    const alignment = useCameraAlignment(projectId, cameraKey(camera));
    const settings =
        reference === undefined
            ? alignment.settings
            : { ...alignment.settings, ...reference.settings, reference: reference.url };
    const shown = (reference?.shown ?? alignment.visible) && settings.reference !== null;
    return <CameraView {...view} overlay={shown ? <AlignmentOverlay settings={settings} /> : null} />;
};
