// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Camera alignment settings, per project and camera key (the backend's, see `cameraKey`). The reference, opacity,
// mode and guides are kept in the browser's local storage (they survive a reload); whether the overlay is shown is
// not: it is off on every page load, so a reload always shows the plain camera image.

import { useCallback, useSyncExternalStore } from 'react';

export type AlignmentMode = 'blend' | 'difference' | 'edges';

export type ReferenceSource =
    | { kind: 'dataset'; datasetId: string; datasetName: string; camera: string; episode: number; frame: number }
    | { kind: 'file'; name: string };

/**
 * A reference the page gives, in place of the one chosen in the settings: the scene photo an evaluation lines a camera
 * up with. The mode, opacity and guides stay the camera's own.
 */
export interface FixedReference {
    /** A same-origin image URL or a data URL. */
    url: string;
    /** What it is, as the Align panel names it ("Scene 2 photo"). */
    label: string;
    /** Shown or not as the page says, whatever the camera's Align switch says (the run page: from the start). */
    shown?: boolean;
    /** In place of the camera's own mode, opacity and guides (the run page's edges, without guides). */
    settings?: Partial<Pick<AlignmentSettings, 'mode' | 'opacity' | 'guides'>>;
}

export interface AlignmentSettings {
    /** The reference image as a data URL, or null before one was chosen. */
    reference: string | null;
    source: ReferenceSource | null;
    /** 0..1 */
    opacity: number;
    mode: AlignmentMode;
    /** A centre cross and a rule-of-thirds grid on top. */
    guides: boolean;
}

export const DEFAULT_SETTINGS: AlignmentSettings = {
    reference: null,
    source: null,
    opacity: 0.5,
    mode: 'blend',
    guides: true,
};

const storageKey = (projectId: string, camera: string) => `studio.camera-alignment.${projectId}.${camera}`;

const read = (key: string, defaults?: Partial<AlignmentSettings>): AlignmentSettings => {
    const base = defaults ? { ...DEFAULT_SETTINGS, ...defaults } : DEFAULT_SETTINGS;
    try {
        const raw = window.localStorage.getItem(key);
        return raw === null ? base : { ...base, ...(JSON.parse(raw) as AlignmentSettings) };
    } catch {
        return base;
    }
};

const cache = new Map<string, AlignmentSettings>();
/** Shown overlays, for this page load only. */
const shown = new Set<string>();
const listeners = new Set<() => void>();
const notify = () => listeners.forEach((listener) => listener());
const subscribe = (listener: () => void) => {
    listeners.add(listener);
    return () => {
        listeners.delete(listener);
    };
};

const settingsFor = (key: string, defaults?: Partial<AlignmentSettings>): AlignmentSettings => {
    let settings = cache.get(key);
    if (settings === undefined) {
        settings = read(key, defaults);
        cache.set(key, settings);
    }
    return settings;
};

/** For tests: forget everything held in memory. */
export const resetAlignmentMemory = () => {
    cache.clear();
    shown.clear();
    notify();
};

export interface CameraAlignment {
    settings: AlignmentSettings;
    update: (change: Partial<AlignmentSettings>) => void;
    /** Shown over the live image (never after a reload). */
    visible: boolean;
    setVisible: (visible: boolean) => void;
}

/**
 * The alignment overlay's settings for one camera (or a shared scope such as an evaluation's scene overlay) of a
 * project, shared by every view of that key. `defaults` seed the initial settings when nothing is stored yet.
 */
export const useCameraAlignment = (
    projectId: string,
    camera: string,
    defaults?: Partial<AlignmentSettings>
): CameraAlignment => {
    const key = storageKey(projectId, camera);
    const settings = useSyncExternalStore(subscribe, () => settingsFor(key, defaults));
    const visible = useSyncExternalStore(subscribe, () => shown.has(key));

    const update = useCallback(
        (change: Partial<AlignmentSettings>) => {
            const next = { ...settingsFor(key, defaults), ...change };
            cache.set(key, next);
            try {
                window.localStorage.setItem(key, JSON.stringify(next));
            } catch (error) {
                console.warn('Camera alignment settings not saved:', error);
            }
            notify();
        },
        // `defaults` only seeds a cold cache miss; key identifies the stored bucket.
        // eslint-disable-next-line react-hooks/exhaustive-deps
        [key]
    );

    const setVisible = useCallback(
        (value: boolean) => {
            if (value) {
                shown.add(key);
            } else {
                shown.delete(key);
            }
            notify();
        },
        [key]
    );

    return { settings, update, visible, setVisible };
};
