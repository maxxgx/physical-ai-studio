import { beforeEach, describe, expect, it } from '@rstest/core';
import { act, renderHook } from '@testing-library/react';

import { SchemaSessionCamera } from '../../api/openapi-spec';
import { resetAlignmentMemory } from '../camera-alignment/alignment-settings';
import { cameraPhoto, frameReference, sceneCameras, useSceneAlignment } from './scene-camera';

const camera = (key: string, name = key): SchemaSessionCamera => ({
    camera_id: `id-${key}`,
    name,
    key,
    width: 640,
    height: 480,
});

describe('sceneCameras', () => {
    const cameras = [camera('useful_right'), camera('useful_left'), camera('overhead')];

    it("puts the photo's camera first and keeps the others in order", () => {
        const { main, others } = sceneCameras(cameras, 'useful_left');
        expect(main?.key).toBe('useful_left');
        expect(others.map(({ key }) => key)).toEqual(['useful_right', 'overhead']);
    });

    it('falls back to an overview-like camera, by name or key, then to the first', () => {
        expect(sceneCameras(cameras, null).main?.key).toBe('overhead');
        expect(sceneCameras(cameras, 'gone').main?.key).toBe('overhead');
        expect(sceneCameras([camera('cam_a', 'Front view'), camera('cam_b')], null).main?.key).toBe('cam_a');
        expect(sceneCameras([camera('wrist'), camera('gripper')], undefined).main?.key).toBe('wrist');
        expect(sceneCameras([], 'overhead')).toEqual({ main: undefined, others: [] });
    });
});

describe('cameraPhoto', () => {
    const frames = { photo: 'top.jpg', photo_camera: 'overhead', camera_photos: { useful_left: 'left.jpg' } };

    it('gives each camera its own frame, and the photo to the camera that took it', () => {
        expect(cameraPhoto(frames, 'useful_left', false)).toBe('left.jpg');
        expect(cameraPhoto(frames, 'overhead', true)).toBe('top.jpg');
        expect(cameraPhoto(frames, 'useful_right', false)).toBeNull();
    });

    it('gives a photo that does not say its camera to the scene camera only, and nothing without a photo', () => {
        const older = { photo: 'top.jpg', photo_camera: null, camera_photos: null };
        expect(cameraPhoto(older, 'overhead', true)).toBe('top.jpg');
        expect(cameraPhoto(older, 'useful_left', false)).toBeNull();
        expect(cameraPhoto({ ...frames, photo: null }, 'useful_left', false)).toBeNull();
        expect(cameraPhoto(null, 'overhead', true)).toBeNull();
    });
});

describe('frameReference', () => {
    it("is the frame's URL, its edges without guides by default, or the given settings, and nothing without a frame", () => {
        expect(frameReference('p1', 'a'.repeat(32) + '.jpg', 'Scene 2 · overhead', true)).toEqual({
            url: expect.stringContaining(`/api/projects/p1/scene-photos/${'a'.repeat(32)}.jpg`),
            label: 'Scene 2 · overhead',
            shown: true,
            settings: { mode: 'edges', guides: false },
        });
        expect(
            frameReference('p1', 'a'.repeat(32) + '.jpg', 'Scene 2 · overhead', false, { mode: 'blend', guides: true })
        ).toEqual({
            url: expect.stringContaining(`/api/projects/p1/scene-photos/${'a'.repeat(32)}.jpg`),
            label: 'Scene 2 · overhead',
            shown: false,
            settings: { mode: 'blend', guides: true },
        });
        expect(frameReference('p1', null, 'Scene 2 · overhead', true)).toBeUndefined();
    });
});

describe('useSceneAlignment', () => {
    beforeEach(() => {
        window.localStorage.clear();
        resetAlignmentMemory();
    });

    it('starts visible in edges mode without guides, shares changes across cameras, and persists mode', () => {
        const first = renderHook(() => useSceneAlignment('p1'));
        expect(first.result.current.visible).toBe(true);
        expect(first.result.current.settings).toMatchObject({ mode: 'edges', guides: false });

        const second = renderHook(() => useSceneAlignment('p1'));
        act(() => first.result.current.update({ mode: 'blend', guides: true }));
        expect(second.result.current.settings).toMatchObject({ mode: 'blend', guides: true });

        resetAlignmentMemory();
        const reloaded = renderHook(() => useSceneAlignment('p1'));
        expect(reloaded.result.current.visible).toBe(true);
        expect(reloaded.result.current.settings).toMatchObject({ mode: 'blend', guides: true });
    });
});
