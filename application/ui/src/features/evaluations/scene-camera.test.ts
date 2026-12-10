import { describe, expect, it } from '@rstest/core';

import { SchemaSessionCamera } from '../../api/openapi-spec';
import { photoReference, sceneCameras } from './scene-camera';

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

describe('photoReference', () => {
    it("is the scene photo's URL with a label, and nothing without a photo", () => {
        expect(photoReference('p1', 'a'.repeat(32) + '.jpg', 'Scene 2 photo')).toEqual({
            url: expect.stringContaining(`/api/projects/p1/scene-photos/${'a'.repeat(32)}.jpg`),
            label: 'Scene 2 photo',
        });
        expect(photoReference('p1', null, 'Scene 2 photo')).toBeUndefined();
    });
});
