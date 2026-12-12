import { describe, expect, it } from '@rstest/core';

import {
    computeTargetWeights,
    hexToRgb,
    pickRolloutAtCameraPixel,
    slotHexColor,
} from './ghost-replay-engine';

describe('ghost-replay-engine', () => {
    it('maps slot colors deterministically and parses hex RGB', () => {
        expect(slotHexColor(0)).toBe('#4f8ff7');
        expect(slotHexColor(4)).toBe('#4f8ff7');
        expect(hexToRgb('#4f8ff7')).toEqual([79, 143, 247]);
        expect(hexToRgb('#fff')).toEqual([255, 255, 255]);
    });

    it('computes equal weights when nothing is focused, and foreground + ghost weights on focus', () => {
        const eq = computeTargetWeights(['a', 'b', 'c'], null, 'solo');
        expect(eq.a).toBeCloseTo(1 / 3, 5);
        expect(eq.b).toBeCloseTo(1 / 3, 5);
        expect(eq.c).toBeCloseTo(1 / 3, 5);

        const solo = computeTargetWeights(['a', 'b', 'c'], 'b', 'solo');
        expect(solo.b).toBeCloseTo(0.78, 5);
        expect(solo.a).toBeCloseTo(0.11, 5);
        expect(solo.c).toBeCloseTo(0.11, 5);

        const clean = computeTargetWeights(['a', 'b', 'c'], 'a', 'clean');
        expect(clean.a).toBe(1);
        expect(clean.b).toBe(0);
        expect(clean.c).toBe(0);
    });

    it('picks the most divergent rollout under a camera pixel in Motion Diff / Ghost Tint modes', () => {
        const W = 8;
        const H = 8;
        const makeSolid = (r: number, g: number, b: number) => {
            const buf = new Uint8ClampedArray(W * H * 4);
            for (let i = 0; i < buf.length; i += 4) {
                buf[i] = r;
                buf[i + 1] = g;
                buf[i + 2] = b;
                buf[i + 3] = 255;
            }
            return buf;
        };
        const a = makeSolid(100, 100, 100);
        const b = makeSolid(100, 100, 100);
        const c = makeSolid(100, 100, 100);
        // Rollout C has a bright white object around pixel (4, 4)
        for (let y = 2; y <= 6; y += 1) {
            for (let x = 2; x <= 6; x += 1) {
                const idx = (y * W + x) * 4;
                c[idx] = 240;
                c[idx + 1] = 240;
                c[idx + 2] = 240;
            }
        }

        const picked = pickRolloutAtCameraPixel({
            visibleIds: ['a', 'b', 'c'],
            pinnedId: null,
            blendMode: 'diff',
            wipePos: 0.5,
            frameCache: { a, b, c },
            width: W,
            height: H,
            nx: 0.5,
            ny: 0.5,
        });
        expect(picked).toBe('c');

        const staticSpot = pickRolloutAtCameraPixel({
            visibleIds: ['a', 'b', 'c'],
            pinnedId: null,
            blendMode: 'diff',
            wipePos: 0.5,
            frameCache: { a, b, c: makeSolid(100, 100, 100) },
            width: W,
            height: H,
            nx: 0.5,
            ny: 0.5,
        });
        expect(staticSpot).toBeNull();
    });

    it('picks left or right side in Split Wipe mode and tile index in Side-by-Side mode', () => {
        expect(
            pickRolloutAtCameraPixel({
                visibleIds: ['a', 'b', 'c'],
                pinnedId: 'b',
                blendMode: 'wipe',
                wipePos: 0.5,
                frameCache: undefined,
                width: 100,
                height: 100,
                nx: 0.25,
                ny: 0.5,
            })
        ).toBe('b');

        expect(
            pickRolloutAtCameraPixel({
                visibleIds: ['a', 'b', 'c'],
                pinnedId: null,
                blendMode: 'grid',
                wipePos: 0.5,
                frameCache: undefined,
                width: 100,
                height: 100,
                nx: 0.75,
                ny: 0.25,
            })
        ).toBe('b');
    });
});
