import { getMockedLineage, LINEAGE_MODEL_IDS as ID } from '../../../test-utils/mocks/mock-lineage';
import {
    descendantsOf,
    edgeWidth,
    familyOf,
    formatSteps,
    layoutLineage,
    NODE_HEIGHT,
    NODE_WIDTH,
    ROOT_BAND,
    rowY,
} from './lineage-layout';

/** The value, which the test expects to be there. */
const present = <T>(value: T | undefined | null): T => {
    if (value === undefined || value === null) {
        throw new Error('expected a value');
    }
    return value;
};

const node = (model_id: string, parent_model_id: string | null, created_at: string) => ({
    model_id,
    parent_model_id,
    created_at,
});

describe('layoutLineage', () => {
    const layout = layoutLineage(getMockedLineage(null).nodes);

    it('makes every model without a parent in the project a root, oldest first', () => {
        expect(layout.roots).toEqual([ID['pi05 base'], ID['ACT scratch'], ID['real 11-20 hf']]);
        expect(layout.pills.map((pill) => [pill.id, pill.reason])).toEqual([
            [ID['pi05 base'], 'none'],
            [ID['ACT scratch'], 'none'],
            [ID['real 11-20 hf'], 'none'],
        ]);
        // The pill sits in the band above its root.
        const root = present(layout.nodes.get(ID['pi05 base']));
        expect(layout.pills[0]).toMatchObject({ x: root.x, y: root.y - ROOT_BAND });
    });

    it('puts each generation on its own row', () => {
        const depth = (name: string) => present(layout.nodes.get(ID[name])).depth;
        expect(depth('pi05 base')).toBe(0);
        expect([depth('sim r17'), depth('real demos'), depth('sim r20')]).toEqual([1, 1, 1]);
        expect([depth('r17 + dagger'), depth('r17 + real'), depth('real v2')]).toEqual([2, 2, 2]);
        expect(present(layout.nodes.get(ID['r17 + dagger'])).y).toBe(rowY(2));
        expect(layout.height).toBe(rowY(2) + NODE_HEIGHT);
    });

    it('orders children left to right by age and centres a parent over them', () => {
        const x = (name: string) => present(layout.nodes.get(ID[name])).x;
        expect(x('sim r17')).toBeLessThan(x('real demos'));
        expect(x('real demos')).toBeLessThan(x('sim r20'));
        expect(x('r17 + dagger')).toBeLessThan(x('r17 + real'));
        expect(x('sim r17')).toBe((x('r17 + dagger') + x('r17 + real')) / 2);
        expect(x('pi05 base')).toBe((x('sim r17') + x('sim r20')) / 2);
        // The second root's tree starts to the right of the first.
        expect(x('ACT scratch')).toBeGreaterThan(x('sim r20'));
        expect(x('real 11-20 hf')).toBeGreaterThan(x('ACT scratch'));
        expect(layout.width).toBe(x('real 11-20 hf') + NODE_WIDTH);
    });

    it('draws one edge per parent link, from the bottom of the parent to the top of the child', () => {
        expect(layout.edges).toHaveLength(6);
        const edge = present(layout.edges.find((item) => item.childId === ID['real v2']));
        const parent = present(layout.nodes.get(ID['real demos']));
        const child = present(layout.nodes.get(ID['real v2']));
        expect(edge).toMatchObject({
            parentId: ID['real demos'],
            x1: parent.x + NODE_WIDTH / 2,
            y1: parent.y + NODE_HEIGHT,
            x2: child.x + NODE_WIDTH / 2,
            y2: child.y,
        });
    });

    it('roots a model whose parent is in another project, and says so', () => {
        const outside = layoutLineage([node('a', null, '2026-01-01'), node('b', 'elsewhere', '2026-01-02')]);
        expect(outside.pills.map((pill) => [pill.id, pill.reason])).toEqual([
            ['a', 'none'],
            ['b', 'outside'],
        ]);
    });

    it('still draws models whose parent links loop, once each, from the oldest', () => {
        const looped = layoutLineage([
            node('root', null, '2026-01-01'),
            node('x', 'y', '2026-01-02'),
            node('y', 'x', '2026-01-03'),
        ]);
        expect([...looped.nodes.keys()].sort()).toEqual(['root', 'x', 'y']);
        expect(looped.pills.find((pill) => pill.id === 'x')?.reason).toBe('loop');
        expect(present(looped.nodes.get('y')).parentId).toBe('x');
        expect(looped.edges).toHaveLength(1);
    });

    it('has nothing to draw without models', () => {
        expect(layoutLineage([])).toMatchObject({ width: 0, height: 0, roots: [], edges: [] });
    });
});

describe('familyOf', () => {
    it('lights up the ancestors and descendants of a model, not its siblings or cousins', () => {
        const layout = layoutLineage(getMockedLineage(null).nodes);
        expect(familyOf(layout, ID['sim r17'])).toEqual(
            new Set([ID['sim r17'], ID['pi05 base'], ID['r17 + dagger'], ID['r17 + real']])
        );
    });
});

describe('descendantsOf', () => {
    it('collects the model and everything below it: none of them can be its parent', () => {
        const models = getMockedLineage(null).nodes.map((item) => ({
            id: item.model_id,
            parent_model_id: item.parent_model_id,
        }));
        expect(descendantsOf(models, ID['real demos'])).toEqual(new Set([ID['real demos'], ID['real v2']]));
    });
});

describe('edges', () => {
    it('labels steps in thousands', () => {
        expect([formatSteps(900), formatSteps(8000), formatSteps(12500)]).toEqual(['900', '8k', '12.5k']);
    });

    it('draws more steps thicker, unknown steps the thinnest', () => {
        expect(edgeWidth(null)).toBe(edgeWidth(2000));
        expect(edgeWidth(1000)).toBe(edgeWidth(2000));
        expect(edgeWidth(8000)).toBeGreaterThan(edgeWidth(4000));
    });
});
