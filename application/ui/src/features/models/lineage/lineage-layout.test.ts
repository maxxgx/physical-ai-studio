import { getMockedLineage, LINEAGE_MODEL_IDS as ID, PI05_BASE } from '../../../test-utils/mocks/mock-lineage';
import {
    BASE_BAND,
    descendantsOf,
    familyOf,
    formatSteps,
    layoutLineage,
    NODE_HEIGHT,
    NODE_WIDTH,
    ROOT_BAND,
    ROW_GAP,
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
    const lineage = getMockedLineage(null);
    const layout = layoutLineage(lineage.nodes, lineage.bases);
    const x = (name: string) => present(layout.nodes.get(ID[name])).x;

    it('puts the base above the models that descend from it, centred over them', () => {
        const [base] = layout.bases;
        expect(base.id).toBe(PI05_BASE.id);
        expect(base.roots).toEqual([ID['sim r17'], ID['real demos'], ID['sim r20'], ID['real 11-20 hf']]);
        const left = x('sim r17');
        const right = x('real 11-20 hf') + NODE_WIDTH;
        expect(base.x + base.width / 2).toBe((left + right) / 2);
        expect(base.y).toBe(0);
        expect(present(layout.nodes.get(ID['sim r17'])).y).toBe(BASE_BAND);
        // One dotted link per root; the confirmed one has no "assumed" tag to click.
        expect(layout.baseLinks.map((link) => [link.childId, link.confirmed])).toEqual([
            [ID['sim r17'], false],
            [ID['real demos'], false],
            [ID['sim r20'], false],
            [ID['real 11-20 hf'], true],
        ]);
    });

    it('floats a root with no base to assume (ACT from scratch) with a "?"', () => {
        expect(layout.pills.map((pill) => [pill.id, pill.reason])).toEqual([[ID['ACT scratch'], 'none']]);
        const root = present(layout.nodes.get(ID['ACT scratch']));
        expect(layout.pills[0]).toMatchObject({ x: root.x, y: root.y - ROOT_BAND });
        expect(x('ACT scratch')).toBeGreaterThan(x('real 11-20 hf'));
    });

    it('puts each generation on its own row and centres a parent over its children', () => {
        const depth = (name: string) => present(layout.nodes.get(ID[name])).depth;
        expect([depth('sim r17'), depth('real demos'), depth('sim r20')]).toEqual([0, 0, 0]);
        expect([depth('r17 + dagger'), depth('r17 + real'), depth('real v2')]).toEqual([1, 1, 1]);
        expect(present(layout.nodes.get(ID['r17 + dagger'])).y).toBe(BASE_BAND + NODE_HEIGHT + ROW_GAP);
        expect(x('r17 + dagger')).toBeLessThan(x('r17 + real'));
        expect(x('sim r17')).toBe((x('r17 + dagger') + x('r17 + real')) / 2);
    });

    it('draws one edge per parent link, from the bottom of the parent to the top of the child', () => {
        expect(layout.edges).toHaveLength(3);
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
        expect(outside.bases).toEqual([]);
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
        expect(layoutLineage([])).toMatchObject({ width: 0, height: 0, roots: [], edges: [], bases: [] });
    });
});

describe('familyOf', () => {
    it('lights up the ancestors and descendants of a model, not its siblings or cousins', () => {
        const lineage = getMockedLineage(null);
        const layout = layoutLineage(lineage.nodes, lineage.bases);
        expect(familyOf(layout, ID['r17 + dagger'])).toEqual(new Set([ID['r17 + dagger'], ID['sim r17']]));
        expect(familyOf(layout, ID['sim r17'])).toEqual(new Set([ID['sim r17'], ID['r17 + dagger'], ID['r17 + real']]));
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
});
