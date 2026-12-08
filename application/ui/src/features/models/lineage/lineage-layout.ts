/**
 * Top-down layout of the project's model lineage.
 *
 * A pretrained base (``pi05 base``) sits centred above the models that descend from it with no recorded parent. Any
 * other model whose parent is not among the project's models is a root that floats with a "?" above it: no parent
 * recorded (and no base to assume), a parent outside the project, or parent links that loop. Children sit left to
 * right, oldest first; a parent is centred over its children.
 */

/** The narrowest a model node gets; a longer name widens it up to ``MAX_NODE_WIDTH``. */
export const NODE_WIDTH = 190;
export const MAX_NODE_WIDTH = 340;
export const NODE_HEIGHT = 56;
export const COLUMN_GAP = 36;
export const ROW_GAP = 64;
/** Room above the first row for the "?" over a floating root. */
export const ROOT_BAND = 54;
export const PILL_HEIGHT = 24;
/** Room above the first row for the base nodes and their "assumed" tags. */
export const BASE_BAND = 132;
export const BASE_HEIGHT = 40;
/** Extra columns between the trees of two roots. */
const TREE_GAP = 0.25;

export type RootReason = 'none' | 'outside' | 'loop';

export interface LineageInput {
    model_id: string;
    parent_model_id?: string | null;
    created_at?: string | null;
    ancestry?: { kind?: 'parent' | 'base' | 'unknown'; base_id?: string; confirmed?: boolean } | null;
}

export interface LineageBaseInput {
    id: string;
    name: string;
}

export interface PositionedNode {
    id: string;
    depth: number;
    x: number;
    y: number;
    /** Sized to its name and score. */
    width: number;
    /** The parent drawn in the tree; null for a root. */
    parentId: string | null;
}

export interface RootPill {
    id: string;
    reason: RootReason;
    x: number;
    y: number;
}

export interface LineageEdge {
    parentId: string;
    childId: string;
    x1: number;
    y1: number;
    x2: number;
    y2: number;
}

export interface PositionedBase {
    id: string;
    name: string;
    x: number;
    y: number;
    width: number;
    /** The roots that descend from it, left to right. */
    roots: string[];
}

/** The dotted link from a base to a root that descends from it, assumed until confirmed (always a gap). */
export interface BaseLink {
    baseId: string;
    childId: string;
    confirmed: boolean;
    x1: number;
    y1: number;
    x2: number;
    y2: number;
}

export interface LineageLayout {
    nodes: Map<string, PositionedNode>;
    pills: RootPill[];
    edges: LineageEdge[];
    bases: PositionedBase[];
    baseLinks: BaseLink[];
    /** Children by parent id, in drawing order. */
    children: Map<string, string[]>;
    /** Root ids, left to right. */
    roots: string[];
    width: number;
    height: number;
}

const createdAt = (node: LineageInput) => (node.created_at ? Date.parse(node.created_at) : Number.POSITIVE_INFINITY);

const oldestFirst = (a: LineageInput, b: LineageInput) =>
    createdAt(a) - createdAt(b) || a.model_id.localeCompare(b.model_id);

/** A base node's width: its name at 15 px bold plus a dot and padding. */
export const baseWidth = (name: string) => Math.max(110, Math.round(name.length * 9.6 + 48));

export const columnX = (column: number, pitch = NODE_WIDTH + COLUMN_GAP) => column * pitch;

/**
 * ``widthOf`` sizes each model's node to its content; the columns are as wide as the widest node, and each node sits
 * centred in its column, so no two overlap however long a name is.
 */
export const layoutLineage = (
    input: readonly LineageInput[],
    baseInput: readonly LineageBaseInput[] = [],
    widthOf: (id: string) => number = () => NODE_WIDTH
): LineageLayout => {
    const widths = new Map(input.map((node) => [node.model_id, Math.max(NODE_WIDTH, widthOf(node.model_id))]));
    const columnWidth = Math.max(NODE_WIDTH, ...widths.values());
    const pitch = columnWidth + COLUMN_GAP;
    const byId = new Map(input.map((node) => [node.model_id, node]));
    const sorted = input.toSorted(oldestFirst);
    const children = new Map<string, string[]>();
    const reasons = new Map<string, RootReason>();
    const baseOf = new Map<string, string>();
    const knownBases = new Set(baseInput.map(({ id }) => id));

    for (const node of sorted) {
        const parent = node.parent_model_id ?? null;
        if (parent !== null && byId.has(parent)) {
            children.set(parent, [...(children.get(parent) ?? []), node.model_id]);
        } else if (parent === null && node.ancestry?.kind === 'base' && knownBases.has(node.ancestry.base_id ?? '')) {
            baseOf.set(node.model_id, node.ancestry.base_id ?? '');
        } else {
            reasons.set(node.model_id, parent === null ? 'none' : 'outside');
        }
    }
    const usedBases = baseInput.filter(({ id }) => [...baseOf.values()].includes(id));
    const top = usedBases.length > 0 ? BASE_BAND : ROOT_BAND;
    const rowY = (depth: number) => top + depth * (NODE_HEIGHT + ROW_GAP);

    const columns = new Map<string, { column: number; depth: number }>();
    const parentOf = new Map<string, string | null>();
    let nextColumn = 0;
    let maxDepth = 0;

    const place = (id: string, depth: number, parent: string | null) => {
        parentOf.set(id, parent);
        maxDepth = Math.max(maxDepth, depth);
        const kids = (children.get(id) ?? []).filter((kid) => !columns.has(kid) && !parentOf.has(kid));
        if (kids.length === 0) {
            columns.set(id, { column: nextColumn++, depth });
            return;
        }
        kids.forEach((kid) => place(kid, depth + 1, id));
        const first = columns.get(kids[0])!;
        const last = columns.get(kids[kids.length - 1])!;
        columns.set(id, { column: (first.column + last.column) / 2, depth });
    };

    const roots: string[] = [];
    const startTree = (id: string) => {
        roots.push(id);
        place(id, 0, null);
        nextColumn += TREE_GAP;
    };

    // Each base's roots together, under it; then the roots that float.
    for (const base of usedBases) {
        sorted.filter((node) => baseOf.get(node.model_id) === base.id).forEach((node) => startTree(node.model_id));
        nextColumn += TREE_GAP;
    }
    sorted.filter((node) => reasons.has(node.model_id)).forEach((node) => startTree(node.model_id));
    // Whatever no root reaches sits on a loop of parent links: draw each loop from its oldest model.
    for (const node of sorted) {
        if (!columns.has(node.model_id)) {
            reasons.set(node.model_id, 'loop');
            startTree(node.model_id);
        }
    }
    // Only the links actually drawn count as children (a loop's closing link is not drawn).
    const drawn = new Map<string, string[]>();
    for (const node of sorted) {
        const parent = parentOf.get(node.model_id);
        if (parent) {
            drawn.set(parent, [...(drawn.get(parent) ?? []), node.model_id]);
        }
    }

    const nodes = new Map<string, PositionedNode>();
    for (const [id, { column, depth }] of columns) {
        const width = widths.get(id) ?? NODE_WIDTH;
        nodes.set(id, {
            id,
            depth,
            x: columnX(column, pitch) + (columnWidth - width) / 2,
            y: rowY(depth),
            width,
            parentId: parentOf.get(id) ?? null,
        });
    }

    const pills = roots
        .filter((id) => reasons.has(id))
        .map((id) => {
            const node = nodes.get(id)!;
            return { id, reason: reasons.get(id)!, x: node.x, y: node.y - ROOT_BAND };
        });

    const bases: PositionedBase[] = usedBases.map((base) => {
        const own = roots.filter((id) => baseOf.get(id) === base.id);
        const left = Math.min(...own.map((id) => nodes.get(id)!.x));
        const right = Math.max(...own.map((id) => nodes.get(id)!.x + nodes.get(id)!.width));
        const width = baseWidth(base.name);
        return { id: base.id, name: base.name, x: (left + right) / 2 - width / 2, y: 0, width, roots: own };
    });
    const baseLinks: BaseLink[] = bases.flatMap((base) =>
        base.roots.map((id) => {
            const node = nodes.get(id)!;
            const ancestry = byId.get(id)?.ancestry;
            return {
                baseId: base.id,
                childId: id,
                confirmed: ancestry?.confirmed === true,
                x1: base.x + base.width / 2,
                y1: base.y + BASE_HEIGHT,
                x2: node.x + node.width / 2,
                y2: node.y,
            };
        })
    );

    const edges: LineageEdge[] = [];
    for (const node of nodes.values()) {
        if (node.parentId === null) {
            continue;
        }
        const parent = nodes.get(node.parentId)!;
        edges.push({
            parentId: parent.id,
            childId: node.id,
            x1: parent.x + parent.width / 2,
            y1: parent.y + NODE_HEIGHT,
            x2: node.x + node.width / 2,
            y2: node.y,
        });
    }

    const width = Math.max(0, columnX(nextColumn - TREE_GAP, pitch) - COLUMN_GAP);
    const height = nodes.size === 0 ? 0 : rowY(maxDepth) + NODE_HEIGHT;
    return { nodes, pills, edges, bases, baseLinks, children: drawn, roots, width, height };
};

/** The model, its ancestors and its descendants: what hovering it lights up. */
export const familyOf = (layout: LineageLayout, id: string): Set<string> => {
    const family = new Set<string>([id]);
    let parent = layout.nodes.get(id)?.parentId ?? null;
    while (parent !== null && !family.has(parent)) {
        family.add(parent);
        parent = layout.nodes.get(parent)?.parentId ?? null;
    }
    const stack = [id];
    while (stack.length > 0) {
        for (const kid of layout.children.get(stack.pop()!) ?? []) {
            if (!family.has(kid)) {
                family.add(kid);
                stack.push(kid);
            }
        }
    }
    return family;
};

/** Ids of the model and every model below it: none of them can become its parent. */
export const descendantsOf = (
    models: readonly { id?: string; parent_model_id?: string | null }[],
    id: string
): Set<string> => {
    const kids = new Map<string, string[]>();
    for (const model of models) {
        if (model.id && model.parent_model_id) {
            kids.set(model.parent_model_id, [...(kids.get(model.parent_model_id) ?? []), model.id]);
        }
    }
    const found = new Set<string>([id]);
    const stack = [id];
    while (stack.length > 0) {
        for (const kid of kids.get(stack.pop()!) ?? []) {
            if (!found.has(kid)) {
                found.add(kid);
                stack.push(kid);
            }
        }
    }
    return found;
};

/** 8000 -> "8k", 12500 -> "12.5k", 900 -> "900". */
export const formatSteps = (steps: number): string => {
    if (steps < 1000) {
        return String(steps);
    }
    const thousands = steps / 1000;
    return `${Number.isInteger(thousands) ? thousands : Number(thousands.toFixed(1))}k`;
};
