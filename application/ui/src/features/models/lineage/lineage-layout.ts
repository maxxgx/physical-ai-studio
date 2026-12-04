/**
 * Top-down layout of the project's model lineage, as the team's model hub draws it.
 *
 * A model whose parent is not among the project's models is a root. Each root gets a pill above it that says why it
 * is one: no parent recorded, a parent outside the project, or a parent link that loops back on itself (a loop the
 * server refuses to create, but older rows could hold one). Children sit left to right, oldest first; a parent is
 * centred over its children.
 */

export const NODE_WIDTH = 176;
export const NODE_HEIGHT = 92;
export const COLUMN_GAP = 24;
export const ROW_GAP = 58;
/** Room above the first row for the pills over the roots. */
export const ROOT_BAND = 54;
export const PILL_HEIGHT = 28;
/** Extra columns between the trees of two roots. */
const TREE_GAP = 0.25;

export type RootReason = 'none' | 'outside' | 'loop';

export interface LineageInput {
    model_id: string;
    parent_model_id?: string | null;
    created_at?: string | null;
}

export interface PositionedNode {
    id: string;
    depth: number;
    x: number;
    y: number;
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

export interface LineageLayout {
    nodes: Map<string, PositionedNode>;
    pills: RootPill[];
    edges: LineageEdge[];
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

export const columnX = (column: number) => column * (NODE_WIDTH + COLUMN_GAP);
export const rowY = (depth: number) => ROOT_BAND + depth * (NODE_HEIGHT + ROW_GAP);

export const layoutLineage = (input: readonly LineageInput[]): LineageLayout => {
    const byId = new Map(input.map((node) => [node.model_id, node]));
    const sorted = input.toSorted(oldestFirst);
    const children = new Map<string, string[]>();
    const reasons = new Map<string, RootReason>();

    for (const node of sorted) {
        const parent = node.parent_model_id ?? null;
        if (parent === null) {
            reasons.set(node.model_id, 'none');
        } else if (!byId.has(parent)) {
            reasons.set(node.model_id, 'outside');
        } else {
            children.set(parent, [...(children.get(parent) ?? []), node.model_id]);
        }
    }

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
        nodes.set(id, { id, depth, x: columnX(column), y: rowY(depth), parentId: parentOf.get(id) ?? null });
    }

    const pills = roots.map((id) => {
        const node = nodes.get(id)!;
        return { id, reason: reasons.get(id)!, x: node.x, y: node.y - ROOT_BAND };
    });

    const edges: LineageEdge[] = [];
    for (const node of nodes.values()) {
        if (node.parentId === null) {
            continue;
        }
        const parent = nodes.get(node.parentId)!;
        edges.push({
            parentId: parent.id,
            childId: node.id,
            x1: parent.x + NODE_WIDTH / 2,
            y1: parent.y + NODE_HEIGHT,
            x2: node.x + NODE_WIDTH / 2,
            y2: node.y,
        });
    }

    const width = Math.max(0, columnX(nextColumn - TREE_GAP) - COLUMN_GAP);
    const height = nodes.size === 0 ? 0 : rowY(maxDepth) + NODE_HEIGHT;
    return { nodes, pills, edges, children: drawn, roots, width, height };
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

/** Thicker for more steps, as the hub draws it: 2k steps or fewer is the thinnest line. */
export const edgeWidth = (steps: number | null | undefined): number =>
    1.4 + Math.max(0, Math.log2((steps ?? 2000) / 2000)) * 1.1;
