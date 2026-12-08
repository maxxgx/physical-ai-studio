import { KeyboardEvent, PointerEvent, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';

import { ActionButton, Text } from '@geti-ui/ui';
import { clsx } from 'clsx';

import { SchemaLineageBase, SchemaLineageNode } from '../../../api/openapi-spec';
import { compactScoreText } from '../shared/score';
import { estimateWidth, fitText } from './fit-text';
import {
    BASE_HEIGHT,
    descendantsOf,
    familyOf,
    formatSteps,
    layoutLineage,
    LineageLayout,
    MAX_NODE_WIDTH,
    NODE_HEIGHT,
    NODE_WIDTH,
    PILL_HEIGHT,
    RootReason,
} from './lineage-layout';

import classes from './lineage.module.css';

const MIN_ZOOM = 0.2;
const MAX_ZOOM = 3;
const FIT_PADDING = 30;
/** Room at the top for the zoom buttons, which float over the tree. */
const FIT_TOP = 64;
/** A selected model opens at this zoom, on its parent, itself and its children. */
const FAMILY_ZOOM = 0.92;
/** Pointer travel, in px, below which a press is a click and not a drag. */
const CLICK_SLOP = 5;
/** The reparent handle's radius: a 24 px target at 100 %. */
export const HANDLE_RADIUS = 12;
/** At most this many dots in a node's score chip; more read as a fraction only. */
const NODE_DOTS = 6;

const ROOT_REASON: Record<RootReason, string> = {
    none: 'No parent recorded',
    outside: 'Parent in another project',
    loop: 'Parent links loop',
};

export interface Transform {
    k: number;
    x: number;
    y: number;
}

/** Where a dragged model's handle can be dropped. */
export type DropTarget = { kind: 'model'; id: string } | { kind: 'base'; id: string };

/** What dropping there does: a new parent, nothing (refused, with why), or nothing to change. */
export interface DropOutcome {
    label: string;
    isAllowed: boolean;
}

/** What dropping ``dragId``'s handle on ``target`` would do. */
export const dropOutcome = (
    nodes: SchemaLineageNode[],
    bases: SchemaLineageBase[],
    dragId: string,
    target: DropTarget
): DropOutcome => {
    const dragged = nodes.find((node) => node.model_id === dragId);
    if (dragged === undefined) {
        return { label: '', isAllowed: false };
    }
    if (target.kind === 'base') {
        const base = bases.find(({ id }) => id === target.id);
        if (base === undefined || base.policy !== dragged.policy) {
            return { label: 'Other policy', isAllowed: false };
        }
        const already = dragged.ancestry?.kind === 'base' && dragged.ancestry.confirmed === true;
        return { label: `Parent: ${base.name}`, isAllowed: !already };
    }
    const parent = nodes.find((node) => node.model_id === target.id);
    if (parent === undefined || target.id === dragId) {
        return { label: '', isAllowed: false };
    }
    const models = nodes.map((node) => ({ id: node.model_id, parent_model_id: node.parent_model_id }));
    if (descendantsOf(models, dragId).has(target.id)) {
        return { label: 'Would loop', isAllowed: false };
    }
    if (parent.policy !== dragged.policy) {
        return { label: 'Other policy', isAllowed: false };
    }
    return { label: `Parent: ${parent.name}`, isAllowed: dragged.parent_model_id !== target.id };
};

/** The view's room for the tree: its box, less what the inspector covers on the right. */
const frameOn = (
    layout: LineageLayout,
    ids: string[],
    box: { width: number; height: number },
    insetRight: number
): Transform | null => {
    const positions = ids.flatMap((id) => {
        const node = layout.nodes.get(id);
        return node ? [node] : [];
    });
    if (positions.length === 0 || box.width === 0) {
        return null;
    }
    const left = Math.min(...positions.map((node) => node.x));
    const right = Math.max(...positions.map((node) => node.x + node.width));
    const top = Math.min(...positions.map((node) => node.y));
    const bottom = Math.max(...positions.map((node) => node.y + NODE_HEIGHT));
    const room = Math.max(120, box.width - insetRight - 2 * FIT_PADDING);
    const k = Math.min(FAMILY_ZOOM, room / (right - left), (box.height - FIT_TOP - FIT_PADDING) / (bottom - top));
    return {
        k,
        x: FIT_PADDING + (room - (right - left) * k) / 2 - left * k,
        y: FIT_TOP + Math.max(0, (box.height - FIT_TOP - FIT_PADDING - (bottom - top) * k) / 2) - top * k,
    };
};

/** The selected model's parent, itself and its children: what a selection opens on. */
export const familyFrame = (layout: LineageLayout, id: string) => [
    ...(layout.nodes.get(id)?.parentId ? [layout.nodes.get(id)!.parentId!] : []),
    id,
    ...(layout.children.get(id) ?? []),
];

const prefersReducedMotion = () =>
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/** "3/3", or "1 of 3 run" for a run that was unfinished or finished early: never a rate. */
const scoreLabel = (node: SchemaLineageNode) => (node.score ? compactScoreText(node.score) : null);

const ScoreChip = ({ node, x, y }: { node: SchemaLineageNode; x: number; y: number }) => {
    const score = node.score;
    if (!score) {
        return null;
    }
    const label = compactScoreText(score);
    const planned = Math.max(score.planned, score.n);
    const dots = planned <= NODE_DOTS ? planned : 0;
    const width = 16 + label.length * 8 + dots * 9;
    const left = x - width;
    return (
        <g className={classes.chip} data-testid='score-chip'>
            <rect x={left} y={y} width={width} height={24} rx={5} />
            <text x={left + 8} y={y + 16.5}>
                {label}
            </text>
            {Array.from({ length: dots }, (_, index) => (
                <circle
                    key={index}
                    cx={left + 14 + label.length * 8 + index * 9}
                    cy={y + 12}
                    r={3.4}
                    className={
                        index < score.successes
                            ? classes.dotSuccess
                            : index < score.n
                              ? classes.dotFail
                              : classes.dotNotRun
                    }
                />
            ))}
        </g>
    );
};

interface LineageTreeProps {
    nodes: SchemaLineageNode[];
    bases?: SchemaLineageBase[];
    selectedId?: string | null;
    /** A search: models that don't match dim. */
    query?: string;
    /** What the inspector covers on the right, kept clear when framing a selection. */
    insetRight?: number;
    onSelect: (modelId: string | null) => void;
    /** One click on an "assumed" tag: the root does descend from its base. */
    onConfirmBase: (modelId: string) => void;
    /** A handle dropped on an allowed target. */
    onReparent: (modelId: string, target: DropTarget) => void;
}

/** Room for the name besides its padding. */
const NAME_PADDING = 28;

/** Room a node's score chip takes, right of its name. */
const chipRoom = (node: SchemaLineageNode) =>
    node.score ? 16 + (scoreLabel(node)?.length ?? 0) * 8 + NODE_DOTS * 9 : 0;

/** A node as wide as its full name at 17 px plus its score, within ``NODE_WIDTH``..``MAX_NODE_WIDTH``. */
export const nodeWidth = (node: SchemaLineageNode) =>
    Math.min(
        MAX_NODE_WIDTH,
        Math.max(NODE_WIDTH, Math.ceil(estimateWidth(node.name, 17) + NAME_PADDING + chipRoom(node)))
    );

/** A name on one line at 17 or 15 px; too long for the widest node, on two lines at 14 px, split between words. */
export const nameLines = (name: string, room: number): { lines: string[]; fontSize: number; isCut: boolean } => {
    const one = fitText(name, room, [17, 15]);
    if (!one.isCut) {
        return { lines: [one.text], fontSize: one.fontSize, isCut: false };
    }
    const words = name.split(' ');
    let best: string[] = [name];
    let bestWidth = Number.POSITIVE_INFINITY;
    for (let at = 1; at < words.length; at++) {
        const lines = [words.slice(0, at).join(' '), words.slice(at).join(' ')];
        const widest = Math.max(...lines.map((line) => estimateWidth(line, 14)));
        if (widest < bestWidth) {
            best = lines;
            bestWidth = widest;
        }
    }
    const fitted = best.map((line) => fitText(line, room, [14]));
    return { lines: fitted.map(({ text }) => text), fontSize: 14, isCut: fitted.some(({ isCut }) => isCut) };
};

const dragPath = (from: { x: number; y: number; width: number } | undefined, to: { x: number; y: number }) =>
    `M${(from?.x ?? 0) + (from?.width ?? NODE_WIDTH) / 2},${from?.y ?? 0} L${to.x},${to.y}`;

export const LineageTree = ({
    nodes,
    bases = [],
    selectedId = null,
    query = '',
    insetRight = 0,
    onSelect,
    onConfirmBase,
    onReparent,
}: LineageTreeProps) => {
    const layout = useMemo(() => {
        const byName = new Map(nodes.map((node) => [node.model_id, node]));
        return layoutLineage(nodes, bases, (id) => {
            const node = byName.get(id);
            return node ? nodeWidth(node) : NODE_WIDTH;
        });
    }, [nodes, bases]);
    const byId = useMemo(() => new Map(nodes.map((node) => [node.model_id, node])), [nodes]);
    const wrapRef = useRef<HTMLDivElement>(null);
    const [transform, setTransform] = useState<Transform>({ k: 1, x: FIT_PADDING, y: FIT_TOP });
    const [dragging, setDragging] = useState(false);
    const [reduceMotion] = useState(prefersReducedMotion);
    const pan = useRef<{ id: number; x: number; y: number; moved: number } | null>(null);
    const moved = useRef(0);
    const [reparent, setReparent] = useState<{
        id: string;
        x: number;
        y: number;
        target: DropTarget | null;
        outcome: DropOutcome | null;
    } | null>(null);

    const size = () => {
        const box = wrapRef.current?.getBoundingClientRect();
        return { width: box?.width || 0, height: box?.height || 0, left: box?.left || 0, top: box?.top || 0 };
    };

    const fit = useCallback(() => {
        const { width, height } = size();
        if (width === 0 || height === 0 || layout.width === 0) {
            setTransform({ k: 1, x: FIT_PADDING, y: FIT_TOP });
            return;
        }
        const k = Math.min(
            (width - 2 * FIT_PADDING) / layout.width,
            (height - FIT_TOP - FIT_PADDING) / layout.height,
            1
        );
        setTransform({ k, x: (width - layout.width * k) / 2, y: FIT_TOP });
    }, [layout]);

    const zoomAt = useCallback((factor: number, cx: number, cy: number) => {
        setTransform((current) => {
            const k = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, current.k * factor));
            return { k, x: cx - ((cx - current.x) * k) / current.k, y: cy - ((cy - current.y) * k) / current.k };
        });
    }, []);

    // Fit the whole tree when it first shows and whenever its shape changes; a selection opens on its family.
    useLayoutEffect(() => {
        const framed =
            selectedId && layout.nodes.has(selectedId)
                ? frameOn(layout, familyFrame(layout, selectedId), size(), insetRight)
                : null;
        if (framed) {
            setTransform(framed);
        } else {
            fit();
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps -- re-frame on a new layout only, not on selection
    }, [layout]);

    useEffect(() => {
        const wrap = wrapRef.current;
        if (!wrap) {
            return;
        }
        const onWheel = (event: WheelEvent) => {
            event.preventDefault();
            const box = wrap.getBoundingClientRect();
            zoomAt(
                Math.exp(-event.deltaY * (event.ctrlKey ? 0.01 : 0.0015)),
                event.clientX - box.left,
                event.clientY - box.top
            );
        };
        wrap.addEventListener('wheel', onWheel, { passive: false });
        return () => wrap.removeEventListener('wheel', onWheel);
    }, [zoomAt]);

    /** The pointer in tree coordinates. */
    const toTree = (event: { clientX: number; clientY: number }) => {
        const { left, top } = size();
        return {
            x: (event.clientX - left - transform.x) / transform.k,
            y: (event.clientY - top - transform.y) / transform.k,
        };
    };

    const targetAt = (point: { x: number; y: number }): DropTarget | null => {
        for (const position of layout.nodes.values()) {
            if (
                point.x >= position.x &&
                point.x <= position.x + position.width &&
                point.y >= position.y &&
                point.y <= position.y + NODE_HEIGHT
            ) {
                return { kind: 'model', id: position.id };
            }
        }
        for (const base of layout.bases) {
            if (
                point.x >= base.x &&
                point.x <= base.x + base.width &&
                point.y >= base.y &&
                point.y <= base.y + BASE_HEIGHT
            ) {
                return { kind: 'base', id: base.id };
            }
        }
        return null;
    };

    const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
        const element = event.target as Element;
        const handle = element.closest('[data-handle]');
        if (handle) {
            const id = handle.getAttribute('data-handle') ?? '';
            const point = toTree(event);
            wrapRef.current?.setPointerCapture?.(event.pointerId);
            setReparent({ id, ...point, target: null, outcome: null });
            return;
        }
        if (element.closest('button')) {
            return;
        }
        pan.current = { id: event.pointerId, x: event.clientX, y: event.clientY, moved: 0 };
        moved.current = 0;
    };

    const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
        if (reparent) {
            const point = toTree(event);
            const target = targetAt(point);
            const outcome = target ? dropOutcome(nodes, bases, reparent.id, target) : null;
            setReparent({ ...reparent, ...point, target, outcome: outcome?.label ? outcome : null });
            return;
        }
        const current = pan.current;
        if (!current || current.id !== event.pointerId) {
            return;
        }
        const dx = event.clientX - current.x;
        const dy = event.clientY - current.y;
        current.moved += Math.abs(dx) + Math.abs(dy);
        moved.current = current.moved;
        if (current.moved < CLICK_SLOP) {
            return;
        }
        // Captured only once it is a drag, so a plain click still reaches the node under the pointer. Lines pan.
        if (!dragging) {
            wrapRef.current?.setPointerCapture?.(event.pointerId);
            setDragging(true);
        }
        current.x = event.clientX;
        current.y = event.clientY;
        setTransform((t) => ({ ...t, x: t.x + dx, y: t.y + dy }));
    };

    const onPointerUp = (event: PointerEvent<HTMLDivElement>) => {
        if (reparent) {
            if (reparent.target && reparent.outcome?.isAllowed) {
                onReparent(reparent.id, reparent.target);
            }
            setReparent(null);
            moved.current = CLICK_SLOP;
            return;
        }
        if (pan.current?.id === event.pointerId) {
            pan.current = null;
            setDragging(false);
        }
    };

    const isClick = () => moved.current < CLICK_SLOP;

    const onNodeKey = (event: KeyboardEvent<SVGGElement>, id: string) => {
        if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            onSelect(id);
        }
    };

    // The selected family lights up; light travels parent → child along its edges unless motion is reduced.
    const family = selectedId && layout.nodes.has(selectedId) ? familyOf(layout, selectedId) : null;
    const rootOfFamily = family ? layout.roots.find((root) => family.has(root)) : undefined;
    const needle = query.trim().toLowerCase();
    const matches = (id: string) => !needle || (byId.get(id)?.name.toLowerCase().includes(needle) ?? false);
    const centre = () => {
        const { width, height } = size();
        return [width / 2, height / 2] as const;
    };

    if (nodes.length === 0) {
        return <div className={classes.empty}>No models yet</div>;
    }

    return (
        <div
            ref={wrapRef}
            className={clsx(classes.wrap, dragging && classes.dragging, reparent && classes.reparenting)}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={() => {
                setReparent(null);
                pan.current = null;
                setDragging(false);
            }}
            onClick={(event) => {
                if (event.target === event.currentTarget || (event.target as Element).tagName === 'svg') {
                    if (isClick()) onSelect(null);
                }
            }}
            data-testid='lineage-tree'
        >
            <div className={classes.tools}>
                <ActionButton isQuiet aria-label='Zoom out' onPress={() => zoomAt(0.8, ...centre())}>
                    <Text>−</Text>
                </ActionButton>
                <span className={classes.zoom}>{Math.round(transform.k * 100)}%</span>
                <ActionButton isQuiet aria-label='Zoom in' onPress={() => zoomAt(1.25, ...centre())}>
                    <Text>+</Text>
                </ActionButton>
                <ActionButton isQuiet aria-label='Fit' onPress={fit}>
                    <Text>⤢</Text>
                </ActionButton>
            </div>
            <svg
                className={clsx(classes.svg, family && classes.hl, needle && classes.searching)}
                role='img'
                aria-label='Model lineage tree'
            >
                <g
                    data-testid='lineage-canvas'
                    data-transform={`${transform.k},${transform.x},${transform.y}`}
                    transform={`translate(${transform.x.toFixed(1)},${transform.y.toFixed(1)}) scale(${transform.k})`}
                >
                    {layout.baseLinks.map((link) => {
                        const child = byId.get(link.childId)!;
                        const my = (link.y1 + link.y2) / 2;
                        const lit = family !== null && rootOfFamily === link.childId;
                        return (
                            <g key={`base-${link.childId}`}>
                                <path
                                    className={clsx(classes.edge, classes.assumed, lit && classes.on)}
                                    data-flow={lit && !reduceMotion ? 'true' : undefined}
                                    d={`M${link.x1},${link.y1} C${link.x1},${my} ${link.x2},${my} ${link.x2},${
                                        link.y2
                                    }`}
                                >
                                    {link.confirmed && <title>Set by hand</title>}
                                </path>
                                {!link.confirmed && (
                                    <g
                                        className={classes.assumedTag}
                                        role='button'
                                        tabIndex={0}
                                        aria-label={`Confirm ${child.name} descends from ${
                                            layout.bases.find(({ id }) => id === link.baseId)?.name ?? 'its base'
                                        }`}
                                        data-testid={`assumed-${link.childId}`}
                                        onClick={(event) => {
                                            event.stopPropagation();
                                            if (isClick()) onConfirmBase(link.childId);
                                        }}
                                        onKeyDown={(event) => {
                                            if (event.key === 'Enter' || event.key === ' ') {
                                                event.preventDefault();
                                                onConfirmBase(link.childId);
                                            }
                                        }}
                                    >
                                        <title>Click to confirm</title>
                                        <rect x={link.x2 - 38} y={link.y2 - 36} width={76} height={22} rx={11} />
                                        <text x={link.x2} y={link.y2 - 20.5} textAnchor='middle'>
                                            assumed
                                        </text>
                                    </g>
                                )}
                            </g>
                        );
                    })}
                    {layout.bases.map((base) => (
                        <g key={base.id} className={classes.base} data-testid={`lineage-base-${base.id}`}>
                            <title>{base.id}</title>
                            <rect
                                x={base.x}
                                y={base.y}
                                width={base.width}
                                height={BASE_HEIGHT}
                                rx={BASE_HEIGHT / 2}
                                className={clsx(reparent?.target?.id === base.id && classes.dropTarget)}
                            />
                            <circle cx={base.x + 20} cy={base.y + BASE_HEIGHT / 2} r={4} />
                            <text x={base.x + 32} y={base.y + 26}>
                                {base.name}
                            </text>
                        </g>
                    ))}
                    {layout.pills.map((pill) => {
                        const node = layout.nodes.get(pill.id)!;
                        const centreX = node.x + node.width / 2;
                        return (
                            <g key={`pill-${pill.id}`} className={classes.pill}>
                                <title>{ROOT_REASON[pill.reason]}</title>
                                <path
                                    className={clsx(classes.edge, classes.assumed)}
                                    d={`M${centreX},${pill.y + PILL_HEIGHT} L${centreX},${node.y}`}
                                />
                                <circle cx={centreX} cy={pill.y + PILL_HEIGHT / 2} r={PILL_HEIGHT / 2} />
                                <text x={centreX} y={pill.y + 17} textAnchor='middle'>
                                    ?
                                </text>
                            </g>
                        );
                    })}
                    {layout.edges.map((edge) => {
                        const my = (edge.y1 + edge.y2) / 2;
                        const lit = family?.has(edge.childId) && family.has(edge.parentId);
                        return (
                            <path
                                key={`edge-${edge.childId}`}
                                className={clsx(classes.edge, lit && classes.on)}
                                data-flow={lit && !reduceMotion ? 'true' : undefined}
                                data-testid={`edge-${edge.childId}`}
                                d={`M${edge.x1},${edge.y1} C${edge.x1},${my} ${edge.x2},${my} ${edge.x2},${edge.y2}`}
                            />
                        );
                    })}
                    {layout.edges.map((edge) => {
                        const steps = byId.get(edge.childId)?.train_steps;
                        if (!steps) {
                            return null;
                        }
                        return (
                            <text
                                key={`steps-${edge.childId}`}
                                className={classes.steps}
                                x={edge.x2 + 8}
                                y={(edge.y1 + edge.y2) / 2 + 4}
                                data-testid={`edge-steps-${edge.childId}`}
                            >
                                {`${formatSteps(steps)} steps`}
                            </text>
                        );
                    })}
                    {[...layout.nodes.values()].map((position) => {
                        const node = byId.get(position.id)!;
                        const { x, y, width } = position;
                        const name = nameLines(node.name, width - NAME_PADDING - chipRoom(node));
                        const isSelected = selectedId === position.id;
                        return (
                            <g
                                key={position.id}
                                className={clsx(
                                    classes.node,
                                    family?.has(position.id) && classes.on,
                                    isSelected && classes.selected,
                                    !matches(position.id) && classes.dim,
                                    reparent?.target?.id === position.id && classes.dropTarget
                                )}
                                data-testid={`lineage-node-${position.id}`}
                                role='button'
                                tabIndex={0}
                                aria-pressed={isSelected}
                                aria-label={`${node.name}${node.score ? `, ${scoreLabel(node)}` : ''}`}
                                onClick={(event) => {
                                    event.stopPropagation();
                                    if (isClick()) onSelect(position.id);
                                }}
                                onKeyDown={(event) => onNodeKey(event, position.id)}
                            >
                                {name.isCut && <title>{node.name}</title>}
                                <rect
                                    className={classes.nodeBox}
                                    x={x}
                                    y={y}
                                    width={width}
                                    height={NODE_HEIGHT}
                                    rx={10}
                                />
                                <text
                                    className={classes.name}
                                    x={x + 16}
                                    y={name.lines.length > 1 ? y + 24 : y + 34}
                                    style={{ fontSize: `${name.fontSize}px` }}
                                    data-testid='node-name'
                                >
                                    {name.lines.map((line, index) => (
                                        <tspan key={index} x={x + 16} dy={index === 0 ? 0 : name.fontSize + 2}>
                                            {index < name.lines.length - 1 ? `${line} ` : line}
                                        </tspan>
                                    ))}
                                </text>
                                <ScoreChip node={node} x={x + width - 10} y={y + 16} />
                                <circle
                                    className={classes.handle}
                                    cx={x + width / 2}
                                    cy={y}
                                    r={HANDLE_RADIUS}
                                    data-handle={position.id}
                                    role='button'
                                    aria-label={`Drag to change the parent of ${node.name}`}
                                    data-testid={`handle-${position.id}`}
                                />
                                <circle className={classes.handleDot} cx={x + width / 2} cy={y} r={4} />
                            </g>
                        );
                    })}
                    {reparent && (
                        <g className={classes.dragLine} pointerEvents='none'>
                            <path d={dragPath(layout.nodes.get(reparent.id), reparent)} />
                        </g>
                    )}
                </g>
            </svg>
            {reparent?.outcome && (
                <div
                    className={clsx(classes.outcome, !reparent.outcome.isAllowed && classes.outcomeRefused)}
                    role='status'
                    data-testid='drop-outcome'
                >
                    {reparent.outcome.label}
                </div>
            )}
        </div>
    );
};
