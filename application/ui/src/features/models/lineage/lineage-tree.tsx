import { KeyboardEvent, PointerEvent, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';

import { ActionButton, Text } from '@geti-ui/ui';
import { clsx } from 'clsx';

import { SchemaLineageNode } from '../../../api/openapi-spec';
import { estimateWidth, fitText } from './fit-text';
import {
    COLUMN_GAP,
    edgeWidth,
    familyOf,
    formatSteps,
    layoutLineage,
    NODE_HEIGHT,
    NODE_WIDTH,
    PILL_HEIGHT,
    RootReason,
} from './lineage-layout';

import classes from './lineage.module.css';

/** The data-mix bar's parts, in drawing order. */
export const MIX_PARTS = [
    { key: 'sim_teleop', label: 'Sim teleop', className: classes.simTeleop },
    { key: 'real_teleop', label: 'Real teleop', className: classes.realTeleop },
    { key: 'model', label: 'Model (eval / DAgger)', className: classes.modelDriven },
    { key: 'unknown', label: 'Unknown', className: classes.unknown },
] as const;

const BAR_WIDTH = 76;
const CHIP_WIDTH = 74;
/** The name's room in a node, and its font sizes: one step smaller before it is cut in the middle. */
const NAME_WIDTH = NODE_WIDTH - 24;
const NAME_SIZES = [17, 14];
/** An edge label's pill at most as wide as a node and its gap allow (siblings' labels never touch), and its fonts. */
const EDGE_LABEL_WIDTH = NODE_WIDTH + COLUMN_GAP - 8;
const EDGE_LABEL_PADDING = 14;
const EDGE_LABEL_SIZES = [11, 10];
const MIN_ZOOM = 0.2;
const MAX_ZOOM = 3;
const FIT_PADDING = 30;
/** Room at the top for the zoom buttons and the help line, which float over the tree. */
const FIT_TOP = 64;
/** Pointer travel, in px, below which a press is a click and not a drag. */
const CLICK_SLOP = 5;

const ROOT_COPY: Record<RootReason, { text: string; action?: string }> = {
    none: { text: 'No parent recorded', action: 'Set parent' },
    outside: { text: 'Parent in another project' },
    loop: { text: 'Parent links loop', action: 'Set parent' },
};

export const scoreText = (node: SchemaLineageNode): string => {
    const score = node.score;
    if (!score) {
        return '—';
    }
    if (score.n === 0) {
        return '0 scored';
    }
    return `${score.successes}/${score.n} · ${Math.round((score.success_rate ?? 0) * 100)}%`;
};

/** The dataset a node is linked to, by name (its id if the project has no such dataset). */
const linkedDataset = (node: SchemaLineageNode) => node.dataset_name ?? node.dataset_id ?? null;

/** Whether the node's linked dataset has no episodes: nothing recorded there, as imports often are. */
export const hasNoEpisodes = (node: SchemaLineageNode) => node.data_mix?.total === 0;

const mixText = (node: SchemaLineageNode) => {
    const mix = node.data_mix;
    const dataset = linkedDataset(node);
    if (!mix) {
        return dataset === null
            ? 'none: no linked dataset'
            : `composition unknown: the metadata or episode tags of “${dataset}” cannot be read`;
    }
    if (mix.total === 0) {
        return `no episodes in its linked dataset “${dataset ?? '—'}” (nothing recorded there)`;
    }
    return (
        `${mix.total} episodes in its ${mix.source === 'snapshot' ? 'training snapshot' : 'linked dataset now'}: ` +
        MIX_PARTS.map((part) => `${part.label.toLowerCase()} ${mix[part.key] ?? 0}`).join(', ')
    );
};

/** The edge's label: the child's dataset, cut in the middle if it must be, and its training steps whole. */
export const edgeLabel = (child: SchemaLineageNode) => {
    const steps = child.train_steps ? ` · ${formatSteps(child.train_steps)}` : '';
    const room = EDGE_LABEL_WIDTH - EDGE_LABEL_PADDING;
    const dataset = child.dataset_name ?? 'no dataset';
    for (const size of EDGE_LABEL_SIZES) {
        if (estimateWidth(`${dataset}${steps}`, size, true) <= room) {
            return { text: `${dataset}${steps}`, fontSize: size, full: `${dataset}${steps}` };
        }
    }
    const fontSize = EDGE_LABEL_SIZES[EDGE_LABEL_SIZES.length - 1];
    const fitted = fitText(dataset, room - estimateWidth(steps, fontSize, true), [fontSize], true);
    return { text: `${fitted.text}${steps}`, fontSize, full: `${dataset}${steps}` };
};

const tooltip = (node: SchemaLineageNode, evaluationName: string | null) =>
    [
        `${node.name} · v${node.version} · ${node.policy}`,
        `id ${node.model_id}`,
        `linked dataset: ${linkedDataset(node) ?? '—'}${node.train_steps ? ` · ${node.train_steps} steps` : ''}${
            node.trained_in_studio ? '' : ' · imported'
        }`,
        `data: ${mixText(node)}`,
        evaluationName
            ? node.score
                ? `${evaluationName}: ${node.score.successes}/${node.score.n} succeeded · ${node.score.aborted} aborted`
                : `${evaluationName}: not in this evaluation`
            : 'no evaluation selected',
    ].join('\n');

interface Transform {
    k: number;
    x: number;
    y: number;
}

interface LineageTreeProps {
    nodes: SchemaLineageNode[];
    /** The evaluation the scores come from; null shows every chip as "—". */
    evaluationName: string | null;
    selectedId?: string | null;
    onOpen: (modelId: string) => void;
    onSetParent: (modelId: string) => void;
}

export const LineageTree = ({ nodes, evaluationName, selectedId, onOpen, onSetParent }: LineageTreeProps) => {
    const layout = useMemo(() => layoutLineage(nodes), [nodes]);
    const byId = useMemo(() => new Map(nodes.map((node) => [node.model_id, node])), [nodes]);
    const wrapRef = useRef<HTMLDivElement>(null);
    const [transform, setTransform] = useState<Transform>({ k: 1, x: FIT_PADDING, y: FIT_TOP });
    const [hovered, setHovered] = useState<string | null>(null);
    const [dragging, setDragging] = useState(false);
    const drag = useRef<{ id: number; x: number; y: number; moved: number } | null>(null);
    const moved = useRef(0);

    const size = () => {
        const box = wrapRef.current?.getBoundingClientRect();
        return { width: box?.width || 0, height: box?.height || 0 };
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
            1.25
        );
        setTransform({ k, x: (width - layout.width * k) / 2, y: FIT_TOP });
    }, [layout]);

    const zoomAt = useCallback((factor: number, cx: number, cy: number) => {
        setTransform((current) => {
            const k = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, current.k * factor));
            return { k, x: cx - ((cx - current.x) * k) / current.k, y: cy - ((cy - current.y) * k) / current.k };
        });
    }, []);

    const centreOn = useCallback(
        (id: string) => {
            const node = layout.nodes.get(id);
            const { width, height } = size();
            if (!node || width === 0) {
                return;
            }
            setTransform((current) => {
                const k = Math.max(current.k, 0.9);
                return {
                    k,
                    x: width / 2 - (node.x + NODE_WIDTH / 2) * k,
                    y: height / 2 - (node.y + NODE_HEIGHT / 2) * k,
                };
            });
        },
        [layout]
    );

    // Fit the whole tree when it first shows and whenever its shape changes; a deep link centres on its model.
    useLayoutEffect(() => {
        fit();
        if (selectedId && layout.nodes.has(selectedId)) {
            centreOn(selectedId);
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps -- re-fit on a new layout only, not on selection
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

    const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
        if ((event.target as Element).closest('button')) {
            return;
        }
        drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY, moved: 0 };
        moved.current = 0;
    };

    const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
        const current = drag.current;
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
        // Captured only once it is a drag, so a plain click still reaches the node under the pointer.
        if (!dragging) {
            wrapRef.current?.setPointerCapture?.(event.pointerId);
            setDragging(true);
        }
        current.x = event.clientX;
        current.y = event.clientY;
        setTransform((t) => ({ ...t, x: t.x + dx, y: t.y + dy }));
    };

    const onPointerUp = (event: PointerEvent<HTMLDivElement>) => {
        if (drag.current?.id === event.pointerId) {
            drag.current = null;
            setDragging(false);
        }
    };

    const open = (id: string) => {
        if (moved.current < CLICK_SLOP) {
            onOpen(id);
        }
    };

    const onNodeKey = (event: KeyboardEvent<SVGGElement>, id: string) => {
        if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            onOpen(id);
        }
    };

    const family = hovered ? familyOf(layout, hovered) : null;
    const on = (id: string) => (family?.has(id) ? classes.on : undefined);
    const centre = () => {
        const { width, height } = size();
        return [width / 2, height / 2] as const;
    };

    if (nodes.length === 0) {
        return <div className={classes.empty}>No models in this project yet.</div>;
    }

    return (
        <div
            ref={wrapRef}
            className={clsx(classes.wrap, dragging && classes.dragging)}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={onPointerUp}
            data-testid='lineage-tree'
        >
            <div className={classes.tools}>
                <ActionButton aria-label='Zoom in' onPress={() => zoomAt(1.25, ...centre())}>
                    <Text>+</Text>
                </ActionButton>
                <ActionButton aria-label='Zoom out' onPress={() => zoomAt(0.8, ...centre())}>
                    <Text>−</Text>
                </ActionButton>
                <ActionButton onPress={fit}>
                    <Text>Fit</Text>
                </ActionButton>
            </div>
            <div className={classes.help}>
                drag to pan · scroll to zoom · hover a model for its family · click to open
            </div>
            <svg className={clsx(classes.svg, family && classes.hl)} role='img' aria-label='Model lineage tree'>
                <g transform={`translate(${transform.x.toFixed(1)},${transform.y.toFixed(1)}) scale(${transform.k})`}>
                    {layout.pills.map((pill) => {
                        const copy = ROOT_COPY[pill.reason];
                        const node = layout.nodes.get(pill.id)!;
                        const centreX = pill.x + NODE_WIDTH / 2;
                        return (
                            <g key={`pill-${pill.id}`} className={clsx(classes.pill, on(pill.id))}>
                                <path
                                    className={classes.edge}
                                    strokeWidth={1.2}
                                    d={`M${centreX},${pill.y + PILL_HEIGHT} L${centreX},${node.y}`}
                                />
                                <rect
                                    x={pill.x}
                                    y={pill.y}
                                    width={NODE_WIDTH}
                                    height={PILL_HEIGHT}
                                    rx={PILL_HEIGHT / 2}
                                />
                                <text x={centreX} y={pill.y + 18} textAnchor='middle'>
                                    {copy.text}
                                    {copy.action && (
                                        <>
                                            {' · '}
                                            <tspan
                                                className={classes.pillAction}
                                                role='button'
                                                aria-label={`Set parent of ${byId.get(pill.id)?.name ?? 'model'}`}
                                                onClick={(event) => {
                                                    event.stopPropagation();
                                                    if (moved.current < CLICK_SLOP) onSetParent(pill.id);
                                                }}
                                            >
                                                {copy.action}
                                            </tspan>
                                        </>
                                    )}
                                </text>
                            </g>
                        );
                    })}
                    {layout.edges.map((edge) => {
                        const child = byId.get(edge.childId)!;
                        const my = (edge.y1 + edge.y2) / 2;
                        return (
                            <path
                                key={`edge-${edge.childId}`}
                                className={clsx(
                                    classes.edge,
                                    child.train_steps == null && classes.edgeUnknownSteps,
                                    family?.has(edge.childId) && family.has(edge.parentId) && classes.on
                                )}
                                strokeWidth={edgeWidth(child.train_steps).toFixed(1)}
                                d={`M${edge.x1},${edge.y1} C${edge.x1},${my} ${edge.x2},${my} ${edge.x2},${edge.y2}`}
                            />
                        );
                    })}
                    {layout.edges.map((edge) => {
                        const child = byId.get(edge.childId)!;
                        const label = edgeLabel(child);
                        const width = estimateWidth(label.text, label.fontSize, true) + EDGE_LABEL_PADDING;
                        return (
                            <g
                                key={`label-${edge.childId}`}
                                className={clsx(
                                    classes.edgeLabel,
                                    family?.has(edge.childId) && family.has(edge.parentId) && classes.on
                                )}
                                data-testid={`edge-label-${edge.childId}`}
                            >
                                <title>{label.full}</title>
                                <rect x={edge.x2 - width / 2} y={edge.y2 - 30} width={width} height={18} rx={9} />
                                <text
                                    x={edge.x2}
                                    y={edge.y2 - 17.5}
                                    textAnchor='middle'
                                    style={{ fontSize: `${label.fontSize}px` }}
                                >
                                    {label.text}
                                </text>
                            </g>
                        );
                    })}
                    {[...layout.nodes.values()].map((position) => {
                        const node = byId.get(position.id)!;
                        const { x, y } = position;
                        const mix = node.data_mix;
                        let barX = x + 12;
                        const total = mix?.total ?? 0;
                        const name = fitText(node.name, NAME_WIDTH, NAME_SIZES);
                        return (
                            <g
                                key={position.id}
                                className={clsx(
                                    classes.node,
                                    on(position.id),
                                    selectedId === position.id && classes.selected
                                )}
                                data-testid={`lineage-node-${position.id}`}
                                role='button'
                                tabIndex={0}
                                aria-label={`${node.name}, version ${node.version}, score ${scoreText(node)}${
                                    hasNoEpisodes(node) ? ', no episodes in its linked dataset' : ''
                                }`}
                                onMouseEnter={() => setHovered(position.id)}
                                onMouseLeave={() => setHovered(null)}
                                onFocus={() => setHovered(position.id)}
                                onBlur={() => setHovered(null)}
                                onClick={() => open(position.id)}
                                onKeyDown={(event) => onNodeKey(event, position.id)}
                            >
                                <title>{tooltip(node, evaluationName)}</title>
                                <rect
                                    className={classes.nodeBox}
                                    x={x}
                                    y={y}
                                    width={NODE_WIDTH}
                                    height={NODE_HEIGHT}
                                    rx={10}
                                />
                                <text className={classes.meta} x={x + 12} y={y + 20}>
                                    {`${node.policy} · v${node.version}${node.trained_in_studio ? '' : ' · imported'}`}
                                </text>
                                <text
                                    className={classes.name}
                                    x={x + 12}
                                    y={y + 45}
                                    style={{ fontSize: `${name.fontSize}px` }}
                                    data-testid='node-name'
                                >
                                    {name.text}
                                </text>
                                <text className={classes.id} x={x + 12} y={y + 62}>
                                    {node.model_id.slice(0, 8)}
                                </text>
                                {hasNoEpisodes(node) ? (
                                    // Not an empty track, which reads as "composition unknown": nothing is recorded.
                                    <text
                                        className={classes.noEpisodes}
                                        x={x + 12}
                                        y={y + 75.5}
                                        data-testid='no-episodes'
                                    >
                                        <tspan x={x + 12}>No episodes in</tspan>
                                        <tspan x={x + 12} dy={11}>
                                            linked dataset
                                        </tspan>
                                    </text>
                                ) : (
                                    <rect
                                        className={classes.barTrack}
                                        x={x + 12}
                                        y={y + 74}
                                        width={BAR_WIDTH}
                                        height={8}
                                    />
                                )}
                                {total > 0 &&
                                    MIX_PARTS.map((part) => {
                                        const count = mix?.[part.key] ?? 0;
                                        if (count === 0) {
                                            return null;
                                        }
                                        const width = (BAR_WIDTH * count) / total;
                                        const rect = (
                                            <rect
                                                key={part.key}
                                                className={part.className}
                                                data-testid={`mix-${part.key}`}
                                                x={barX.toFixed(1)}
                                                y={y + 74}
                                                width={Math.max(width - 1, 0.6).toFixed(1)}
                                                height={8}
                                            />
                                        );
                                        barX += width;
                                        return rect;
                                    })}
                                <rect
                                    className={classes.chip}
                                    x={x + NODE_WIDTH - 12 - CHIP_WIDTH}
                                    y={y + 67}
                                    width={CHIP_WIDTH}
                                    height={20}
                                    rx={4}
                                />
                                {node.score && (
                                    <rect
                                        className={classes.chipAccent}
                                        x={x + NODE_WIDTH - 12 - CHIP_WIDTH}
                                        y={y + 67}
                                        width={2.5}
                                        height={20}
                                    />
                                )}
                                <text
                                    className={node.score ? classes.chipText : classes.chipEmpty}
                                    x={x + NODE_WIDTH - 12 - CHIP_WIDTH / 2}
                                    y={y + 81}
                                    textAnchor='middle'
                                    data-testid='score-chip'
                                >
                                    {scoreText(node)}
                                </text>
                            </g>
                        );
                    })}
                </g>
            </svg>
        </div>
    );
};
