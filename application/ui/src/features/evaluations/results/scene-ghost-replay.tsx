import { CSSProperties, PointerEvent as ReactPointerEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { Button, ButtonGroup, Content, Dialog, Divider, Heading, Loading } from '@geti-ui/ui';
import { useQueries } from '@tanstack/react-query';
import { clsx } from 'clsx';

import { $api, fetchClient } from '../../../api/client';
import { SchemaEpisode, SchemaEvaluation, SchemaEvaluationTrial, SchemaScene } from '../../../api/openapi-spec';
import { useProjectId } from '../../projects/use-project';
import { isUnavailableRobot } from '../../robots/robot-types';
import { scenePhotoUrl } from '../api';
import { formatDuration, trialSeconds } from '../format';
import { slotOf, trialModel, trialNumber } from '../run/run-model';
import {
    CameraBlendMode,
    computeTargetWeights,
    FocusCameraMode,
    GhostCameraRollout,
    pickRolloutAtCameraPixel,
    renderGhostCameraCanvas,
    slotHexColor,
} from './ghost-replay-engine';
import { GhostRobotTrack, MultiGhostRobotViewer } from './ghost-robot-viewer';

import classes from './scene-ghost-replay.module.css';

const OVERVIEW_RE = /overview|overhead|top|front|scene/i;
const MAIN_CAM_W = 480;
const MAIN_CAM_H = 360;
const SUB_CAM_W = 320;
const SUB_CAM_H = 240;

const BLEND_LABELS: Record<CameraBlendMode, string> = {
    diff: 'Motion Diff',
    ghost: 'Ghost Tint',
    wipe: 'Split Wipe',
    grid: 'Side-by-Side',
};

const formatClock = (seconds: number): string => {
    const clamped = Math.max(0, seconds);
    const m = Math.floor(clamped / 60);
    const rem = (clamped % 60).toFixed(1).padStart(4, '0');
    return `${String(m).padStart(2, '0')}:${rem}`;
};

const shortLabel = (name: string): string => {
    const trimmed = name.trim();
    const first = trimmed.split(/\s+/)[0] ?? trimmed;
    return first.length > 14 ? `${first.slice(0, 13)}…` : first;
};

const resultLabel = (trial: SchemaEvaluationTrial): string => {
    if (trial.status === 'scored') {
        return trial.result === 'success' ? 'Success' : 'Fail';
    }
    return trial.status === 'skipped' ? 'Skipped' : 'Recorded';
};

/** Build a scene-level list of recorded trials (one default per model, or all trials if multiple runs exist). */
export const sceneRecordedTrials = (evaluation: SchemaEvaluation, sceneId: string): SchemaEvaluationTrial[] =>
    (evaluation.trials ?? []).filter((t) => t.scene_id === sceneId && t.episode_index != null);

/** Pick which camera keys exist across loaded episodes, putting overview/overhead first. */
const orderedCameraKeys = (episodes: (SchemaEpisode | undefined)[]): string[] => {
    const keys = new Set<string>();
    for (const ep of episodes) {
        if (!ep) {
            continue;
        }
        for (const k of Object.keys(ep.videos ?? {})) {
            keys.add(k);
        }
    }
    return [...keys].sort((a, b) => {
        const ao = OVERVIEW_RE.test(a) ? 0 : 1;
        const bo = OVERVIEW_RE.test(b) ? 0 : 1;
        return ao - bo || a.localeCompare(b);
    });
};

const cameraLabel = (key: string): string => key.replace(/^observation\.images\./, '');

interface SceneGhostReplayDialogProps {
    evaluation: SchemaEvaluation;
    scene: SchemaScene;
    sceneIndex: number;
    close: () => void;
}

export const SceneGhostReplayDialog = ({ evaluation, scene, sceneIndex, close }: SceneGhostReplayDialogProps) => {
    const { project_id } = useProjectId();
    const datasetId = evaluation.dataset_id ?? null;

    // Recorded trials on this scene, ordered by model slot then trial index
    const sceneTrials = useMemo(() => {
        const list = sceneRecordedTrials(evaluation, scene.id ?? '');
        return [...list].sort(
            (a, b) => slotOf(evaluation, a.model_id) - slotOf(evaluation, b.model_id) || a.index - b.index
        );
    }, [evaluation, scene.id]);

    // Fetch dataset + environment so we can resolve the 3D robot URDF
    const { data: dataset } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}',
        { params: { path: { dataset_id: datasetId ?? '' } } },
        { enabled: datasetId !== null }
    );
    const environmentId = dataset?.environment_id ?? evaluation.environment_id ?? null;
    const { data: environment } = $api.useQuery(
        'get',
        '/api/projects/{project_id}/environments/{environment_id}',
        { params: { path: { project_id, environment_id: environmentId ?? '' } } },
        { enabled: environmentId !== null }
    );

    const robot = useMemo(() => {
        const robots = environment?.robots ?? [];
        const follower =
            robots.find((entry) => !entry.robot.type.toLowerCase().includes('leader'))?.robot ?? robots[0]?.robot;
        if (!follower || isUnavailableRobot(follower)) {
            return null;
        }
        return follower;
    }, [environment]);

    // Fetch all episodes for this scene in parallel
    const episodeQueries = useQueries({
        queries: sceneTrials.map((trial) => ({
            queryKey: ['ghost-replay-episode', datasetId, trial.episode_index],
            queryFn: async () => {
                const { data, error } = await fetchClient.GET('/api/dataset/{dataset_id}/episodes/{episode_index}', {
                    params: { path: { dataset_id: datasetId ?? '', episode_index: trial.episode_index ?? 0 } },
                });
                if (error || !data) {
                    throw new Error('Failed to load episode');
                }
                return data;
            },
            enabled: datasetId !== null && trial.episode_index != null,
            staleTime: 60_000,
            retry: false,
        })),
    });

    const episodes = useMemo(() => episodeQueries.map((q) => q.data), [episodeQueries]);
    const isLoadingEpisodes = episodeQueries.some((q) => q.isPending);

    // Build stable rollout descriptors for each recorded trial on this scene
    const rollouts = useMemo(() => {
        const countByModel = new Map<string, number>();
        for (const t of sceneTrials) {
            countByModel.set(t.model_id, (countByModel.get(t.model_id) ?? 0) + 1);
        }
        const seenModel = new Map<string, number>();
        return sceneTrials.map((trial, idx) => {
            const ep = episodes[idx];
            const slot = slotOf(evaluation, trial.model_id);
            const model = trialModel(evaluation, trial);
            const runNum = (seenModel.get(trial.model_id) ?? 0) + 1;
            seenModel.set(trial.model_id, runNum);
            const multiRun = (countByModel.get(trial.model_id) ?? 0) > 1;
            const displayName = multiRun
                ? `${model?.name ?? `Trial ${trialNumber(trial.index)}`} (#${runNum})`
                : (model?.name ?? `Trial ${trialNumber(trial.index)}`);
            const durationS = ep && ep.fps > 0 ? ep.length / ep.fps : (trialSeconds(trial) ?? 0);
            return {
                id: `trial-${trial.index}`,
                trial,
                episode: ep,
                slot,
                color: slotHexColor(slot),
                name: displayName,
                shortName: shortLabel(model?.name ?? `T${trialNumber(trial.index)}`),
                resultLabel: resultLabel(trial),
                durationS,
                labels: evaluation.labels.filter((l) => (trial.label_ids ?? []).includes(l.id)),
            };
        });
    }, [episodes, evaluation, sceneTrials]);

    const camKeys = useMemo(() => orderedCameraKeys(episodes), [episodes]);
    const primaryCam = camKeys[0] ?? null;
    const secondaryCams = camKeys.slice(1);
    const maxDurationS = useMemo(
        () => Math.max(0.5, ...rollouts.map((r) => r.durationS)),
        [rollouts]
    );

    // UI state
    const [visibleMap, setVisibleMap] = useState<Record<string, boolean>>({});
    const [hoveredId, setHoveredId] = useState<string | null>(null);
    const [pinnedId, setPinnedId] = useState<string | null>(null);
    const [blendMode, setBlendMode] = useState<CameraBlendMode>('diff');
    const [focusMode, setFocusMode] = useState<FocusCameraMode>('solo');
    const [ghostAlpha, setGhostAlpha] = useState(0.34);
    const [tintStrength, setTintStrength] = useState(0.55);
    const [wipePos, setWipePos] = useState(0.5);
    const [isPlaying, setIsPlaying] = useState(false);
    const [speed, setSpeed] = useState(1);
    const [timeS, setTimeS] = useState(0);
    const [selectedJointIdx, setSelectedJointIdx] = useState(0);
    const [liveWeights, setLiveWeights] = useState<Record<string, number>>({});

    const isVisible = useCallback((id: string) => visibleMap[id] !== false, [visibleMap]);
    const activeFocusId = hoveredId ?? pinnedId;

    // Refs synced with latest React state for the 60fps rAF compositor
    const stateRef = useRef({
        isPlaying,
        speed,
        timeS,
        blendMode,
        focusMode,
        ghostAlpha,
        tintStrength,
        wipePos,
        focusId: activeFocusId,
        maxDurationS,
    });
    stateRef.current = {
        isPlaying,
        speed,
        timeS,
        blendMode,
        focusMode,
        ghostAlpha,
        tintStrength,
        wipePos,
        focusId: activeFocusId,
        maxDurationS,
    };

    const weightsRef = useRef<Record<string, number>>({});
    const videoRefs = useRef<Record<string, Record<string, HTMLVideoElement | null>>>({});
    const canvasRefs = useRef<Record<string, HTMLCanvasElement | null>>({});
    const scratchRef = useRef<HTMLCanvasElement | null>(null);
    const frameCacheRef = useRef<Record<string, Record<string, Uint8ClampedArray>>>({});
    const chartCanvasRef = useRef<HTMLCanvasElement | null>(null);
    const staticBgRef = useRef<Uint8ClampedArray | null>(null);

    // Load the scene's static reference photo (if available) for clean FG-over-faint-ghost layering on overview.
    useEffect(() => {
        staticBgRef.current = null;
        if (!scene.photo) {
            return;
        }
        let cancelled = false;
        const img = new Image();
        img.crossOrigin = 'anonymous';
        img.onload = () => {
            if (cancelled) {
                return;
            }
            const c = document.createElement('canvas');
            c.width = MAIN_CAM_W;
            c.height = MAIN_CAM_H;
            const cx = c.getContext('2d');
            if (!cx) {
                return;
            }
            cx.drawImage(img, 0, 0, MAIN_CAM_W, MAIN_CAM_H);
            try {
                staticBgRef.current = cx.getImageData(0, 0, MAIN_CAM_W, MAIN_CAM_H).data;
            } catch {
                staticBgRef.current = null;
            }
        };
        img.src = scenePhotoUrl(project_id, scene.photo);
        return () => {
            cancelled = true;
        };
    }, [project_id, scene.photo]);

    // Sync all hidden video elements to the shared relative episode clock
    const syncVideos = useCallback(
        (targetTimeS: number, playing: boolean, playbackSpeed: number, forceSeek: boolean) => {
            for (const r of rollouts) {
                if (!r.episode) {
                    continue;
                }
                for (const camKey of camKeys) {
                    const videoEl = videoRefs.current[r.id]?.[camKey];
                    const ev = r.episode.videos[camKey];
                    if (!videoEl || !ev || videoEl.readyState < 1) {
                        continue;
                    }
                    const epDur = Math.max(0.05, ev.end - ev.start);
                    const localT = Math.min(epDur - 0.04, Math.max(0, targetTimeS));
                    const absT = ev.start + localT;
                    const drift = Math.abs(videoEl.currentTime - absT);
                    const tol = playing ? 0.18 : 0.04;
                    if ((forceSeek && drift > 0.01) || (!videoEl.seeking && drift > tol)) {
                        try {
                            videoEl.currentTime = absT;
                        } catch {
                            // ignore seek error before metadata ready
                        }
                    }
                    if (playing && targetTimeS < epDur - 0.05) {
                        if (videoEl.playbackRate !== playbackSpeed) {
                            videoEl.playbackRate = playbackSpeed;
                        }
                        if (videoEl.paused) {
                            void videoEl.play().catch(() => undefined);
                        }
                    } else if (!videoEl.paused) {
                        videoEl.pause();
                    }
                }
            }
        },
        [camKeys, rollouts]
    );

    // Draw joint divergence mini-chart
    const jointKeys = useMemo(() => {
        const first = episodes.find((e) => e && e.action_keys.length > 0);
        return first?.action_keys ?? [];
    }, [episodes]);

    const currentSpread = useMemo(() => {
        const vals: number[] = [];
        for (const r of rollouts) {
            if (!isVisible(r.id) || !r.episode || r.episode.actions.length === 0) {
                continue;
            }
            const fi = Math.max(0, Math.min(r.episode.actions.length - 1, Math.floor(timeS * r.episode.fps)));
            const v = r.episode.actions[fi]?.[selectedJointIdx];
            if (typeof v === 'number' && Number.isFinite(v)) {
                vals.push(v);
            }
        }
        return vals.length >= 2 ? Math.max(...vals) - Math.min(...vals) : null;
    }, [isVisible, rollouts, selectedJointIdx, timeS]);

    useEffect(() => {
        const cv = chartCanvasRef.current;
        if (!cv || jointKeys.length === 0) {
            return;
        }
        const ctx = cv.getContext('2d');
        if (!ctx) {
            return;
        }
        const W = cv.width;
        const H = cv.height;
        ctx.fillStyle = '#111318';
        ctx.fillRect(0, 0, W, H);

        let lo = Number.POSITIVE_INFINITY;
        let hi = Number.NEGATIVE_INFINITY;
        for (const r of rollouts) {
            if (!r.episode) {
                continue;
            }
            for (const row of r.episode.actions) {
                const v = row[selectedJointIdx];
                if (typeof v === 'number' && Number.isFinite(v)) {
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
            }
        }
        if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
            return;
        }
        const pad = Math.max(2, (hi - lo) * 0.12);
        lo -= pad;
        hi += pad;

        for (const r of rollouts) {
            if (!isVisible(r.id) || !r.episode || r.episode.actions.length === 0) {
                continue;
            }
            const isFoc = activeFocusId === r.id;
            const isDim = activeFocusId !== null && !isFoc;
            const fps = r.episode.fps || 30;
            ctx.beginPath();
            r.episode.actions.forEach((row, idx) => {
                const v = row[selectedJointIdx];
                if (typeof v !== 'number' || !Number.isFinite(v)) {
                    return;
                }
                const x = (idx / fps / maxDurationS) * W;
                const y = H - ((v - lo) / (hi - lo)) * (H - 8) - 4;
                if (idx === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            });
            ctx.strokeStyle = r.color;
            ctx.globalAlpha = isFoc ? 1.0 : isDim ? 0.22 : 0.78;
            ctx.lineWidth = isFoc ? 2.4 : 1.5;
            ctx.stroke();
        }
        ctx.globalAlpha = 1.0;

        const px = Math.min(W, Math.max(0, (timeS / maxDurationS) * W));
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(px, 0);
        ctx.lineTo(px, H);
        ctx.stroke();
    }, [activeFocusId, isVisible, jointKeys.length, maxDurationS, rollouts, selectedJointIdx, timeS]);

    // Main animation loop: smooth focus weight crossfade + multi-camera canvas compositing + shared clock
    useEffect(() => {
        if (typeof window === 'undefined' || rollouts.length === 0) {
            return;
        }
        if (!scratchRef.current) {
            scratchRef.current = document.createElement('canvas');
        }
        let rafId = 0;
        let lastTs = performance.now();
        let lastUiClockSync = 0;

        const tick = (now: number) => {
            rafId = window.requestAnimationFrame(tick);
            const dt = Math.max(0, Math.min(0.1, (now - lastTs) / 1000));
            lastTs = now;

            const st = stateRef.current;
            let curTime = st.timeS;
            if (st.isPlaying) {
                curTime += dt * st.speed;
                if (curTime >= st.maxDurationS) {
                    curTime = 0;
                    syncVideos(0, true, st.speed, true);
                }
                st.timeS = curTime;
                if (now - lastUiClockSync > 33) {
                    lastUiClockSync = now;
                    setTimeS(curTime);
                }
            }

            syncVideos(curTime, st.isPlaying, st.speed, false);

            // Smooth focus weights (snappy ~70ms crossfade across all cameras!)
            const visibleIds = rollouts.filter((r) => isVisible(r.id)).map((r) => r.id);
            const targets = computeTargetWeights(visibleIds, st.focusId, st.focusMode);
            const k = Math.min(1, dt * 14);
            let weightsChanged = false;
            for (const r of rollouts) {
                const prev = weightsRef.current[r.id] ?? targets[r.id] ?? 0;
                const tgt = targets[r.id] ?? 0;
                const next = prev + (tgt - prev) * k;
                if (Math.abs(next - prev) > 0.005) {
                    weightsChanged = true;
                }
                weightsRef.current[r.id] = next;
            }
            if (weightsChanged || now - lastUiClockSync > 120) {
                setLiveWeights({ ...weightsRef.current });
            }

            // Composite each camera canvas
            const scratch = scratchRef.current;
            if (!scratch) {
                return;
            }
            for (const camKey of camKeys) {
                const cv = canvasRefs.current[camKey];
                if (!cv) {
                    continue;
                }
                const ctx = cv.getContext('2d');
                if (!ctx) {
                    continue;
                }
                const activeCameraRollouts: GhostCameraRollout[] = rollouts
                    .filter((r) => isVisible(r.id))
                    .map((r) => {
                        const ev = r.episode?.videos[camKey];
                        return {
                            id: r.id,
                            shortName: r.shortName,
                            resultLabel: r.resultLabel,
                            color: r.color,
                            video: videoRefs.current[r.id]?.[camKey] ?? null,
                            startS: ev?.start ?? 0,
                            endS: ev?.end ?? r.durationS,
                        };
                    });

                if (!frameCacheRef.current[camKey]) {
                    frameCacheRef.current[camKey] = {};
                }
                renderGhostCameraCanvas({
                    ctx,
                    width: cv.width,
                    height: cv.height,
                    rollouts: activeCameraRollouts,
                    focusId: st.focusId,
                    weights: weightsRef.current,
                    blendMode: st.blendMode,
                    focusMode: st.focusMode,
                    ghostAlpha: st.ghostAlpha,
                    tintStrength: st.tintStrength,
                    wipePos: st.wipePos,
                    staticBg: camKey === primaryCam ? staticBgRef.current : null,
                    scratchA: scratch,
                    frameCache: frameCacheRef.current[camKey],
                });
            }
        };

        rafId = window.requestAnimationFrame(tick);
        return () => window.cancelAnimationFrame(rafId);
    }, [camKeys, isVisible, primaryCam, rollouts, syncVideos]);

    // Pause all hidden videos on unmount
    useEffect(() => {
        const refs = videoRefs.current;
        return () => {
            Object.values(refs).forEach((cams) => {
                Object.values(cams).forEach((v) => v?.pause());
            });
        };
    }, []);

    // Spacebar toggles play/pause while dialog is open
    useEffect(() => {
        const onKey = (event: KeyboardEvent) => {
            if (
                event.code === 'Space' &&
                !(event.target instanceof HTMLInputElement) &&
                !(event.target instanceof HTMLSelectElement) &&
                !(event.target instanceof HTMLButtonElement)
            ) {
                event.preventDefault();
                setIsPlaying((prev) => !prev);
            }
        };
        window.addEventListener('keydown', onKey);
        return () => window.removeEventListener('keydown', onKey);
    }, []);

    const handleScrub = (nextS: number) => {
        setTimeS(nextS);
        stateRef.current.timeS = nextS;
        syncVideos(nextS, isPlaying, speed, true);
    };

    const handleTogglePin = (id: string) => {
        setPinnedId((prev) => (prev === id ? null : id));
    };

    const handleCameraPointerMove = (camKey: string, width: number, height: number) => (
        event: ReactPointerEvent<HTMLDivElement>
    ) => {
        const rect = event.currentTarget.getBoundingClientRect();
        const nx = Math.min(0.999, Math.max(0, (event.clientX - rect.left) / rect.width));
        const ny = Math.min(0.999, Math.max(0, (event.clientY - rect.top) / rect.height));
        if (camKey === primaryCam && blendMode === 'wipe' && event.buttons === 1) {
            setWipePos(Math.min(0.95, Math.max(0.05, nx)));
            return;
        }
        const visibleIds = rollouts.filter((r) => isVisible(r.id)).map((r) => r.id);
        const hit = pickRolloutAtCameraPixel({
            visibleIds,
            pinnedId,
            blendMode,
            wipePos,
            frameCache: frameCacheRef.current[camKey],
            width,
            height,
            nx,
            ny,
        });
        if (hit !== hoveredId) {
            setHoveredId(hit);
        }
    };

    const robotTracks: GhostRobotTrack[] = useMemo(
        () =>
            rollouts.map((r) => ({
                id: r.id,
                color: r.color,
                visible: isVisible(r.id),
                episode: r.episode,
            })),
        [isVisible, rollouts]
    );

    const focusedRollout = activeFocusId ? rollouts.find((r) => r.id === activeFocusId) ?? null : null;

    const renderWeightHud = () => {
        const visible = rollouts.filter((r) => isVisible(r.id));
        if (visible.length === 0) {
            return null;
        }
        return (
            <div className={classes.camWeights}>
                {visible.map((r) => {
                    const isFoc = activeFocusId === r.id;
                    const pct = Math.round((liveWeights[r.id] ?? 1 / visible.length) * 100);
                    const text = activeFocusId ? (isFoc ? 'FG' : `${pct}%`) : `${pct}%`;
                    return (
                        <span
                            key={r.id}
                            className={classes.cwItem}
                            style={{ opacity: activeFocusId && !isFoc ? 0.55 : 1, fontWeight: isFoc ? 700 : 500 }}
                        >
                            <i className={classes.cwDot} style={{ background: r.color }} />
                            {text}
                        </span>
                    );
                })}
            </div>
        );
    };

    return (
        <Dialog size='L' UNSAFE_style={{ width: 'min(94vw, 1380px)', maxWidth: 'none' }}>
            <Heading>{`Compare on Scene ${sceneIndex + 1} · ${scene.name}`}</Heading>
            <Divider />
            <Content>
                <div className={classes.dialogRoot} data-testid='scene-ghost-replay'>
                    <div className={classes.topbar}>
                        <div className={classes.topLeft}>
                            <span className={classes.badge}>Ghost Replay</span>
                            <span className={classes.subtitle}>
                                {`${rollouts.length} recorded rollouts synced from start pose · ` +
                                    'hover or click a model to put it in foreground'}
                            </span>
                        </div>
                        <div className={classes.seg} role='group' aria-label='Camera overlay mode'>
                            {(['diff', 'ghost', 'wipe', 'grid'] as CameraBlendMode[]).map((m) => (
                                <button
                                    key={m}
                                    type='button'
                                    className={classes.segBtn}
                                    aria-pressed={blendMode === m}
                                    onClick={() => setBlendMode(m)}
                                >
                                    {BLEND_LABELS[m]}
                                </button>
                            ))}
                        </div>
                    </div>

                    {isLoadingEpisodes ? (
                        <div className={classes.empty3d} style={{ flex: 1 }}>
                            <Loading mode='inline' />
                        </div>
                    ) : (
                        <div className={clsx(classes.main, !robot && classes.mainNoRobot)}>
                            {robot && (
                                <section className={classes.panel}>
                                    <div className={classes.panelHead}>
                                        <span>3D Multi-Ghost Replay</span>
                                        <span className={classes.panelHint}>Hover ghost or card · Click to pin</span>
                                    </div>
                                    <div className={classes.vpWrap}>
                                        <div
                                            className={classes.hoverPill}
                                            style={{ borderColor: focusedRollout?.color ?? 'rgba(255,255,255,0.14)' }}
                                        >
                                            {focusedRollout ? (
                                                <>
                                                    <span
                                                        className={classes.cwDot}
                                                        style={{ background: focusedRollout.color }}
                                                    />
                                                    <strong>{focusedRollout.name}</strong>
                                                    <span style={{ opacity: 0.72 }}>
                                                        {`${focusedRollout.resultLabel} · ${
                                                            pinnedId === focusedRollout.id
                                                                ? 'Pinned (click to unpin)'
                                                                : 'Hovering'
                                                        }`}
                                                    </span>
                                                </>
                                            ) : (
                                                <span>Hover any ghost arm, camera ghost, or card to spotlight</span>
                                            )}
                                        </div>
                                        <MultiGhostRobotViewer
                                            robot={robot}
                                            tracks={robotTracks}
                                            timeS={timeS}
                                            focusId={activeFocusId}
                                            ghostAlpha={ghostAlpha}
                                            onHover={setHoveredId}
                                            onTogglePin={handleTogglePin}
                                        />
                                    </div>
                                </section>
                            )}

                            <section className={classes.panel}>
                                <div className={classes.panelHead}>
                                    <span>Synchronized Camera Overlay</span>
                                    <span className={classes.panelHint}>Selected in FG · others as faint ghosts</span>
                                </div>
                                <div className={classes.camsBody}>
                                    {primaryCam ? (
                                        <>
                                            <div
                                                className={classes.camBox}
                                                onPointerMove={handleCameraPointerMove(
                                                    primaryCam,
                                                    MAIN_CAM_W,
                                                    MAIN_CAM_H
                                                )}
                                                onPointerLeave={() => setHoveredId(null)}
                                                onClick={() => hoveredId && handleTogglePin(hoveredId)}
                                            >
                                                <canvas
                                                    ref={(el) => {
                                                        canvasRefs.current[primaryCam] = el;
                                                    }}
                                                    width={MAIN_CAM_W}
                                                    height={MAIN_CAM_H}
                                                    className={classes.camCanvas}
                                                />
                                                {blendMode === 'wipe' && (
                                                    <div
                                                        className={classes.wipeHandle}
                                                        style={{ left: `${wipePos * 100}%` }}
                                                    />
                                                )}
                                                <span className={classes.camTag}>{cameraLabel(primaryCam)}</span>
                                                <span className={classes.camModeTag}>{BLEND_LABELS[blendMode]}</span>
                                                {renderWeightHud()}
                                            </div>
                                            {secondaryCams.length > 0 && (
                                                <div className={classes.subCamsGrid}>
                                                    {secondaryCams.map((camKey) => (
                                                        <div
                                                            key={camKey}
                                                            className={classes.camBox}
                                                            onPointerMove={handleCameraPointerMove(
                                                                camKey,
                                                                SUB_CAM_W,
                                                                SUB_CAM_H
                                                            )}
                                                            onPointerLeave={() => setHoveredId(null)}
                                                            onClick={() => hoveredId && handleTogglePin(hoveredId)}
                                                        >
                                                            <canvas
                                                                ref={(el) => {
                                                                    canvasRefs.current[camKey] = el;
                                                                }}
                                                                width={SUB_CAM_W}
                                                                height={SUB_CAM_H}
                                                                className={classes.camCanvas}
                                                            />
                                                            <span className={classes.camTag}>
                                                                {cameraLabel(camKey)}
                                                            </span>
                                                            {renderWeightHud()}
                                                        </div>
                                                    ))}
                                                </div>
                                            )}
                                        </>
                                    ) : (
                                        <div className={classes.empty3d}>
                                            No camera recordings available for this scene
                                        </div>
                                    )}
                                </div>
                            </section>

                            <section className={classes.panel}>
                                <div className={classes.panelHead}>
                                    <span>Rollouts on this Scene</span>
                                    <span className={classes.panelHint}>
                                        {pinnedId ? 'Pinned' : hoveredId ? 'Spotlight' : 'All equal'}
                                    </span>
                                </div>
                                <div className={classes.sideBody}>
                                    {rollouts.map((r) => {
                                        const visible = isVisible(r.id);
                                        const isFoc = activeFocusId === r.id && visible;
                                        const isDim = activeFocusId !== null && activeFocusId !== r.id && visible;
                                        const pct = Math.min(100, (timeS / Math.max(0.1, r.durationS)) * 100);
                                        return (
                                            <div
                                                key={r.id}
                                                role='button'
                                                tabIndex={0}
                                                className={clsx(
                                                    classes.modelCard,
                                                    isFoc && classes.modelCardFocused,
                                                    isDim && classes.modelCardDimmed,
                                                    !visible && classes.modelCardHidden
                                                )}
                                                style={{ '--mc': r.color } as CSSProperties}
                                                onMouseEnter={() => setHoveredId(r.id)}
                                                onMouseLeave={() =>
                                                    setHoveredId((prev) => (prev === r.id ? null : prev))
                                                }
                                                onClick={() => handleTogglePin(r.id)}
                                                onKeyDown={(event) => {
                                                    if (event.key === 'Enter' || event.key === ' ') {
                                                        event.preventDefault();
                                                        handleTogglePin(r.id);
                                                    }
                                                }}
                                            >
                                                <div className={classes.mcTop}>
                                                    <span className={classes.mcDot} />
                                                    <span className={classes.mcName} title={r.name}>
                                                        {r.name}
                                                    </span>
                                                    <button
                                                        type='button'
                                                        className={classes.mcEye}
                                                        onClick={(event) => {
                                                            event.stopPropagation();
                                                            setVisibleMap((prev) => ({
                                                                ...prev,
                                                                [r.id]: prev[r.id] === false,
                                                            }));
                                                            if (visible && pinnedId === r.id) {
                                                                setPinnedId(null);
                                                            }
                                                        }}
                                                    >
                                                        {visible ? 'Hide' : 'Show'}
                                                    </button>
                                                </div>
                                                <div className={classes.mcMeta}>
                                                    <span
                                                        className={clsx(
                                                            classes.resPill,
                                                            r.trial.status === 'scored'
                                                                ? r.trial.result === 'success'
                                                                    ? classes.resOk
                                                                    : classes.resFail
                                                                : classes.resOther
                                                        )}
                                                    >
                                                        {`${r.resultLabel} · ${formatDuration(r.durationS)}`}
                                                    </span>
                                                    {r.trial.vibe_score != null && (
                                                        <span className={classes.lblPill}>
                                                            {`Vibe ${r.trial.vibe_score}/5`}
                                                        </span>
                                                    )}
                                                    {r.labels.map((l) => (
                                                        <span key={l.id} className={classes.lblPill}>
                                                            {l.name}
                                                        </span>
                                                    ))}
                                                </div>
                                                <div className={classes.mcProgress}>
                                                    <i style={{ width: `${pct}%` }} />
                                                </div>
                                            </div>
                                        );
                                    })}

                                    <div className={classes.ctrlCard}>
                                        <span className={classes.ctrlTitle}>Overlay tuning</span>
                                        <label className={classes.ctrlRow}>
                                            <span>Highlight behavior</span>
                                            <select
                                                className={classes.ctrlSelect}
                                                aria-label='Highlight behavior'
                                                value={focusMode}
                                                onChange={(event) =>
                                                    setFocusMode(event.target.value as FocusCameraMode)
                                                }
                                            >
                                                <option value='solo'>FG + faint ghosts</option>
                                                <option value='strong'>FG + stronger ghosts</option>
                                                <option value='clean'>Solo 100% (hide others)</option>
                                            </select>
                                        </label>
                                        <label className={classes.ctrlRow}>
                                            <span>Ghost opacity</span>
                                            <input
                                                type='range'
                                                className={classes.ctrlRange}
                                                aria-label='Ghost opacity'
                                                min={10}
                                                max={85}
                                                value={Math.round(ghostAlpha * 100)}
                                                onChange={(event) => setGhostAlpha(Number(event.target.value) / 100)}
                                            />
                                        </label>
                                        <label className={classes.ctrlRow}>
                                            <span>Camera tint</span>
                                            <input
                                                type='range'
                                                className={classes.ctrlRange}
                                                aria-label='Camera tint'
                                                min={0}
                                                max={100}
                                                value={Math.round(tintStrength * 100)}
                                                onChange={(event) => setTintStrength(Number(event.target.value) / 100)}
                                            />
                                        </label>
                                        {blendMode === 'wipe' && (
                                            <label className={classes.ctrlRow}>
                                                <span>Split wipe</span>
                                                <input
                                                    type='range'
                                                    className={classes.ctrlRange}
                                                    aria-label='Split wipe'
                                                    min={5}
                                                    max={95}
                                                    value={Math.round(wipePos * 100)}
                                                    onChange={(event) => setWipePos(Number(event.target.value) / 100)}
                                                />
                                            </label>
                                        )}
                                    </div>

                                    {jointKeys.length > 0 && (
                                        <div className={classes.ctrlCard}>
                                            <div className={classes.ctrlRow}>
                                                <select
                                                    className={classes.ctrlSelect}
                                                    aria-label='Joint divergence channel'
                                                    value={selectedJointIdx}
                                                    onChange={(event) =>
                                                        setSelectedJointIdx(Number(event.target.value))
                                                    }
                                                >
                                                    {jointKeys.map((k, idx) => (
                                                        <option key={k} value={idx}>
                                                            {k.replace(/\.pos$/, '')}
                                                        </option>
                                                    ))}
                                                </select>
                                                <span>
                                                    {currentSpread !== null
                                                        ? `Spread: ${currentSpread.toFixed(1)}`
                                                        : 'Spread: —'}
                                                </span>
                                            </div>
                                            <canvas
                                                ref={chartCanvasRef}
                                                width={236}
                                                height={62}
                                                className={classes.chartCanvas}
                                            />
                                        </div>
                                    )}
                                </div>
                            </section>
                        </div>
                    )}

                    <div className={classes.transport}>
                        <Button
                            variant='secondary'
                            isQuiet
                            onPress={() => handleScrub(0)}
                            aria-label='Rewind to start'
                        >
                            ⏮
                        </Button>
                        <Button variant='accent' onPress={() => setIsPlaying((prev) => !prev)}>
                            {isPlaying ? '⏸ Pause' : '▶ Play'}
                        </Button>
                        <div className={classes.seg} role='group' aria-label='Playback speed'>
                            {[0.5, 1, 2].map((s) => (
                                <button
                                    key={s}
                                    type='button'
                                    className={classes.segBtn}
                                    aria-pressed={speed === s}
                                    onClick={() => setSpeed(s)}
                                >
                                    {`${s}x`}
                                </button>
                            ))}
                        </div>
                        <input
                            type='range'
                            className={classes.scrub}
                            aria-label='Replay timeline'
                            min={0}
                            max={maxDurationS}
                            step={0.05}
                            value={timeS}
                            onChange={(event) => handleScrub(Number(event.target.value))}
                        />
                        <span className={classes.clock}>{`${formatClock(timeS)} / ${formatClock(maxDurationS)}`}</span>
                    </div>

                    {/* Hidden synced video decoders kept inside viewport at tiny opacity for frame decode */}
                    <div className={classes.hiddenVideos} aria-hidden>
                        {rollouts.map((r) =>
                            camKeys.map((camKey) => {
                                const ev = r.episode?.videos[camKey];
                                if (!ev || !datasetId) {
                                    return null;
                                }
                                const url = fetchClient.PATH('/api/dataset/{dataset_id}/video/{video_path}', {
                                    params: { path: { dataset_id: datasetId, video_path: ev.path } },
                                });
                                return (
                                    <video
                                        key={`${r.id}:${camKey}`}
                                        ref={(el) => {
                                            if (!videoRefs.current[r.id]) {
                                                videoRefs.current[r.id] = {};
                                            }
                                            videoRefs.current[r.id][camKey] = el;
                                        }}
                                        src={url}
                                        muted
                                        playsInline
                                        preload='auto'
                                        crossOrigin='anonymous'
                                        onLoadedData={() => syncVideos(stateRef.current.timeS, isPlaying, speed, true)}
                                    />
                                );
                            })
                        )}
                    </div>
                </div>
            </Content>
            <ButtonGroup>
                {pinnedId && (
                    <Button variant='secondary' isQuiet onPress={() => setPinnedId(null)}>
                        Clear spotlight
                    </Button>
                )}
                <Button variant='secondary' onPress={close}>
                    Close
                </Button>
            </ButtonGroup>
        </Dialog>
    );
};
