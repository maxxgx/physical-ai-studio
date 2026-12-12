import * as THREE from 'three';
import { URDFRobot } from 'urdf-loader';

export const SLOT_HEX_COLORS = ['#4f8ff7', '#b07cf2', '#ec6fb4', '#d9c441'] as const;

export const slotHexColor = (slot: number): string => SLOT_HEX_COLORS[Math.max(0, slot) % SLOT_HEX_COLORS.length];

export type CameraBlendMode = 'diff' | 'ghost' | 'wipe' | 'grid';
export type FocusCameraMode = 'solo' | 'clean' | 'strong';

export interface GhostCameraRollout {
    id: string;
    shortName: string;
    resultLabel: string;
    color: string;
    video: HTMLVideoElement | null;
    startS: number;
    endS: number;
}

export interface CameraCompositeParams {
    ctx: CanvasRenderingContext2D;
    width: number;
    height: number;
    rollouts: GhostCameraRollout[];
    focusId: string | null;
    weights: Record<string, number>;
    blendMode: CameraBlendMode;
    focusMode: FocusCameraMode;
    ghostAlpha: number;
    tintStrength: number;
    wipePos: number;
    staticBg: Uint8ClampedArray | null;
    scratchA: HTMLCanvasElement;
    frameCache?: Record<string, Uint8ClampedArray>;
}

export const hexToRgb = (hex: string): [number, number, number] => {
    const clean = hex.replace('#', '');
    const n = Number.parseInt(clean.length === 3 ? clean.replace(/(.)/g, '$1$1') : clean, 16);
    if (Number.isNaN(n)) {
        return [79, 143, 247];
    }
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
};

/** Compute target per-rollout camera weights (0..1) given visibility, focus id, and highlight behavior. */
export const computeTargetWeights = (
    visibleIds: string[],
    focusId: string | null,
    focusMode: FocusCameraMode
): Record<string, number> => {
    const out: Record<string, number> = {};
    if (visibleIds.length === 0) {
        return out;
    }
    if (!focusId || !visibleIds.includes(focusId)) {
        const eq = 1 / visibleIds.length;
        for (const id of visibleIds) {
            out[id] = eq;
        }
        return out;
    }
    const fgWeight = focusMode === 'clean' ? 1.0 : focusMode === 'solo' ? 0.78 : 0.64;
    const restCount = Math.max(1, visibleIds.length - 1);
    const otherWeight = visibleIds.length === 1 ? 0 : (1 - fgWeight) / restCount;
    for (const id of visibleIds) {
        out[id] = id === focusId ? fgWeight : otherWeight;
    }
    return out;
};

/**
 * Draw one synchronized camera canvas using Motion Diff (FG-over-faint-ghosts),
 * Ghost Tint, Split Wipe, or Side-by-Side.
 */
export const renderGhostCameraCanvas = ({
    ctx,
    width,
    height,
    rollouts,
    focusId,
    weights,
    blendMode,
    focusMode,
    ghostAlpha,
    tintStrength,
    wipePos,
    staticBg,
    scratchA,
    frameCache,
}: CameraCompositeParams): void => {
    ctx.fillStyle = '#0d0f13';
    ctx.fillRect(0, 0, width, height);
    if (rollouts.length === 0) {
        return;
    }

    if (blendMode === 'grid') {
        const cols = rollouts.length <= 2 ? rollouts.length : 2;
        const rows = Math.ceil(rollouts.length / cols);
        const tw = width / cols;
        const th = height / rows;
        rollouts.forEach((r, idx) => {
            const col = idx % cols;
            const row = Math.floor(idx / cols);
            const isFoc = focusId === r.id;
            const isDim = focusId !== null && !isFoc;
            ctx.save();
            ctx.globalAlpha = isDim ? (focusMode === 'clean' ? 0.18 : 0.36) : 1.0;
            if (r.video && r.video.readyState >= 2) {
                ctx.drawImage(r.video, col * tw, row * th, tw, th);
            }
            ctx.strokeStyle = isFoc ? r.color : 'rgba(255,255,255,0.18)';
            ctx.lineWidth = isFoc ? 3 : 1;
            ctx.strokeRect(col * tw + 1, row * th + 1, tw - 2, th - 2);
            ctx.fillStyle = 'rgba(0,0,0,0.74)';
            ctx.fillRect(col * tw + 6, row * th + 6, Math.min(tw - 12, 134), 18);
            ctx.fillStyle = r.color;
            ctx.fillRect(col * tw + 10, row * th + 11, 8, 8);
            ctx.fillStyle = '#ffffff';
            ctx.font = 'bold 10px -apple-system, Inter, sans-serif';
            ctx.fillText(`${r.shortName} · ${r.resultLabel}`, col * tw + 22, row * th + 18);
            ctx.restore();
        });
        return;
    }

    if (blendMode === 'wipe' && rollouts.length >= 2) {
        const first = (focusId ? rollouts.find((r) => r.id === focusId) : null) ?? rollouts[0];
        const second = rollouts.find((r) => r.id !== first.id) ?? rollouts[1];
        const splitX = Math.round(width * wipePos);
        if (first.video && first.video.readyState >= 2) {
            ctx.save();
            ctx.beginPath();
            ctx.rect(0, 0, splitX, height);
            ctx.clip();
            ctx.drawImage(first.video, 0, 0, width, height);
            ctx.restore();
        }
        if (second.video && second.video.readyState >= 2) {
            ctx.save();
            ctx.beginPath();
            ctx.rect(splitX, 0, width - splitX, height);
            ctx.clip();
            ctx.drawImage(second.video, 0, 0, width, height);
            ctx.restore();
        }
        ctx.fillStyle = 'rgba(0,0,0,0.76)';
        ctx.fillRect(8, 8, 128, 20);
        ctx.fillStyle = first.color;
        ctx.fillRect(13, 14, 8, 8);
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 11px -apple-system, Inter, sans-serif';
        ctx.fillText(first.shortName, 26, 22);

        ctx.fillStyle = 'rgba(0,0,0,0.76)';
        ctx.fillRect(width - 136, 8, 128, 20);
        ctx.fillStyle = second.color;
        ctx.fillRect(width - 131, 14, 8, 8);
        ctx.fillStyle = '#ffffff';
        ctx.fillText(second.shortName, width - 118, 22);
        return;
    }

    scratchA.width = width;
    scratchA.height = height;
    const scratchCtx = scratchA.getContext('2d', { willReadFrequently: true });
    if (!scratchCtx) {
        return;
    }

    const bufs: { r: GhostCameraRollout; d: Uint8ClampedArray; w: number; rgb: [number, number, number] }[] = [];
    for (const r of rollouts) {
        if (!r.video || r.video.readyState < 2) {
            continue;
        }
        scratchCtx.drawImage(r.video, 0, 0, width, height);
        const d = new Uint8ClampedArray(scratchCtx.getImageData(0, 0, width, height).data);
        if (frameCache) {
            frameCache[r.id] = d;
        }
        bufs.push({ r, d, w: weights[r.id] ?? 1 / rollouts.length, rgb: hexToRgb(r.color) });
    }
    if (bufs.length === 0) {
        return;
    }

    const imgData = ctx.createImageData(width, height);
    const out = imgData.data;

    if (blendMode === 'diff' && bufs.length >= 2) {
        const baseEntry = (focusId ? bufs.find((b) => b.r.id === focusId) : null) ?? bufs[0];
        const bd = baseEntry.d;
        const bg = staticBg && staticBg.length === bd.length ? staticBg : null;
        const tintMix = 0.42 + tintStrength * 0.42;

        if (bg && focusId) {
            // Layer 1: Static reference scene
            out.set(bg);

            // Layer 2: Unfocused rollouts' moving objects as faint color-tinted ghosts BEHIND
            const ghostScale =
                focusMode === 'clean'
                    ? 0
                    : (focusMode === 'solo' ? 0.3 : 0.48) * (0.55 + ghostAlpha * 1.25);

            if (ghostScale > 0.01) {
                for (const other of bufs) {
                    if (other.r.id === baseEntry.r.id) {
                        continue;
                    }
                    const od = other.d;
                    const [cr, cg, cb] = other.rgb;
                    for (let p = 0; p < bd.length; p += 4) {
                        const dBg =
                            Math.abs(od[p] - bg[p]) + Math.abs(od[p + 1] - bg[p + 1]) + Math.abs(od[p + 2] - bg[p + 2]);
                        if (dBg > 28) {
                            const alpha = Math.min(1, (dBg - 28) / 55) * ghostScale;
                            const tr = od[p] * (1 - tintMix) + cr * tintMix;
                            const tg = od[p + 1] * (1 - tintMix) + cg * tintMix;
                            const tb = od[p + 2] * (1 - tintMix) + cb * tintMix;
                            out[p] = out[p] * (1 - alpha) + tr * alpha;
                            out[p + 1] = out[p + 1] * (1 - alpha) + tg * alpha;
                            out[p + 2] = out[p + 2] * (1 - alpha) + tb * alpha;
                        }
                    }
                }
            }

            // Layer 3: Selected rollout's foreground 100% crisp ON TOP
            for (let p = 0; p < bd.length; p += 4) {
                const dBase =
                    Math.abs(bd[p] - bg[p]) + Math.abs(bd[p + 1] - bg[p + 1]) + Math.abs(bd[p + 2] - bg[p + 2]);
                if (dBase > 24) {
                    const fgAlpha = Math.min(1, (dBase - 24) / 36);
                    out[p] = out[p] * (1 - fgAlpha) + bd[p] * fgAlpha;
                    out[p + 1] = out[p + 1] * (1 - fgAlpha) + bd[p + 1] * fgAlpha;
                    out[p + 2] = out[p + 2] * (1 - fgAlpha) + bd[p + 2] * fgAlpha;
                }
            }
        } else if (bg && !focusId) {
            out.set(bg);
            const eqAlpha = Math.min(0.75, 0.34 + ghostAlpha * 0.75);
            for (const b of bufs) {
                const od = b.d;
                const [cr, cg, cb] = b.rgb;
                for (let p = 0; p < bd.length; p += 4) {
                    const dBg =
                        Math.abs(od[p] - bg[p]) + Math.abs(od[p + 1] - bg[p + 1]) + Math.abs(od[p + 2] - bg[p + 2]);
                    if (dBg > 28) {
                        const alpha = Math.min(1, (dBg - 28) / 55) * eqAlpha;
                        const tr = od[p] * (1 - tintMix) + cr * tintMix;
                        const tg = od[p + 1] * (1 - tintMix) + cg * tintMix;
                        const tb = od[p + 2] * (1 - tintMix) + cb * tintMix;
                        out[p] = out[p] * (1 - alpha) + tr * alpha;
                        out[p + 1] = out[p + 1] * (1 - alpha) + tg * alpha;
                        out[p + 2] = out[p + 2] * (1 - alpha) + tb * alpha;
                    }
                }
            }
        } else {
            // Moving cameras (e.g. wrist) or cameras without static scene reference:
            // keep selected rollout crisp in foreground and paint subtle tinted diff ghosts of others
            out.set(bd);
            const ghostW = focusId
                ? focusMode === 'clean'
                    ? 0
                    : (focusMode === 'solo' ? 0.24 : 0.4) * (0.6 + ghostAlpha)
                : Math.min(0.65, 0.3 + ghostAlpha * 0.85);
            if (ghostW > 0.01) {
                for (const other of bufs) {
                    if (other.r.id === baseEntry.r.id) {
                        continue;
                    }
                    const od = other.d;
                    const [cr, cg, cb] = other.rgb;
                    for (let p = 0; p < bd.length; p += 4) {
                        const diff =
                            Math.abs(od[p] - bd[p]) +
                            Math.abs(od[p + 1] - bd[p + 1]) +
                            Math.abs(od[p + 2] - bd[p + 2]);
                        if (diff > 36) {
                            const k = Math.min(1, (diff - 36) / 75) * ghostW;
                            const tr = od[p] * (1 - tintMix) + cr * tintMix;
                            const tg = od[p + 1] * (1 - tintMix) + cg * tintMix;
                            const tb = od[p + 2] * (1 - tintMix) + cb * tintMix;
                            out[p] = out[p] * (1 - k) + tr * k;
                            out[p + 1] = out[p + 1] * (1 - k) + tg * k;
                            out[p + 2] = out[p + 2] * (1 - k) + tb * k;
                        }
                    }
                }
            }
        }
        ctx.putImageData(imgData, 0, 0);
    } else {
        // Weighted ghost blend (selected rollout stays natural/un-tinted; ghosts carry model color tint)
        const totalW = bufs.reduce((sum, b) => sum + b.w, 0) || 1;
        const tint = tintStrength * 0.42;
        for (let p = 0; p < out.length; p += 4) {
            let rSum = 0;
            let gSum = 0;
            let bSum = 0;
            for (const b of bufs) {
                const nw = b.w / totalW;
                if (nw < 0.004) {
                    continue;
                }
                const isFoc = focusId === b.r.id;
                const t = isFoc ? 0 : focusId ? tint * 0.85 : tint * 0.55;
                const rr = b.d[p] * (1 - t) + b.rgb[0] * t;
                const gg = b.d[p + 1] * (1 - t) + b.rgb[1] * t;
                const bb = b.d[p + 2] * (1 - t) + b.rgb[2] * t;
                rSum += rr * nw;
                gSum += gg * nw;
                bSum += bb * nw;
            }
            out[p] = rSum;
            out[p + 1] = gSum;
            out[p + 2] = bSum;
            out[p + 3] = 255;
        }
        ctx.putImageData(imgData, 0, 0);
    }

    if (focusId) {
        const fm = rollouts.find((r) => r.id === focusId);
        if (fm) {
            ctx.strokeStyle = fm.color;
            ctx.lineWidth = 3;
            ctx.strokeRect(1.5, 1.5, width - 3, height - 3);
            ctx.fillStyle = 'rgba(10, 12, 16, 0.84)';
            ctx.fillRect(8, 8, 162, 20);
            ctx.fillStyle = fm.color;
            ctx.fillRect(13, 14, 8, 8);
            ctx.fillStyle = '#ffffff';
            ctx.font = 'bold 11px -apple-system, Inter, sans-serif';
            const badgeTxt = focusMode === 'clean' ? `${fm.shortName} · Solo` : `${fm.shortName} · FG + ghosts`;
            ctx.fillText(badgeTxt, 26, 22);
        }
    }
};

/** Identify which rollout owns the distinct ghost pixel under (nx, ny) in a camera canvas. */
export const pickRolloutAtCameraPixel = ({
    visibleIds,
    pinnedId,
    blendMode,
    wipePos,
    frameCache,
    width,
    height,
    nx,
    ny,
}: {
    visibleIds: string[];
    pinnedId: string | null;
    blendMode: CameraBlendMode;
    wipePos: number;
    frameCache: Record<string, Uint8ClampedArray> | undefined;
    width: number;
    height: number;
    nx: number;
    ny: number;
}): string | null => {
    if (visibleIds.length === 0) {
        return null;
    }
    if (visibleIds.length === 1) {
        return visibleIds[0];
    }
    if (blendMode === 'grid') {
        const cols = visibleIds.length <= 2 ? visibleIds.length : 2;
        const rows = Math.ceil(visibleIds.length / cols);
        const idx = Math.floor(ny * rows) * cols + Math.floor(nx * cols);
        return visibleIds[idx] ?? null;
    }
    if (blendMode === 'wipe') {
        const first = (pinnedId && visibleIds.includes(pinnedId) ? pinnedId : null) ?? visibleIds[0];
        const second = visibleIds.find((id) => id !== first) ?? visibleIds[1];
        return nx < wipePos ? first : second;
    }
    if (!frameCache) {
        return null;
    }
    const available = visibleIds.filter((id) => frameCache[id]?.length === width * height * 4);
    if (available.length < 2) {
        return null;
    }
    const px = Math.max(2, Math.min(width - 3, Math.floor(nx * width)));
    const py = Math.max(2, Math.min(height - 3, Math.floor(ny * height)));

    const patchRgb = available.map((id) => {
        const d = frameCache[id];
        let sr = 0;
        let sg = 0;
        let sb = 0;
        let n = 0;
        for (let dy = -2; dy <= 2; dy += 1) {
            for (let dx = -2; dx <= 2; dx += 1) {
                const idx = ((py + dy) * width + (px + dx)) * 4;
                sr += d[idx];
                sg += d[idx + 1];
                sb += d[idx + 2];
                n += 1;
            }
        }
        return { id, r: sr / n, g: sg / n, b: sb / n };
    });

    let bestId: string | null = null;
    let bestScore = 0;
    for (let i = 0; i < patchRgb.length; i += 1) {
        let otherR = 0;
        let otherG = 0;
        let otherB = 0;
        for (let j = 0; j < patchRgb.length; j += 1) {
            if (i === j) {
                continue;
            }
            otherR += patchRgb[j].r;
            otherG += patchRgb[j].g;
            otherB += patchRgb[j].b;
        }
        const m = patchRgb.length - 1;
        otherR /= m;
        otherG /= m;
        otherB /= m;
        const score =
            Math.abs(patchRgb[i].r - otherR) + Math.abs(patchRgb[i].g - otherG) + Math.abs(patchRgb[i].b - otherB);
        if (score > bestScore) {
            bestScore = score;
            bestId = patchRgb[i].id;
        }
    }
    return bestScore > 36 ? bestId : null;
};

/** Apply color-coded translucent ghost styling to every mesh material of a cloned URDFRobot. */
export const applyGhostMaterial = (
    root: THREE.Object3D,
    colorHex: string,
    opacity: number,
    emissiveIntensity: number,
    renderOrder: number,
    modelId: string
): void => {
    const tint = new THREE.Color(colorHex);
    root.traverse((node) => {
        if (!(node as THREE.Mesh).isMesh) {
            return;
        }
        const mesh = node as THREE.Mesh;
        mesh.userData.ghostRolloutId = modelId;
        mesh.renderOrder = renderOrder;
        mesh.castShadow = opacity > 0.85;
        mesh.receiveShadow = opacity > 0.85;

        const existing = mesh.material;
        const mats = Array.isArray(existing) ? existing : [existing];
        for (const mat of mats) {
            if (
                mat instanceof THREE.MeshStandardMaterial ||
                mat instanceof THREE.MeshPhysicalMaterial ||
                mat instanceof THREE.MeshPhongMaterial
            ) {
                mat.color.copy(tint);
                mat.emissive.copy(tint);
                mat.emissiveIntensity = emissiveIntensity;
                mat.transparent = opacity < 0.99;
                mat.opacity = opacity;
                mat.depthWrite = opacity >= 0.85;
                mat.needsUpdate = true;
            }
        }
    });
};

/** Clone a loaded URDFRobot with independent materials so multiple models can pose and tint simultaneously. */
export const cloneGhostRobot = (source: URDFRobot, colorHex: string, modelId: string): URDFRobot => {
    const clone = source.clone(true) as URDFRobot;
    const tint = new THREE.Color(colorHex);
    clone.traverse((node) => {
        if (!(node as THREE.Mesh).isMesh) {
            return;
        }
        const mesh = node as THREE.Mesh;
        mesh.userData.ghostRolloutId = modelId;
        const mat = new THREE.MeshStandardMaterial({
            color: tint,
            emissive: tint,
            emissiveIntensity: 0.14,
            roughness: 0.42,
            metalness: 0.12,
            transparent: true,
            opacity: 0.52,
            depthWrite: false,
        });
        mesh.material = mat;
    });
    return clone;
};
