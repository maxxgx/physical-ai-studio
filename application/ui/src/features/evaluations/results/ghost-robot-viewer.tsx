/* eslint-disable react/no-unknown-property */

import { Suspense, useEffect, useMemo, useRef } from 'react';

import { OrbitControls, PerspectiveCamera } from '@react-three/drei';
import { Canvas, ThreeEvent } from '@react-three/fiber';
import { ErrorBoundary } from 'react-error-boundary';
import * as THREE from 'three';
import { degToRad } from 'three/src/math/MathUtils.js';
import { URDFRobot } from 'urdf-loader';

import { SchemaEpisode } from '../../../api/openapi-spec';
import { useRobotCatalogDefinitionQuery } from '../../robots/robot-catalog.hooks';
import {
    mapJointToURDFJoint,
    RobotModelConfig,
    robotModelPath,
    RobotModelsProvider,
    useLoadModelQuery,
} from '../../robots/robot-models-context';
import { RobotViewerScene } from '../../robots/robot-viewer-scene';
import { applyGhostMaterial, cloneGhostRobot } from './ghost-replay-engine';

import classes from './scene-ghost-replay.module.css';

export interface GhostRobotTrack {
    id: string;
    color: string;
    visible: boolean;
    episode: SchemaEpisode | undefined;
}

interface GhostRobotMeshProps {
    sourceModel: URDFRobot;
    track: GhostRobotTrack;
    robot: RobotModelConfig;
    jointMap: Record<string, string[]>;
    timeS: number;
    focusId: string | null;
    ghostAlpha: number;
    onHover: (id: string | null) => void;
    onTogglePin: (id: string) => void;
}

const GhostRobotMesh = ({
    sourceModel,
    track,
    robot,
    jointMap,
    timeS,
    focusId,
    ghostAlpha,
    onHover,
    onTogglePin,
}: GhostRobotMeshProps) => {
    const cloned = useMemo(
        () => cloneGhostRobot(sourceModel, track.color, track.id),
        [sourceModel, track.color, track.id]
    );

    useEffect(() => {
        return () => {
            cloned.traverse((node) => {
                if ((node as THREE.Mesh).isMesh) {
                    const mat = (node as THREE.Mesh).material;
                    if (Array.isArray(mat)) {
                        mat.forEach((m) => m.dispose());
                    } else {
                        mat?.dispose();
                    }
                }
            });
        };
    }, [cloned]);

    useEffect(() => {
        const ep = track.episode;
        if (!ep || ep.actions.length === 0) {
            return;
        }
        const frameIdx = Math.max(0, Math.min(ep.actions.length - 1, Math.floor(timeS * ep.fps)));
        const values = ep.actions[frameIdx];
        if (!values) {
            return;
        }
        ep.action_keys.forEach((key, idx) => {
            const value = values[idx];
            if (typeof value === 'number' && Number.isFinite(value)) {
                mapJointToURDFJoint({ name: key, value }, cloned, jointMap, robot);
            }
        });
    }, [cloned, jointMap, robot, timeS, track.episode]);

    useEffect(() => {
        const isFoc = focusId === track.id;
        const isDim = focusId !== null && !isFoc;
        const opacity = isFoc ? 0.96 : isDim ? Math.max(0.08, ghostAlpha * 0.45) : Math.max(0.28, ghostAlpha + 0.16);
        const emissive = isFoc ? 0.24 : isDim ? 0.05 : 0.14;
        const renderOrder = isFoc ? 10 : isDim ? 1 : 4;
        applyGhostMaterial(cloned, track.color, opacity, emissive, renderOrder, track.id);
    }, [cloned, focusId, ghostAlpha, track.color, track.id]);

    if (!track.visible) {
        return null;
    }

    const handlePointerOver = (event: ThreeEvent<PointerEvent>) => {
        event.stopPropagation();
        onHover(track.id);
    };
    const handlePointerOut = (event: ThreeEvent<PointerEvent>) => {
        event.stopPropagation();
        onHover(null);
    };
    const handleClick = (event: ThreeEvent<MouseEvent>) => {
        event.stopPropagation();
        onTogglePin(track.id);
    };

    return (
        <group
            rotation={[-Math.PI / 2, 0, (-1 * Math.PI) / 4]}
            scale={[3, 3, 3]}
            onPointerOver={handlePointerOver}
            onPointerOut={handlePointerOut}
            onClick={handleClick}
        >
            <primitive object={cloned} />
        </group>
    );
};

interface InnerMultiGhostViewerProps {
    robot: RobotModelConfig;
    tracks: GhostRobotTrack[];
    timeS: number;
    focusId: string | null;
    ghostAlpha: number;
    onHover: (id: string | null) => void;
    onTogglePin: (id: string) => void;
}

const InnerMultiGhostViewer = ({
    robot,
    tracks,
    timeS,
    focusId,
    ghostAlpha,
    onHover,
    onTogglePin,
}: InnerMultiGhostViewerProps) => {
    const { data: definition } = useRobotCatalogDefinitionQuery(robot.type);
    const hasModel = robotModelPath(definition) !== null;
    const { data: sourceModel, isPending, error } = useLoadModelQuery(robot.type);
    const angle = degToRad(-45);
    const controlsRef = useRef<React.ComponentRef<typeof OrbitControls>>(null);

    if (!hasModel) {
        return <div className={classes.empty3d}>No 3D URDF model for {robot.type}</div>;
    }
    if (isPending) {
        return <div className={classes.empty3d}>Loading 3D robot model…</div>;
    }
    if (error || !sourceModel) {
        return <div className={classes.empty3d}>3D model unavailable</div>;
    }

    return (
        <Canvas shadows dpr={[1, 2]}>
            <RobotViewerScene />
            <PerspectiveCamera makeDefault position={[2.0, 1.05, 1.15]} />
            <OrbitControls ref={controlsRef} enableDamping dampingFactor={0.08} />
            <group position={[0, 0, 0]} rotation={[0, angle, 0]}>
                <Suspense fallback={null}>
                    {tracks.map((track) => (
                        <GhostRobotMesh
                            key={track.id}
                            sourceModel={sourceModel}
                            track={track}
                            robot={robot}
                            jointMap={definition.joint_map}
                            timeS={timeS}
                            focusId={focusId}
                            ghostAlpha={ghostAlpha}
                            onHover={onHover}
                            onTogglePin={onTogglePin}
                        />
                    ))}
                </Suspense>
            </group>
        </Canvas>
    );
};

export const MultiGhostRobotViewer = (props: InnerMultiGhostViewerProps) => (
    <ErrorBoundary fallback={<div className={classes.empty3d}>3D model unavailable</div>}>
        <RobotModelsProvider>
            <InnerMultiGhostViewer {...props} />
        </RobotModelsProvider>
    </ErrorBoundary>
);
