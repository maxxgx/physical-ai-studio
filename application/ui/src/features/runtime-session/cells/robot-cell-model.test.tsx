// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it, rs } from '@rstest/core';
import { screen } from '@testing-library/react';
import { HttpResponse } from 'msw';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { render } from '../../../test-utils/render';
import { RobotCell } from './robot-cell';

const ROBOT_ID = 'robot-1';

rs.mock('../../robots/controller/robot-viewer', () => ({
    RobotViewer: () => <div>Robot model</div>,
    UnavailableRobotViewer: () => null,
}));

rs.mock('../runtime-session-provider', () => ({
    ERROR_TOAST: {},
    failureOf: () => null,
    savedEnvironmentDraft: () => null,
    useSessionJoints: () => [],
    useRuntimeSession: () => ({
        state: { environment: { environment_id: 'environment-1', robot_id: ROBOT_ID, leader_id: null, cameras: [] } },
        error: null,
        isLoading: false,
        statuses: { environment: { type: 'status', component: 'environment', state: 'running' } },
        send: rs.fn(),
        retry: rs.fn(),
    }),
}));

const mockRunningSimulation = () =>
    server.use(
        http.get('/api/robots/catalog', () =>
            HttpResponse.json([
                {
                    type: 'MuJoCo_reBotB601_Follower',
                    display_name: 'reBot (MuJoCo)',
                    role: 'follower',
                    urdf_path: '/api/robots/catalog/MuJoCo_reBotB601_Follower/model/robot.urdf',
                    package_map: {},
                    joint_map: {},
                    zero_calibration: null,
                    simulation: { scenes: [], default_scene: 'bucket_sort_desk', max_seed: null, labels: [] },
                },
            ])
        ),
        http.get(
            '/api/projects/{project_id}/robots/{robot_id}',
            () =>
                HttpResponse.json({
                    id: ROBOT_ID,
                    name: 'reBot sim',
                    type: 'MuJoCo_reBotB601_Follower',
                    payload: {},
                }) as never
        ),
        http.get('/api/projects/{project_id}/robots/{robot_id}/simulation', () =>
            HttpResponse.json({
                running: true,
                started_by: 'studio',
                owner_name: 'rebot',
                scene: 'bucket_sort_desk',
                viewer_proxy_url: '/api/projects/project-1/robots/robot-1/simulation/viewer/',
                cameras: [],
            } as never)
        ),
        http.get('/api/simulation', () => HttpResponse.json({ status: 'running', cameras: [] } as never))
    );

const renderCell = (preferModel: boolean) =>
    render(<RobotCell follower_id={ROBOT_ID} showTeleop={false} preferModel={preferModel} />, {
        route: '/projects/project-1/evaluate',
        path: '/projects/:project_id/evaluate',
    });

describe('RobotCell for a simulated follower', () => {
    it('shows Studio’s robot model under the simulation’s status bar when it prefers the model (Evaluate)', async () => {
        mockRunningSimulation();
        renderCell(true);

        expect(await screen.findByText('Robot model')).toBeInTheDocument();
        expect(screen.getByText('Running')).toBeInTheDocument();
        expect(screen.queryByTitle('reBot sim simulation viewer')).not.toBeInTheDocument();
        // A compact bar: stopping the simulation is not one click away from the run screen.
        expect(screen.queryByRole('button', { name: 'Stop simulation' })).not.toBeInTheDocument();
    });

    it('shows the simulation’s own viewer otherwise', async () => {
        mockRunningSimulation();
        renderCell(false);

        expect(await screen.findByTitle('reBot sim simulation viewer')).toBeInTheDocument();
        expect(screen.queryByText('Robot model')).not.toBeInTheDocument();
    });
});
