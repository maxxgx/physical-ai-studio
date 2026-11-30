// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { beforeEach, describe, expect, it, rs } from '@rstest/core';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { SchemaSessionState } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { render } from '../../../test-utils/render';
import { Statuses } from '../runtime-session-provider';
import { DaggerMode, daggerPhase, whyNoDagger } from './dagger-mode';

const send = rs.fn(async (_command: unknown) => ({ type: 'ack', request_id: '', ok: true }));
const MODEL_CONTROL = {
    type: 'model' as const,
    task: 'pick',
    hz: 30,
    grace_s: 3,
    execution: { mode: 'sync' as const, request_threshold: 0.5, max_guidance_weight: 5 },
};
const TELEOP = { type: 'teleop' as const, hz: 100, grace_s: 2 };
const session: { control: unknown; is_recording: boolean } = { control: null, is_recording: false };

const environment = {
    environment_id: 'environment-1',
    name: 'OpenArm',
    robot_id: 'robot-1',
    leader_id: 'vr-leader',
    autopilot: false,
    joint_names: [],
    cameras: [],
};
const dataset = {
    dataset_id: 'dataset-1',
    name: 'corrections',
    fps: 30,
    fps_fixed: true,
    is_recording: false,
    episodes_recorded: 3,
};
const model = { model_id: 'model-1', name: 'pi05', backend: 'openvino', device: 'GPU', rtc: false, tasks: [] };

rs.mock('../runtime-session-provider', () => ({
    ERROR_TOAST: {},
    failureOf: (statuses: Statuses, component: string) =>
        statuses[component]?.state === 'failed' ? (statuses[component].error ?? 'Failed') : null,
    useRuntimeSession: () => ({
        state: {
            session_id: 's',
            environment,
            model,
            control: session.control,
            dataset: { ...dataset, is_recording: session.is_recording },
        },
        statuses: {},
        send,
    }),
}));

beforeEach(() => {
    send.mockClear();
    session.control = null;
    session.is_recording = false;
    server.use(
        http.get('/api/settings', () => HttpResponse.json({ hotkeys: { bindings: {} } } as never)),
        http.get('/api/models/{model_id}', () => HttpResponse.json({ model: { dataset_id: 'dataset-1' } } as never)),
        http.get('/api/dataset/{dataset_id}', () => HttpResponse.json({ default_task: 'pick' } as never))
    );
});

const renderMode = async () => {
    render(<DaggerMode />, { route: '/projects/p/run', path: '/projects/:project_id/run' });
    // The task arrives with the model's dataset; the pedals wait for it.
    await waitFor(() => expect(screen.getByLabelText('Task')).toHaveValue('pick'));
};

const commands = () => send.mock.calls.map(([command]) => command);

describe('daggerPhase', () => {
    const state = (overrides: Partial<SchemaSessionState>): SchemaSessionState => ({
        session_id: 's',
        environment,
        dataset,
        control: null,
        ...overrides,
    });

    it('reads the rollout from the control and the open episode', () => {
        expect(daggerPhase(state({ control: MODEL_CONTROL }))).toBe('policy');
        expect(daggerPhase(state({ control: TELEOP, dataset: { ...dataset, is_recording: true } }))).toBe('correcting');
        expect(daggerPhase(state({ control: null }))).toBe('holding');
        expect(daggerPhase(state({ control: TELEOP }))).toBe('other');
        expect(daggerPhase(null)).toBe('holding');
    });
});

describe('whyNoDagger', () => {
    const ready = { session_id: 's', environment, dataset, model, control: null } as SchemaSessionState;

    it('needs a leader, a model and a dataset on a working environment', () => {
        expect(whyNoDagger(ready, {})).toBeNull();
        expect(whyNoDagger({ ...ready, environment: { ...environment, leader_id: null } }, {})).toMatch(/leader/);
        expect(whyNoDagger({ ...ready, model: null }, {})).toMatch(/model/);
        expect(whyNoDagger({ ...ready, dataset: null }, {})).toMatch(/dataset/);
        const failed: Statuses = { model: { type: 'status', component: 'model', state: 'failed', error: 'OOM' } };
        expect(whyNoDagger(ready, failed)).toMatch(/OOM/);
    });
});

describe('DaggerMode pedals', () => {
    it('A (up) runs the model again while holding', async () => {
        await renderMode();
        await userEvent.keyboard('{ArrowUp}');

        await waitFor(() => expect(commands()).toHaveLength(1));
        expect(commands()[0]).toMatchObject({ command: 'set_control', control: { type: 'model', task: 'pick' } });
    });

    it('A (up) takes over from the model: the leader drives first, then the episode starts', async () => {
        session.control = MODEL_CONTROL;
        await renderMode();
        await userEvent.keyboard('{ArrowUp}');

        await waitFor(() => expect(commands()).toHaveLength(2));
        expect(commands()).toEqual([
            { command: 'set_control', control: TELEOP },
            { command: 'start_episode', task: 'pick' },
        ]);
    });

    it('B (right) saves the correction before holding, so the switch cannot discard it', async () => {
        session.control = TELEOP;
        session.is_recording = true;
        await renderMode();
        await userEvent.keyboard('{ArrowRight}');

        await waitFor(() => expect(commands()).toHaveLength(2));
        expect(commands()).toEqual([{ command: 'save_episode' }, { command: 'set_control', control: null }]);
        expect(await screen.findByText(/Corrections accepted here: 1/)).toBeInTheDocument();
    });

    it('C (left) discards a correction, or stops the model, and holds', async () => {
        session.control = TELEOP;
        session.is_recording = true;
        const { unmount } = render(<DaggerMode />, { route: '/projects/p/run', path: '/projects/:project_id/run' });
        await waitFor(() => expect(screen.getByLabelText('Task')).toHaveValue('pick'));
        await userEvent.keyboard('{ArrowLeft}');
        await waitFor(() => expect(commands()).toHaveLength(2));
        expect(commands()).toEqual([{ command: 'discard_episode' }, { command: 'set_control', control: null }]);
        unmount();

        send.mockClear();
        session.control = MODEL_CONTROL;
        session.is_recording = false;
        await renderMode();
        await userEvent.keyboard('{ArrowLeft}');
        await waitFor(() => expect(commands()).toHaveLength(1));
        expect(commands()[0]).toEqual({ command: 'set_control', control: null });
    });

    it('shows who drives on the page edge and its label', async () => {
        session.control = MODEL_CONTROL;
        await renderMode();
        expect(screen.getByTestId('dagger-state-chip')).toHaveTextContent(/the model drives/);
    });

    it('ignores B (right) while the model drives: there is no correction to accept', async () => {
        session.control = MODEL_CONTROL;
        await renderMode();
        await userEvent.keyboard('{ArrowRight}');

        await new Promise((resolve) => setTimeout(resolve, 50));
        expect(send).not.toHaveBeenCalled();
    });

    it('takes the pedal before a focused slider, so it never moves a setting', async () => {
        await renderMode();
        const slider = screen.getAllByRole('slider')[0];
        const before = slider.getAttribute('aria-valuenow');
        slider.focus();
        await userEvent.keyboard('{ArrowUp}');

        await waitFor(() => expect(commands()).toHaveLength(1));
        expect(commands()[0]).toMatchObject({ command: 'set_control', control: { type: 'model' } });
        expect(slider.getAttribute('aria-valuenow')).toBe(before);
    });
});
