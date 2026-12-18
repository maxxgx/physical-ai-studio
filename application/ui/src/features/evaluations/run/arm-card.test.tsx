import { describe, expect, it } from '@rstest/core';
import { act, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { SchemaSceneStart, SchemaSessionJoint, SchemaSessionState } from '../../../api/openapi-spec';
import {
    getMockedEvaluation,
    getMockedEvaluationTrial,
    getMockedScene,
} from '../../../test-utils/mocks/mock-evaluation';
import {
    getMockedAlignment,
    getMockedObservation,
    getMockedSessionEnvironment,
    getMockedSessionState,
    REBOT_JOINTS,
} from '../../../test-utils/mocks/mock-observation';
import { defaultAck, gate, renderRunPage } from '../../../test-utils/run-page-harness';
import { jointName } from './arm-card';
import { STUCK_AFTER_MS } from './use-leave';

/** The follower stands at 0, 10, 20, 30, 40, 50 (and the gripper at 60) in the mocked observation. */
const START: SchemaSceneStart = {
    joints: { shoulder_pan: 2, shoulder_lift: 16, elbow_flex: 21, wrist_flex: 30, wrist_yaw: 40, wrist_roll: 50 },
};

const evaluationWith = (start: SchemaSceneStart | null) =>
    getMockedEvaluation({
        models: [
            { model_id: 'model-a', backend: 'openvino', device: 'auto', variant: 'original', name: 'pi05 SPS (s26c)' },
        ],
        scenes: [getMockedScene({ id: 's1', name: 'Scene 1', photo: 'p1', start })],
        trials: [getMockedEvaluationTrial({ index: 0, model_id: 'model-a', scene_id: 's1' })],
    });

const realArm = (control: SchemaSessionState['control'] = null) =>
    getMockedSessionState({
        environment: getMockedSessionEnvironment({ name: 'reBot desk (real)', cameras: [] }),
        model: { model_id: 'model-a', name: 'a', backend: 'openvino', device: 'auto', variant: 'original', tasks: [] },
        control,
    });

/** Leader off the follower by these degrees (follower minus leader), the gripper far off too. */
const LEADER = {
    shoulder_lift: 14,
    shoulder_pan: -8,
    elbow_flex: 5,
    wrist_flex: 3,
    wrist_yaw: 1,
    wrist_roll: 2,
    gripper: -40,
};

const render = (
    start: SchemaSceneStart | null = START,
    control: SchemaSessionState['control'] = null,
    ackCommand?: Parameters<typeof renderRunPage>[0]['ackCommand']
) => {
    const view = renderRunPage({ evaluation: evaluationWith(start), state: realArm(control), ackCommand });
    const publish = (overrides = {}, deltas: Record<string, number> = LEADER) =>
        act(() => view.session.observations.publish(getMockedObservation(overrides, deltas)));
    return { ...view, publish };
};

const startButton = () => screen.findByRole('button', { name: /^(Move & start|Start) trial/ });
const expandLeader = async () => {
    const card = await screen.findByTestId('arm-card');
    const toggle = within(card).queryByRole('button', { name: /Manual control/ });
    if (toggle && toggle.getAttribute('aria-expanded') === 'false') {
        await userEvent.click(toggle);
    }
    return card;
};
const expandPose = async () => {
    const pose = await screen.findByTestId('pose-step');
    const toggle = within(pose).queryByRole('button', { name: /Start pose/ });
    if (toggle && toggle.getAttribute('aria-expanded') === 'false') {
        await userEvent.click(toggle);
    }
    return pose;
};

describe('Real arm between trials', () => {
    it('lists the six arm joints by name, largest first, and the gripper never drives the number', async () => {
        const view = render();
        view.publish();

        const card = await expandLeader();
        expect(within(card).getByText('Manual control (Leader)')).toBeInTheDocument();
        expect(within(card).getByTestId('arm-number')).toHaveTextContent('14°');
        const joints = within(card).getAllByRole('listitem');
        expect(joints.map((joint) => joint.querySelector('b')?.textContent)).toEqual([
            'Shoulder',
            'Base',
            'Elbow',
            'Wrist',
            'Wrist roll',
            'Wrist yaw',
        ]);
        expect(within(card).queryByText('Gripper')).not.toBeInTheDocument();
        expect(joints[0]).toHaveTextContent('↑');
        // The server takes over within 3° by itself, armed once for the trial.
        await waitFor(() =>
            expect(view.session.sent).toContainEqual({ command: 'take_over_when_aligned', within_deg: 3 })
        );
    });

    it('shows no number, no takeover and Reconnect when the readings are stale, and Start waits', async () => {
        const view = render();
        view.publish({ state_age_s: 2 });

        const card = await screen.findByTestId('arm-card');
        expect(within(card).getByText('No joint readings')).toBeInTheDocument();
        expect(within(card).getByTestId('arm-number')).toHaveTextContent('—');
        expect(screen.queryByRole('button', { name: /Take over with leader/ })).not.toBeInTheDocument();
        await userEvent.click(screen.getByRole('checkbox', { name: /Scene 1 matches photo/ }));
        expect(await startButton()).toBeDisabled();
        await userEvent.click(within(card).getByRole('button', { name: /Reconnect/ }));
        expect(view.session.sent).toContainEqual({ command: 'reload_environment' });

        // Fresh again, then nothing for a second: stale.
        view.publish();
        expect(await screen.findByText('Manual control (Leader)')).toBeInTheDocument();
        expect(await screen.findByText('No joint readings', {}, { timeout: 2500 })).toBeInTheDocument();
    });

    it('says Start pose · Not measured without a saved pose, while Manual control still shows', async () => {
        const view = render(null);
        view.publish();

        expect(await screen.findByText('Manual control (Leader)')).toBeInTheDocument();
        expect(screen.getByTestId('pose-step')).toHaveTextContent('Start pose · Not measured');
    });

    it('auto-resets arm on Start when off start pose, and allows skipping reset via Start from current pose', async () => {
        const view = render(START, { type: 'teleop', hz: 30, grace_s: 3 } as never);
        view.publish({}, {});

        const pose = await expandPose();
        expect(pose).toHaveTextContent('Auto-resets · 6° (Shoulder)');
        expect(within(pose).getByTestId('arm-number')).toHaveTextContent('6°');
        expect(screen.getAllByText(/Leader/).length).toBeGreaterThan(0);

        await userEvent.keyboard('r');
        expect(screen.getByRole('checkbox', { name: /Scene 1 matches photo/ })).toBeChecked();
        await waitFor(async () => expect(await startButton()).toBeEnabled());
        expect(screen.getByTestId('start-note')).toHaveTextContent('Moves arm to start pose (6°), then starts');

        // Start from current pose escape hatch starts directly without calling reset-scene.
        await userEvent.click(screen.getByRole('button', { name: /Start from current pose/ }));
        await waitFor(() => expect(view.requests.find(({ path }) => path === 'start 0')).toBeDefined());
        expect(view.requests.find(({ path }) => path === 'reset 0')).toBeUndefined();
        expect(view.requests.find(({ path }) => path === 'start 0')?.body).toEqual({
            session_id: 'session-1',
            attempt: 0,
            request_id: expect.stringMatching(/^[A-Za-z0-9_-]{8,48}$/),
            prepare_token: 'token-0',
        });
    });

    it('names the jump before Take over with leader, and Cancel (or Space on it) sends nothing', async () => {
        const view = render();
        view.publish();
        await expandLeader();
        await userEvent.click(await screen.findByRole('button', { name: 'Take over with leader…' }));

        const dialog = await screen.findByRole('alertdialog');
        expect(dialog).toHaveTextContent('The arm jumps up to 14° (shoulder)');
        within(dialog).getByRole('button', { name: 'Cancel' }).focus();
        await userEvent.keyboard(' ');
        await waitFor(() => expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument());
        expect(view.session.sent.some(({ command }) => command === 'set_control')).toBe(false);
        expect(view.requests.some(({ path }) => path.startsWith('start'))).toBe(false);

        await userEvent.click(screen.getByRole('button', { name: 'Take over with leader…' }));
        await userEvent.click(
            within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'Take over' })
        );
        expect(view.session.sent).toContainEqual({
            command: 'set_control',
            control: { type: 'teleop' },
            within_deg: 14,
            environment_generation: 0,
        });
    });

    it('keeps the jump live in Take over with leader…, and asks again when it grows past what was shown', async () => {
        const view = render();
        view.publish({}, { shoulder_lift: 4 });
        await expandLeader();
        await userEvent.click(await screen.findByRole('button', { name: 'Take over with leader…' }));
        const dialog = await screen.findByRole('alertdialog');
        expect(dialog).toHaveTextContent('The arm jumps up to 4° (shoulder)');

        // The leader moves while the operator reads: the number follows, and the old bound is not confirmed.
        view.publish({}, { shoulder_lift: 9 });
        await waitFor(() => expect(dialog).toHaveTextContent('The arm jumps up to 9° (shoulder)'));
        await userEvent.click(within(dialog).getByRole('button', { name: 'Check again' }));
        expect(view.session.sent.some(({ command }) => command === 'set_control')).toBe(false);

        await userEvent.click(within(dialog).getByRole('button', { name: 'Take over' }));
        // The bound the operator confirmed, and the robot it was confirmed on: the server enforces both.
        expect(view.session.sent).toContainEqual({
            command: 'set_control',
            control: { type: 'teleop' },
            within_deg: 9,
            environment_generation: 0,
        });
    });

    it('asks again with the new number when the server finds the jump past the bound (takeover_bound_exceeded)', async () => {
        let refusals = 0;
        const view = render(START, null, (command) =>
            command.command === 'set_control' && refusals++ === 0
                ? {
                      type: 'ack',
                      request_id: 'r',
                      ok: false,
                      error: { message: 'Past the bound', error_code: 'takeover_bound_exceeded' },
                  }
                : defaultAck(command)
        );
        view.publish({}, { shoulder_lift: 4 });
        await expandLeader();
        await userEvent.click(await screen.findByRole('button', { name: 'Take over with leader…' }));
        const dialog = await screen.findByRole('alertdialog');
        await userEvent.click(within(dialog).getByRole('button', { name: 'Take over' }));

        // The leader moved before the grant: the dialog stays, with the number now, and asks again.
        view.publish({}, { shoulder_lift: 7 });
        await userEvent.click(await within(dialog).findByRole('button', { name: 'Check again' }));
        expect(dialog).toHaveTextContent('The arm jumps up to 7° (shoulder)');
        expect(screen.queryByRole('alert')).toBeNull();
        await userEvent.click(within(dialog).getByRole('button', { name: 'Take over' }));
        await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull());
        expect(view.session.sent.filter(({ command }) => command === 'set_control').at(-1)).toMatchObject({
            within_deg: 7,
        });
    });

    it('sends the bound on screen at the click: opened at 25°, the leader at 4°, confirmed at 4°', async () => {
        const view = render();
        view.publish({}, { shoulder_lift: 25 });
        await expandLeader();
        await userEvent.click(await screen.findByRole('button', { name: 'Take over with leader…' }));
        const dialog = await screen.findByRole('alertdialog');
        expect(dialog).toHaveTextContent('The arm jumps up to 25° (shoulder)');

        view.publish({}, { shoulder_lift: 4 });
        await waitFor(() => expect(dialog).toHaveTextContent('The arm jumps up to 4° (shoulder)'));
        await userEvent.click(within(dialog).getByRole('button', { name: 'Take over' }));
        expect(view.session.sent.filter(({ command }) => command === 'set_control').at(-1)).toMatchObject({
            within_deg: 4,
        });
    });

    it('refuses Take over while the readings are stale, and asks again when the follower changes', async () => {
        const view = render();
        view.publish({}, { shoulder_lift: 4 });
        await expandLeader();
        await userEvent.click(await screen.findByRole('button', { name: 'Take over with leader…' }));
        const dialog = await screen.findByRole('alertdialog');

        view.publish({ state_age_s: 2 }, { shoulder_lift: 4 });
        await waitFor(() => expect(within(dialog).getByRole('button', { name: 'Take over' })).toBeDisabled());
        view.publish({}, { shoulder_lift: 4 });
        await waitFor(() => expect(within(dialog).getByRole('button', { name: 'Take over' })).toBeEnabled());

        act(() =>
            view.session.setState({
                ...realArm(),
                environment: getMockedSessionEnvironment({ cameras: [], robot_id: 'robot-2' }),
            })
        );
        await userEvent.click(await within(dialog).findByRole('button', { name: 'Check again' }));
        expect(view.session.sent.some(({ command }) => command === 'set_control')).toBe(false);
        expect(within(dialog).getByRole('button', { name: 'Take over' })).toBeEnabled();
    });

    it('starts a follower-only arm (no leader configured) on the follower reading alone, without takeover', async () => {
        const view = renderRunPage({
            evaluation: evaluationWith(START),
            state: {
                ...realArm(),
                environment: getMockedSessionEnvironment({ name: 'OpenArm (real)', cameras: [], leader_id: null }),
            },
        });
        view.session.observations.publish(getMockedObservation({ leader: null, leader_age_s: null, alignment: null }));

        const card = await screen.findByTestId('arm-card');
        expect(card).toHaveTextContent('No leader');
        expect(screen.queryByText('No joint readings')).not.toBeInTheDocument();
        expect(screen.queryByRole('button', { name: /Take over with leader/ })).not.toBeInTheDocument();
        await userEvent.click(screen.getByRole('checkbox', { name: /Scene 1 matches photo/ }));
        await waitFor(async () => expect(await startButton()).toBeEnabled());
        expect(view.session.sent.some(({ command }) => command === 'take_over_when_aligned')).toBe(false);
    });

    it('tells a configured leader that went stale apart from a stale follower, without blocking auto-reset or Start', async () => {
        const view = render();
        view.publish({ alignment: { ...getMockedObservation().alignment, fresh: false } as never });

        const card = await expandLeader();
        expect(card).toHaveTextContent('No reading');
        expect(within(card).getByRole('button', { name: /Reconnect/ })).toBeInTheDocument();
        await userEvent.click(screen.getByRole('checkbox', { name: /Scene 1 matches photo/ }));
        await waitFor(async () => expect(await startButton()).toBeEnabled());
    });

    it("reads the store's joint names (shoulder_pan.pos, …) by the names an operator knows", async () => {
        const pos = (name: string) => `${name}.pos`;
        const joints = REBOT_JOINTS.map((joint) => ({ ...joint, name: pos(joint.name) }));
        const deltas = Object.fromEntries(Object.entries(LEADER).map(([name, delta]) => [pos(name), delta]));
        const view = renderRunPage({
            evaluation: evaluationWith({
                joints: Object.fromEntries(
                    Object.entries(START.joints ?? {}).map(([name, value]) => [pos(name), value])
                ),
            }),
            state: getMockedSessionState({
                environment: getMockedSessionEnvironment({
                    cameras: [],
                    joints,
                    joint_names: joints.map(({ name }) => name),
                }),
                model: {
                    model_id: 'model-a',
                    name: 'a',
                    backend: 'openvino',
                    device: 'auto',
                    variant: 'original',
                    tasks: [],
                },
            }),
        });
        const observation = getMockedObservation({
            state: Object.fromEntries(joints.map(({ name }, index) => [name, index * 10])),
            alignment: getMockedAlignment(deltas, {}, joints),
        });
        act(() => view.session.observations.publish(observation));

        const card = await expandLeader();
        expect(
            within(card)
                .getAllByRole('listitem')
                .map((joint) => joint.querySelector('b')?.textContent)
        ).toEqual(['Shoulder', 'Base', 'Elbow', 'Wrist', 'Wrist roll', 'Wrist yaw']);
        expect(within(card).getAllByRole('listitem')[0]).toHaveTextContent('↑');
        expect(within(card).getByTestId('arm-number')).toHaveTextContent('14°');
    });

    it('names the OpenArm joints and groups a bimanual arm in Left and Right, each with its arrows', async () => {
        const OPENARM = [
            'shoulder_pitch',
            'shoulder_roll',
            'shoulder_yaw',
            'elbow',
            'wrist_yaw',
            'wrist_pitch',
            'wrist_roll',
        ];
        expect([...OPENARM, 'gripper'].map((name) => jointName(`${name}.pos`))).toEqual([
            'Shoulder pitch',
            'Shoulder roll',
            'Shoulder yaw',
            'Elbow',
            'Wrist yaw',
            'Wrist pitch',
            'Wrist roll',
            'Gripper',
        ]);
        const joints = ['left', 'right'].flatMap((side): SchemaSessionJoint[] => [
            ...OPENARM.map((name): SchemaSessionJoint => ({ name: `${side}_${name}.pos`, unit: 'deg', role: 'arm' })),
            { name: `${side}_gripper.pos`, unit: 'deg', role: 'gripper' },
        ]);
        const view = renderRunPage({
            evaluation: evaluationWith(null),
            state: getMockedSessionState({
                environment: getMockedSessionEnvironment({
                    name: 'OpenArm bimanual (real)',
                    cameras: [],
                    joints,
                    joint_names: joints.map(({ name }) => name),
                }),
                model: {
                    model_id: 'model-a',
                    name: 'a',
                    backend: 'openvino',
                    device: 'auto',
                    variant: 'original',
                    tasks: [],
                },
            }),
        });
        const deltas = {
            'left_shoulder_pitch.pos': 12,
            'right_elbow.pos': -9,
            'left_wrist_roll.pos': 5,
            'right_shoulder_yaw.pos': 4,
            'left_gripper.pos': -30,
        };
        act(() =>
            view.session.observations.publish(
                getMockedObservation({
                    state: Object.fromEntries(joints.map(({ name }, index) => [name, index])),
                    alignment: getMockedAlignment(deltas, {}, joints),
                })
            )
        );

        const card = await expandLeader();
        const read = (label: string) =>
            within(within(card).getByRole('list', { name: label }))
                .getAllByRole('listitem')
                .map((joint) => joint.textContent);
        expect(read('Left joints')).toEqual(['Shoulder pitch↑12°', 'Wrist roll↺5°']);
        expect(read('Right joints')).toEqual(['Elbow↓9°', 'Shoulder yaw↺4°']);
        expect(within(card).queryByText('Gripper')).not.toBeInTheDocument();
        expect(within(card).getByTestId('arm-number')).toHaveTextContent('12°');
        // The threshold sent never passes the server's 3° cap.
        await waitFor(() =>
            expect(view.session.sent.filter(({ command }) => command === 'take_over_when_aligned')).toEqual([
                { command: 'take_over_when_aligned', within_deg: 3 },
            ])
        );
    });

    it.each([
        ['no follower state', { state: null }, 'No joint readings'],
        ['no age for the reading', { state_age_s: null }, 'No joint readings'],
        ['a reading that is not a number', { state: { shoulder_pan: Number.NaN } }, 'No joint readings'],
    ])('blocks Start on a real arm with %s, and offers Reconnect', async (_, overrides, head) => {
        const view = render();
        view.publish(overrides);
        await userEvent.click(await screen.findByRole('checkbox', { name: /Scene 1 matches photo/ }));

        const card = await screen.findByTestId('arm-card');
        expect(within(card).getByText(head)).toBeInTheDocument();
        expect(within(card).getByRole('button', { name: /Reconnect/ })).toBeInTheDocument();
        expect(await startButton()).toBeDisabled();
    });

    it('automatically moves a real arm to start pose and starts trial on one Start click without leader takeover', async () => {
        const view = render();
        view.publish();

        const pose = await screen.findByTestId('pose-step');
        expect(pose).toHaveTextContent('Auto-resets · 6° (Shoulder)');
        await userEvent.click(screen.getByRole('checkbox', { name: /Scene 1 matches photo/ }));
        await waitFor(async () => expect(await startButton()).toBeEnabled());

        await userEvent.click(await startButton());

        await waitFor(() => expect(view.requests.find(({ path }) => path === 'reset 0')).toBeDefined());
        expect(view.requests.find(({ path }) => path === 'reset 0')?.body).toEqual({
            session_id: 'session-1',
            arm: true,
            objects: false,
        });
        await waitFor(() => expect(view.requests.find(({ path }) => path === 'start 0')).toBeDefined());
    });

    it.each([
        ['other joints on the leader', { comparable: false }],
        ['units that are not degrees', { unit: 'unknown' as const }],
    ])(
        "says it can't compare positions (%s), keeps Take over with leader…, and invents no jump",
        async (_, alignment) => {
            const view = render();
            view.publish({ alignment: { ...getMockedAlignment(LEADER), ...alignment } });

            const card = await expandLeader();
            expect(card).toHaveTextContent('Not comparable');
            expect(within(card).queryByTestId('arm-number')).not.toBeInTheDocument();
            expect(card).toHaveTextContent('Base · Shoulder · Elbow · Wrist · Wrist yaw · Wrist roll');
            await userEvent.click(within(card).getByRole('button', { name: 'Take over with leader…' }));
            const dialog = await screen.findByRole('alertdialog');
            expect(dialog).toHaveTextContent('The arm jumps to the leader’s pose, however far');
            expect(dialog).not.toHaveTextContent('°');
            await userEvent.click(within(dialog).getByRole('button', { name: 'Take over' }));
            // No measured jump, so no bound: only the robot it was confirmed on.
            expect(view.session.sent).toContainEqual({
                command: 'set_control',
                control: { type: 'teleop' },
                environment_generation: 0,
            });
            expect(view.session.sent.some(({ command }) => command === 'take_over_when_aligned')).toBe(false);
        }
    );
});

describe('Departing', () => {
    const TELEOP = { type: 'teleop', hz: 30, grace_s: 3 } as never;
    const gatedHold = () => {
        const receipt = gate();
        const ackCommand = async (command: Parameters<typeof defaultAck>[0]) =>
            command.command === 'release_and_hold' ? (await receipt.promise, defaultAck(command)) : defaultAck(command);
        return { receipt, ackCommand };
    };
    const armed = (view: ReturnType<typeof render>) =>
        view.session.sent.filter(({ command }) => command === 'take_over_when_aligned').length;

    it('never re-arms the takeover, nor offers Take over or Start, while Finish early holds the arm', async () => {
        const { receipt, ackCommand } = gatedHold();
        const view = render(START, TELEOP, ackCommand);
        view.publish({}, {});
        await userEvent.click(await screen.findByRole('checkbox', { name: /Scene 1 matches photo/ }));
        await waitFor(async () => expect(await startButton()).toBeEnabled());

        await userEvent.click(screen.getByRole('button', { name: 'More' }));
        await userEvent.click(await screen.findByRole('menuitem', { name: 'Finish early…' }));
        await userEvent.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: /Finish/ }));
        await waitFor(() => expect(view.session.sent).toContainEqual({ command: 'release_and_hold' }));

        // The hold unloads teleop and says so before its receipt: the page is still between trials, readings aligned.
        act(() => view.session.setState(realArm()));
        view.publish({}, { shoulder_lift: 1 });
        await new Promise((resolve) => setTimeout(resolve, 200));
        expect(armed(view)).toBe(0);
        expect(screen.queryByRole('button', { name: 'Take over now…' })).toBeNull();
        expect(await startButton()).toBeDisabled();

        await act(async () => receipt.release());
        await waitFor(() => expect(view.requests.some(({ path }) => path === 'patch evaluation')).toBe(true));
        expect(armed(view)).toBe(0);
    });

    it('disables Start while an at-rest leave waits for its hold', async () => {
        const { receipt, ackCommand } = gatedHold();
        const view = render(START, TELEOP, ackCommand);
        view.publish({}, {});
        await userEvent.click(await screen.findByRole('checkbox', { name: /Scene 1 matches photo/ }));
        await waitFor(async () => expect(await startButton()).toBeEnabled());

        await userEvent.click(screen.getByRole('button', { name: 'Back' }));
        await waitFor(() => expect(view.session.sent).toContainEqual({ command: 'release_and_hold' }));
        act(() => view.session.setState(realArm()));
        view.publish({}, { shoulder_lift: 1 });
        expect(await startButton()).toBeDisabled();
        await userEvent.keyboard(' ');
        expect(view.requests.some(({ path }) => path.startsWith('start'))).toBe(false);
        expect(armed(view)).toBe(0);
        await act(async () => receipt.release());
    });

    it('blocks Start and both takeovers while ownership is unknown, even on the replacement session', async () => {
        const { receipt, ackCommand } = gatedHold();
        const view = render(START, TELEOP, ackCommand);
        view.publish({}, {});
        await userEvent.click(await screen.findByRole('checkbox', { name: /Scene 1 matches photo/ }));
        await waitFor(async () => expect(await startButton()).toBeEnabled());

        // Socket A drops; the page reconnects as session B, the arm idle and the readings aligned.
        act(() => view.session.setState(null));
        act(() => view.session.setState({ ...realArm(), session_id: 'session-2' }));
        view.publish({}, { shoulder_lift: 1 });
        await new Promise((resolve) => setTimeout(resolve, 200));
        expect(screen.getAllByText('Arm state unknown').length).toBeGreaterThan(0);
        expect(armed(view)).toBe(0);
        expect(screen.queryByRole('button', { name: 'Take over now…' })).toBeNull();
        expect(await startButton()).toBeDisabled();

        // Back: A is ended, and B must still hold before the page goes.
        await userEvent.click(screen.getByRole('button', { name: 'Back' }));
        await userEvent.click(await screen.findByRole('button', { name: 'End session…' }));
        await userEvent.click(
            within(await screen.findByRole('alertdialog')).getByRole('button', { name: 'End session' })
        );
        await waitFor(() => expect(view.requests.map(({ path }) => path)).toContain('end session-1'));
        await waitFor(() => expect(view.session.sent).toContainEqual({ command: 'release_and_hold' }));
        expect(screen.getByTestId('location').textContent).toContain('/run');
        await act(async () => receipt.release());
        await waitFor(() => expect(screen.getByTestId('location').textContent).not.toContain('/run'));
        expect(armed(view)).toBe(0);
    });

    it('says Holding… while Finish early waits for its receipt, never Resume, and offers End after 5 s', async () => {
        const { receipt, ackCommand } = gatedHold();
        render(START, TELEOP, ackCommand);
        await userEvent.click(await screen.findByRole('button', { name: 'More' }));
        await userEvent.click(await screen.findByRole('menuitem', { name: 'Finish early…' }));
        await userEvent.click(within(await screen.findByRole('alertdialog')).getByRole('button', { name: /Finish/ }));

        expect(await screen.findByText('Holding…')).toBeInTheDocument();
        expect(screen.queryByText('Arm held for leaving')).toBeNull();
        expect(screen.queryByRole('button', { name: 'Resume' })).toBeNull();
        expect(
            await screen.findByRole('button', { name: 'End session…' }, { timeout: STUCK_AFTER_MS + 2000 })
        ).toBeInTheDocument();
        await act(async () => receipt.release());
    }, 15_000);
});
