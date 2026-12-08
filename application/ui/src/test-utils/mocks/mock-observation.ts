import {
    SchemaAlignment,
    SchemaAlignmentJoint,
    SchemaObservationMessage,
    SchemaSessionEnvironment,
    SchemaSessionJoint,
    SchemaSessionState,
} from '../../api/openapi-spec';

/** reBot B601: six arm joints and a gripper, all in degrees, in the driver's ``JOINT_ORDER``. */
export const REBOT_JOINTS: SchemaSessionJoint[] = [
    { name: 'shoulder_pan', unit: 'deg', role: 'arm' },
    { name: 'shoulder_lift', unit: 'deg', role: 'arm' },
    { name: 'elbow_flex', unit: 'deg', role: 'arm' },
    { name: 'wrist_flex', unit: 'deg', role: 'arm' },
    { name: 'wrist_yaw', unit: 'deg', role: 'arm' },
    { name: 'wrist_roll', unit: 'deg', role: 'arm' },
    { name: 'gripper', unit: 'deg', role: 'gripper' },
];

export const getMockedSessionEnvironment = (
    overrides: Partial<SchemaSessionEnvironment> = {}
): SchemaSessionEnvironment => ({
    environment_id: 'environment-1',
    name: 'reBot desk (real)',
    robot_id: 'robot-1',
    leader_id: 'leader-1',
    autopilot: false,
    joint_names: REBOT_JOINTS.map(({ name }) => name),
    joints: REBOT_JOINTS,
    cameras: [],
    ...overrides,
});

/** A session holding the arm (no control), with the environment loaded and nothing else. */
export const getMockedSessionState = (overrides: Partial<SchemaSessionState> = {}): SchemaSessionState => ({
    session_id: 'session-1',
    rerun_url: null,
    environment: getMockedSessionEnvironment(),
    control: null,
    dataset: null,
    model: null,
    autopilot_recording: null,
    takeover: null,
    departing: false,
    environment_generation: 0,
    ...overrides,
});

/**
 * An alignment from per-joint deltas (follower minus leader, degrees), sorted by size as the server sorts them.
 * ``move`` says which way to move the leader; ``within`` is the 3° takeover threshold.
 */
export const getMockedAlignment = (
    deltas: Record<string, number>,
    overrides: Partial<SchemaAlignment> = {},
    joints: SchemaSessionJoint[] = REBOT_JOINTS
): SchemaAlignment => {
    const listed: SchemaAlignmentJoint[] = joints
        .filter(({ name }) => name in deltas)
        .map(({ name, role }) => {
            const delta = deltas[name];
            return {
                name,
                role: role ?? 'arm',
                delta,
                move: Math.abs(delta) < 0.05 ? null : delta > 0 ? ('+' as const) : ('-' as const),
                within: Math.abs(delta) <= 3,
            };
        })
        .toSorted((a, b) => Math.abs(b.delta) - Math.abs(a.delta));
    const arm = listed.filter(({ role }) => role === 'arm');
    return {
        fresh: true,
        comparable: true,
        unit: 'deg',
        max_arm: arm.length ? Math.max(...arm.map(({ delta }) => Math.abs(delta))) : null,
        joints: listed,
        ...overrides,
    };
};

/** A reBot observation: seven channels for the follower and the leader, with fresh readings and their alignment. */
export const getMockedObservation = (
    overrides: Partial<SchemaObservationMessage> = {},
    deltas: Record<string, number> = {
        shoulder_lift: 14,
        shoulder_pan: -8,
        elbow_flex: 5,
        wrist_flex: 3,
        wrist_roll: 2,
    }
): SchemaObservationMessage => {
    const state = Object.fromEntries(REBOT_JOINTS.map(({ name }, index) => [name, index * 10]));
    const leader = Object.fromEntries(REBOT_JOINTS.map(({ name }, index) => [name, index * 10 - (deltas[name] ?? 0)]));
    return {
        type: 'observation',
        timestamp: 0,
        state,
        action: null,
        frames: [],
        state_age_s: 0.05,
        leader,
        leader_age_s: 0.05,
        alignment: getMockedAlignment({ wrist_yaw: 0, gripper: -20, ...deltas }),
        ...overrides,
    };
};
