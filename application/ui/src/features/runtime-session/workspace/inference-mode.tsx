import { useState } from 'react';

import { Button, Flex, Text, toast } from '@geti-ui/ui';

import { SchemaHilControlConfig, SchemaModelControlConfig } from '../../../api/openapi-spec';
import { ERROR_TOAST, failureOf, useRuntimeSession } from '../runtime-session-provider';
import { useModelSettings } from './model-settings';

type Command = 'interrupt' | 'take_over' | 'resume';

/** What the human can do in each phase of a human-in-the-loop control. */
const PHASES: Record<SchemaHilControlConfig['phase'], { hint: string; actions: [Command, string][] }> = {
    inference: { hint: 'The model drives the follower.', actions: [['interrupt', 'Interrupt']] },
    interrupted: {
        hint: 'The follower holds and the leader moves to it. Then take over to record a correction.',
        actions: [
            ['take_over', 'Take over'],
            ['resume', 'Resume without recording'],
        ],
    },
    teleop: { hint: 'You drive the follower; the episode is recording.', actions: [['resume', 'Save and resume']] },
};

/**
 * Inference mode's side bar: the task, the action rate and how chunks are requested, then play / stop.
 * With ``humanInTheLoop`` the model runs until interrupted, and the human can take over and record.
 */
export const InferenceMode = ({ humanInTheLoop = false }: { humanInTheLoop?: boolean }) => {
    const { state, statuses, send } = useRuntimeSession();
    const control = state?.control;
    const isRunning = control?.type === (humanInTheLoop ? 'hil' : 'model');
    const settings = useModelSettings(isRunning);
    const [isPending, setIsPending] = useState(false);

    const canRun =
        state?.environment != null &&
        failureOf(statuses, 'environment') === null &&
        state.model != null &&
        failureOf(statuses, 'model') === null;

    const run = async (command: Parameters<typeof send>[0], failure: string) => {
        setIsPending(true);
        try {
            const ack = await send(command);
            if (!ack.ok) {
                toast.negative(ack.error?.message ?? failure, ERROR_TOAST);
            }
        } finally {
            setIsPending(false);
        }
    };

    const setControl = (next: SchemaModelControlConfig | SchemaHilControlConfig | null) =>
        void run({ command: 'set_control', control: next }, 'Could not run the model.');

    const play = () => {
        const model = settings.control();
        setControl(
            humanInTheLoop ? { type: 'hil', model, leader_align_s: 2, takeover_grace_s: 1, phase: 'inference' } : model
        );
    };

    const phase = control?.type === 'hil' ? PHASES[control.phase] : null;

    return (
        <Flex direction='column' gap='size-200'>
            {settings.fields}
            {isRunning && phase !== null && (
                <>
                    <Text>{phase.hint}</Text>
                    {phase.actions.map(([command, label]) => (
                        <Button
                            key={command}
                            isPending={isPending}
                            onPress={() => void run({ command }, `Could not ${label.toLowerCase()}.`)}
                        >
                            {label}
                        </Button>
                    ))}
                </>
            )}
            {isRunning ? (
                <Button variant='secondary' isPending={isPending} onPress={() => setControl(null)}>
                    Stop
                </Button>
            ) : (
                <Button isPending={isPending} isDisabled={!canRun || !settings.runnable} onPress={play}>
                    Play
                </Button>
            )}
        </Flex>
    );
};
