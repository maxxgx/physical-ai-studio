import { useState } from 'react';

import { Button, Flex, toast } from '@geti-ui/ui';

import { SchemaModelControlConfig } from '../../../api/openapi-spec';
import { ERROR_TOAST, failureOf, useRuntimeSession } from '../runtime-session-provider';
import { useModelSettings } from './model-settings';

/** Inference mode's side bar: the task, the action rate and how chunks are requested, then play / stop. */
export const InferenceMode = () => {
    const { state, statuses, send } = useRuntimeSession();
    const isRunning = state?.control?.type === 'model';
    const settings = useModelSettings(isRunning);
    const [isPending, setIsPending] = useState(false);

    const canRun =
        state?.environment != null &&
        failureOf(statuses, 'environment') === null &&
        state.model != null &&
        failureOf(statuses, 'model') === null;

    const setControl = async (control: SchemaModelControlConfig | null) => {
        setIsPending(true);
        try {
            const ack = await send({ command: 'set_control', control });
            if (!ack.ok) {
                toast.negative(ack.error?.message ?? 'Could not run the model.', ERROR_TOAST);
            }
        } finally {
            setIsPending(false);
        }
    };

    return (
        <Flex direction='column' gap='size-200'>
            {settings.fields}
            {isRunning ? (
                <Button variant='secondary' isPending={isPending} onPress={() => void setControl(null)}>
                    Stop
                </Button>
            ) : (
                <Button
                    isPending={isPending}
                    isDisabled={!canRun || !settings.runnable}
                    onPress={() => void setControl(settings.control())}
                >
                    Play
                </Button>
            )}
        </Flex>
    );
};
