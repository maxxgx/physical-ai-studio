import { useState } from 'react';

import { Button, ButtonGroup, Content, Dialog, Divider, Heading, useDialogContainer } from '@geti-ui/ui';

import { jointName, Jump } from './arm-card';

export const jumpText = (jump: Jump | null) =>
    jump
        ? `The arm jumps up to ${jump.degrees}° (${jointName(jump.joint).toLowerCase()})`
        : 'The arm jumps to the leader’s pose, however far';

interface TakeoverDialogProps {
    /** The jump as measured now; ``null`` when the leader and the arm can't be compared. */
    jump: Jump | null;
    /** Fresh follower and leader readings. */
    fresh: boolean;
    /** Which follower the readings are of: another one asks again. */
    followerKey: string;
    onTakeOver: () => void;
}

/**
 * Take over now?, confirmed only on what the operator saw: the number stays live, and a jump grown past the one
 * shown, a changed follower or a lost comparison asks again; stale readings refuse it.
 */
export const TakeoverDialog = ({ jump, fresh, followerKey, onTakeOver }: TakeoverDialogProps) => {
    const { dismiss } = useDialogContainer();
    const [shown, setShown] = useState({ jump, followerKey });
    const grew = shown.jump !== null && (jump === null || jump.degrees > shown.jump.degrees);
    const asksAgain = followerKey !== shown.followerKey || grew;
    return (
        <Dialog role='alertdialog' size='S'>
            <Heading>Take over now?</Heading>
            <Divider />
            <Content>{fresh ? jumpText(jump) : 'No fresh readings'}</Content>
            <ButtonGroup>
                <Button variant='secondary' onPress={dismiss}>
                    Cancel
                </Button>
                {asksAgain ? (
                    <Button variant='accent' isDisabled={!fresh} onPress={() => setShown({ jump, followerKey })}>
                        Check again
                    </Button>
                ) : (
                    <Button
                        variant='accent'
                        isDisabled={!fresh}
                        onPress={() => {
                            onTakeOver();
                            dismiss();
                        }}
                    >
                        Take over
                    </Button>
                )}
            </ButtonGroup>
        </Dialog>
    );
};
