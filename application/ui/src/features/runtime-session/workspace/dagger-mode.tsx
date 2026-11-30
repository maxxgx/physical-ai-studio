import { useEffect, useRef, useState } from 'react';

import { Flex, Heading, Keyboard, Text, toast, View } from '@geti-ui/ui';
import { createPortal } from 'react-dom';

import { $api } from '../../../api/client';
import { SchemaSessionState } from '../../../api/openapi-spec';
import { formatKeyCombo, getEffectiveBindings, keyboardEventToCombo } from '../../hotkeys/key-combo';
import { TELEOP_CONTROL } from '../cells/robot-cell';
import { ERROR_TOAST, failureOf, Statuses, useRuntimeSession } from '../runtime-session-provider';
import { useModelSettings } from './model-settings';

/**
 * Where a DAgger rollout is, read from the session alone, so a reload of the page or a command
 * sent from elsewhere never leaves the pedals out of step:
 * - ``policy``: the model drives, nothing is recorded;
 * - ``correcting``: the operator drives with the leader and the episode records the correction;
 * - ``holding``: the follower holds (after an accept, a discard or a stop) while the scene is reset;
 * - ``other``: something else drives (teleop without an episode, say); pedal A takes over from it too.
 */
export type DaggerPhase = 'policy' | 'correcting' | 'holding' | 'other';

export const daggerPhase = (state: SchemaSessionState | null | undefined): DaggerPhase => {
    const control = state?.control?.type ?? null;
    if (control === 'model') {
        return 'policy';
    }
    if (state?.dataset?.is_recording === true) {
        return 'correcting';
    }
    return control === null ? 'holding' : 'other';
};

/** Why a DAgger rollout cannot run now, or ``null`` when it can. */
export const whyNoDagger = (state: SchemaSessionState | null | undefined, statuses: Statuses): string | null => {
    if (state?.environment == null) {
        return 'Load an environment with the leader you correct with.';
    }
    if (state.environment.leader_id == null) {
        return 'The environment has no leader to take over with: add the VR leader to it.';
    }
    if (state.model == null) {
        return 'Load the model to correct.';
    }
    if (state.dataset == null) {
        return 'Load the dataset the corrections are recorded into.';
    }
    for (const part of ['environment', 'model', 'dataset'] as const) {
        const failure = failureOf(statuses, part);
        if (failure !== null) {
            return `The ${part} failed: ${failure}. Reload it.`;
        }
    }
    return null;
};

const TEXT_INPUTS = new Set(['text', 'search', 'email', 'number', 'password', 'tel', 'url']);

const PHASE_TEXT: Record<DaggerPhase, { title: string; hint: string }> = {
    policy: { title: 'The model drives', hint: 'Nothing is recorded. Take over when it goes wrong.' },
    correcting: { title: 'You drive: recording the correction', hint: 'Finish the task, then accept or discard.' },
    holding: { title: 'Holding', hint: 'Reset the scene, then run the model again.' },
    other: { title: 'Not running', hint: 'Run the model to start a rollout.' },
};

/** Edge colours as at the SPS booth: a yellow that needs dark text, the deck's red, Intel classic blue. */
const TONE: Record<DaggerPhase | 'not_ready', { colour: string; edge: boolean; filled: boolean; symbol: string }> = {
    policy: { colour: '#f5c400', edge: true, filled: true, symbol: '▶' },
    correcting: { colour: '#d92d20', edge: true, filled: false, symbol: '●' },
    holding: { colour: '#0068b5', edge: false, filled: false, symbol: '‖' },
    other: { colour: '#0068b5', edge: false, filled: false, symbol: '‖' },
    not_ready: { colour: '#5b6270', edge: false, filled: false, symbol: '○' },
};

/**
 * A thin coloured edge around the whole page and a small label at the top, so the operator in the headset's
 * passthrough or at the pedals sees who drives without reading the side bar. Never colour alone: the label
 * says it too.
 */
const DaggerGlow = ({ tone, label }: { tone: keyof typeof TONE; label: string }) => {
    const look = TONE[tone];
    return createPortal(
        <>
            {look.edge && (
                <div
                    aria-hidden
                    style={{
                        position: 'fixed',
                        inset: 0,
                        pointerEvents: 'none',
                        zIndex: 900,
                        boxShadow: `inset 0 0 0 4px ${look.colour}cc`,
                    }}
                />
            )}
            <div
                data-testid='dagger-state-chip'
                role='status'
                style={{
                    position: 'fixed',
                    top: 4,
                    left: '50%',
                    transform: 'translateX(-50%)',
                    zIndex: 901,
                    pointerEvents: 'none',
                    maxWidth: '70vw',
                    whiteSpace: 'nowrap',
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                    display: 'flex',
                    alignItems: 'center',
                    gap: 6,
                    height: 24,
                    boxSizing: 'border-box',
                    padding: '0 12px',
                    borderRadius: 999,
                    background: look.filled ? look.colour : 'rgba(20, 22, 26, 0.85)',
                    border: `1px solid ${look.colour}`,
                    color: look.filled ? '#1a1a1a' : '#e6e8eb',
                    fontSize: 13,
                    fontWeight: 600,
                }}
            >
                <span aria-hidden style={{ color: look.filled ? undefined : look.colour }}>
                    {look.symbol}
                </span>
                {label}
            </div>
        </>,
        document.body
    );
};

/**
 * DAgger, intervention style, as the simulation's DAgger rounds ran: the model drives; when it goes wrong the
 * operator takes over with the leader from where the follower is, and only that correction is recorded, as an
 * episode of its own with the same task, until the operator accepts or discards it. The model's own actions are
 * never recorded as labels. Three pedals (hotkeys, up / right / left arrow by default) drive it hands-free:
 *
 * - A: the model drives -> hold, switch to the leader and start the episode; holding -> run the model again.
 * - B: correcting -> save the episode and hold, for the scene reset.
 * - C: correcting -> discard the episode and hold; the model drives -> stop it and hold.
 */
export const DaggerMode = () => {
    const { state, statuses, send } = useRuntimeSession();
    const phase = daggerPhase(state);
    const settings = useModelSettings(phase === 'policy' || phase === 'correcting');
    const [isPending, setIsPending] = useState(false);
    const [corrections, setCorrections] = useState(0);

    const { data: appSettings } = $api.useSuspenseQuery('get', '/api/settings');
    const bindings = getEffectiveBindings(appSettings.hotkeys.bindings);

    const notReady = whyNoDagger(state, statuses);
    const ready = notReady === null && settings.runnable && !isPending;

    /** Send ``steps`` in order, stopping at the first refusal, which is shown. */
    const run = async (steps: Parameters<typeof send>[0][], failed: string) => {
        setIsPending(true);
        try {
            for (const step of steps) {
                const ack = await send(step);
                if (!ack.ok) {
                    toast.negative(ack.error?.message ?? failed, ERROR_TOAST);
                    return false;
                }
            }
            return true;
        } finally {
            setIsPending(false);
        }
    };

    const hold = { command: 'set_control', control: null } as const;

    const takeOver = () =>
        // The switch holds the follower first; the leader then starts from where the follower is. The episode
        // starts once the leader drives, so it holds only the correction, as the simulation's DAgger recorded.
        void run(
            [
                { command: 'set_control', control: TELEOP_CONTROL },
                { command: 'start_episode', task: settings.task },
            ],
            'Could not take over.'
        );
    const runModel = () =>
        void run([{ command: 'set_control', control: settings.control() }], 'Could not run the model.');
    const accept = async () => {
        // Save before holding: switching the control discards an episode that is still open.
        if (await run([{ command: 'save_episode' }, hold], 'Could not save the correction.')) {
            setCorrections((count) => count + 1);
        }
    };
    const discard = () => void run([{ command: 'discard_episode' }, hold], 'Could not discard the correction.');
    const stop = () => void run([hold], 'Could not stop the model.');

    const aEnabled = ready && phase !== 'correcting';
    const bEnabled = ready && phase === 'correcting';
    const cEnabled = !isPending && (phase === 'correcting' || phase === 'policy');

    /** What a pedal does now, or why it does nothing, shown so a press is never silently lost. */
    const pedalAction = (id: 'dagger.take_over' | 'dagger.accept' | 'dagger.discard'): (() => void) | string => {
        if (isPending) {
            return 'Still busy with the last pedal.';
        }
        if (id === 'dagger.discard') {
            return phase === 'correcting' ? discard : phase === 'policy' ? stop : 'Nothing to discard or stop.';
        }
        if (notReady !== null) {
            return notReady;
        }
        if (!settings.runnable) {
            return 'The chosen execution mode cannot run this model.';
        }
        if (id === 'dagger.accept') {
            return phase === 'correcting' ? () => void accept() : 'No correction to accept: take over first.';
        }
        if (settings.task === '') {
            return 'Enter the task first.';
        }
        if (phase === 'correcting') {
            return 'Accept or discard the correction first.';
        }
        return phase === 'holding' ? runModel : takeOver;
    };

    // The pedals type keys. Caught before any focused control (a slider or picker would take the arrows), and a
    // press with nothing to do says why. Only a field being typed into keeps its keys.
    const takeOverKey = bindings['dagger.take_over'];
    const acceptKey = bindings['dagger.accept'];
    const discardKey = bindings['dagger.discard'];
    const latest = useRef(pedalAction);
    latest.current = pedalAction;
    useEffect(() => {
        const keys = { 'dagger.take_over': takeOverKey, 'dagger.accept': acceptKey, 'dagger.discard': discardKey };
        const ids = ['dagger.take_over', 'dagger.accept', 'dagger.discard'] as const;
        const onKeyDown = (event: KeyboardEvent) => {
            const target = event.target;
            // A slider or picker is an input too, but the pedals win there; only text being edited keeps its keys.
            const typing =
                (target instanceof HTMLTextAreaElement && !target.readOnly) ||
                (target instanceof HTMLInputElement && !target.readOnly && TEXT_INPUTS.has(target.type));
            const id = ids.find((candidate) => keys[candidate] === keyboardEventToCombo(event));
            if (id === undefined || typing || (target instanceof HTMLElement && target.isContentEditable)) {
                return;
            }
            event.preventDefault();
            event.stopPropagation();
            if (event.repeat) {
                return;
            }
            const action = latest.current(id);
            if (typeof action === 'string') {
                toast.info(action);
            } else {
                action();
            }
        };
        window.addEventListener('keydown', onKeyDown, { capture: true });
        return () => window.removeEventListener('keydown', onKeyDown, { capture: true });
    }, [takeOverKey, acceptKey, discardKey]);

    const text = PHASE_TEXT[phase];
    const pedal = (id: 'dagger.take_over' | 'dagger.accept' | 'dagger.discard', label: string, active: boolean) => (
        <Flex alignItems='center' gap='size-100' UNSAFE_style={{ opacity: active ? 1 : 0.45 }}>
            <Keyboard>{formatKeyCombo(bindings[id])}</Keyboard>
            <Text>{label}</Text>
        </Flex>
    );

    const keys = {
        takeOver: formatKeyCombo(takeOverKey),
        accept: formatKeyCombo(acceptKey),
        discard: formatKeyCombo(discardKey),
    };
    const chip =
        notReady !== null
            ? `DAgger · not ready: ${notReady}`
            : phase === 'policy'
              ? `DAgger · the model drives · ${keys.takeOver} take over`
              : phase === 'correcting'
                ? `DAgger · you drive, recording · ${keys.accept} accept · ${keys.discard} discard`
                : `DAgger · holding · reset the scene, ${keys.takeOver} runs the model`;

    return (
        <Flex direction='column' gap='size-200'>
            <DaggerGlow tone={notReady !== null ? 'not_ready' : phase} label={chip} />
            {settings.fields}
            <View
                backgroundColor={phase === 'correcting' ? 'red-400' : phase === 'policy' ? 'blue-400' : 'gray-200'}
                padding='size-150'
                borderRadius='regular'
            >
                <Flex
                    direction='column'
                    gap='size-50'
                    UNSAFE_style={{ color: 'var(--spectrum-global-color-gray-900)' }}
                >
                    <Heading level={4} margin={0}>
                        {notReady ?? text.title}
                    </Heading>
                    {notReady === null && <Text>{text.hint}</Text>}
                    <Text>
                        Corrections accepted here: {corrections} · episodes in the dataset:{' '}
                        {state?.dataset?.episodes_recorded ?? 0}
                    </Text>
                </Flex>
            </View>
            <Flex direction='column' gap='size-100'>
                {pedal(
                    'dagger.take_over',
                    phase === 'holding' ? 'Run the model again' : 'Take over and record',
                    aEnabled
                )}
                {pedal('dagger.accept', 'Accept the correction, then hold', bEnabled)}
                {pedal(
                    'dagger.discard',
                    phase === 'policy' ? 'Stop the model and hold' : 'Discard the correction, then hold',
                    cEnabled
                )}
            </Flex>
            <Text>The pedals type these keys while this page has the focus. Change them under Settings, Hotkeys.</Text>
        </Flex>
    );
};
