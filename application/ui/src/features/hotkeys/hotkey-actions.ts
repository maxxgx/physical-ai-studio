export type HotkeyActionId =
    | 'recording.start_episode'
    | 'recording.accept_episode'
    | 'recording.discard_episode'
    | 'dagger.take_over'
    | 'dagger.accept'
    | 'dagger.discard';

type HotkeyActionDefinition = {
    label: string;
    scope: string;
    defaultCombo: string;
};

export const HOTKEY_ACTIONS: Record<HotkeyActionId, HotkeyActionDefinition> = {
    'recording.start_episode': {
        label: 'Start episode',
        scope: 'Recording',
        defaultCombo: 'ArrowRight',
    },
    'recording.accept_episode': {
        label: 'Accept episode',
        scope: 'Recording',
        defaultCombo: 'ArrowRight',
    },
    'recording.discard_episode': {
        label: 'Discard episode',
        scope: 'Recording',
        defaultCombo: 'ArrowLeft',
    },
    // A three-pedal footswitch types A, B and C by default.
    'dagger.take_over': {
        label: 'Take over from the model, or run the model again (pedal A)',
        scope: 'DAgger',
        defaultCombo: 'A',
    },
    'dagger.accept': {
        label: 'Accept the correction and hold (pedal B)',
        scope: 'DAgger',
        defaultCombo: 'B',
    },
    'dagger.discard': {
        label: 'Discard the correction, or stop the model, and hold (pedal C)',
        scope: 'DAgger',
        defaultCombo: 'C',
    },
};

export const HOTKEY_ACTION_IDS = Object.keys(HOTKEY_ACTIONS) as HotkeyActionId[];
