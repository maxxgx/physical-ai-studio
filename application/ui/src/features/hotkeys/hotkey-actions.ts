export type HotkeyActionId =
    | 'recording.start_episode'
    | 'recording.accept_episode'
    | 'recording.discard_episode'
    | 'evaluation.start_trial'
    | 'evaluation.abort_trial'
    | 'evaluation.mark_release';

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
    // A USB foot pedal types a space. Outcomes are scored with 1-6 and grasps counted with + and -.
    'evaluation.start_trial': {
        label: 'Start trial',
        scope: 'Evaluation',
        defaultCombo: ' ',
    },
    'evaluation.abort_trial': {
        label: 'Abort trial',
        scope: 'Evaluation',
        defaultCombo: 'Escape',
    },
    'evaluation.mark_release': {
        label: 'Mark release',
        scope: 'Evaluation',
        defaultCombo: 'R',
    },
};

export const HOTKEY_ACTION_IDS = Object.keys(HOTKEY_ACTIONS) as HotkeyActionId[];
