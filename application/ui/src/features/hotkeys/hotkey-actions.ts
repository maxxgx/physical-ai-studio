export type HotkeyActionId =
    | 'recording.start_episode'
    | 'recording.accept_episode'
    | 'recording.discard_episode'
    | 'evaluation.start_trial'
    | 'evaluation.abort_trial'
    | 'evaluation.score_success'
    | 'evaluation.score_fail';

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
    // A USB foot pedal types a space: it only ever starts a ready trial. An evaluation's labels take their own keys.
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
    'evaluation.score_success': {
        label: 'Score trial Success',
        scope: 'Evaluation',
        defaultCombo: 'S',
    },
    'evaluation.score_fail': {
        label: 'Score trial Fail',
        scope: 'Evaluation',
        defaultCombo: 'F',
    },
};

export const HOTKEY_ACTION_IDS = Object.keys(HOTKEY_ACTIONS) as HotkeyActionId[];
