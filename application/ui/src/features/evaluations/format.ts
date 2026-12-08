const DAY = new Intl.DateTimeFormat('en-GB', { day: 'numeric', month: 'short' });
const TIME = new Intl.DateTimeFormat('en-GB', { hour: '2-digit', minute: '2-digit', hour12: false });

/** "7 Dec, 21:00": an evaluation's title, a recording's date. */
export const formatWhen = (iso: string | null | undefined): string => {
    if (!iso) {
        return '—';
    }
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) {
        return '—';
    }
    return `${DAY.format(date)}, ${TIME.format(date)}`;
};

/** "7 Dec". */
export const formatDay = (iso: string | null | undefined): string => {
    if (!iso) {
        return '—';
    }
    const date = new Date(iso);
    return Number.isNaN(date.getTime()) ? '—' : DAY.format(date);
};

/** An evaluation's date everywhere (title, rail, lineage, recordings): the moment Start was pressed. */
export const evaluationWhen = (evaluation: { started_at?: string | null; created_at?: string | null }) =>
    evaluation.created_at ?? evaluation.started_at ?? null;

/** "0:42" for 42 s, "1:00" for 60 s: a trial's duration or a live clock. */
export const formatDuration = (seconds: number): string => {
    const whole = Math.max(0, Math.floor(seconds));
    return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
};

/** How long a trial ran, from its acknowledged start to its end; ``null`` when either is missing. */
export const trialSeconds = (trial: { started_at?: string | null; ended_at?: string | null }): number | null => {
    if (!trial.started_at || !trial.ended_at) {
        return null;
    }
    const seconds = (Date.parse(trial.ended_at) - Date.parse(trial.started_at)) / 1000;
    return Number.isFinite(seconds) ? seconds : null;
};
