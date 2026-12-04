import { useEffect, useRef } from 'react';

import { keyboardEventToCombo } from '../../hotkeys/key-combo';

export interface EvaluationKeyHandlers {
    /** By combo (``keyboardEventToCombo``): start, abort, Success and Fail, as the settings bind them. */
    combos: Record<string, (() => void) | undefined>;
    /** By ``event.key``, a letter lowercase whatever Shift or Caps Lock: the evaluation's label keys. */
    keys: Record<string, (() => void) | undefined>;
}

const isTypingTarget = (target: EventTarget | null) =>
    target instanceof HTMLElement &&
    (target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement ||
        target.isContentEditable);

/** An open picker, menu or dialog owns the keyboard (Escape closes it, letters type into it). */
const isOverlayOpen = () => document.querySelector('[role="dialog"], [role="listbox"], [role="menu"]') !== null;

/**
 * The run screen's keys, read before anything on the page sees them. Held keys, repeats and typing in fields
 * are ignored. Space never presses a focused button here: on this screen it only ever starts a ready trial.
 */
export const useEvaluationKeys = (handlers: EvaluationKeyHandlers) => {
    const latest = useRef(handlers);
    latest.current = handlers;

    useEffect(() => {
        const onKeyDown = (event: KeyboardEvent) => {
            if (event.repeat || isTypingTarget(event.target) || isOverlayOpen()) {
                return;
            }
            const combo = keyboardEventToCombo(event);
            const plain = !event.ctrlKey && !event.altKey && !event.metaKey;
            const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
            const handler =
                (combo !== null ? latest.current.combos[combo] : undefined) ??
                (plain ? latest.current.keys[key] : undefined);
            if (handler !== undefined || event.key === ' ') {
                event.preventDefault();
                event.stopPropagation();
            }
            handler?.();
        };
        window.addEventListener('keydown', onKeyDown, { capture: true });
        return () => window.removeEventListener('keydown', onKeyDown, { capture: true });
    }, []);
};
