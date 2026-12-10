import { useEffect, useRef } from 'react';

import { RUN_KEYS } from '../run-keys';

export interface RunKeyHandlers {
    /** Space: start the trial, or (while Results or the photo cover the cameras) only uncover them. */
    space?: () => void;
    success?: () => void;
    fail?: () => void;
    /** Esc: stop the trial (held, discarded, unscored). */
    stop?: () => void;
    edit?: () => void;
    note?: () => void;
    /** R: the operator's word that the scene matches its photo. */
    ready?: () => void;
    /** C: show or hide the scene's photo over the camera it was taken with. */
    compare?: () => void;
    /** By letter or digit, lowercase: the evaluation's label keys. */
    labels: Record<string, (() => void) | undefined>;
}

const isTypingTarget = (target: EventTarget | null) =>
    target instanceof HTMLElement &&
    (target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement ||
        target.isContentEditable);

/**
 * An open dialog, menu or list owns the keyboard: Space presses its focused button, Escape closes it, letters type
 * into it. The run page's keys wait until it is gone.
 */
export const isOverlayOpen = () =>
    document.querySelector('[role="dialog"], [role="alertdialog"], [role="menu"], [role="listbox"]') !== null;

/**
 * The run page's keys, read before anything on the page sees them. Ctrl, ⌘ and Alt combinations, held keys and typing
 * in a field are left alone. Space never presses a focused button on the page itself: here it only ever starts a
 * ready trial (or uncovers the cameras).
 */
export const useRunKeys = (handlers: RunKeyHandlers) => {
    const latest = useRef(handlers);
    latest.current = handlers;

    useEffect(() => {
        const onKeyDown = (event: KeyboardEvent) => {
            if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) {
                return;
            }
            if (isTypingTarget(event.target) || isOverlayOpen()) {
                return;
            }
            const current = latest.current;
            const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
            const handler =
                key === RUN_KEYS.start
                    ? current.space
                    : key === RUN_KEYS.success
                      ? current.success
                      : key === RUN_KEYS.fail
                        ? current.fail
                        : key === RUN_KEYS.stop
                          ? current.stop
                          : key === RUN_KEYS.edit
                            ? current.edit
                            : key === RUN_KEYS.note
                              ? current.note
                              : key === RUN_KEYS.ready
                                ? current.ready
                                : key === RUN_KEYS.compare
                                  ? current.compare
                                  : current.labels[key];
            if (handler !== undefined || key === RUN_KEYS.start) {
                event.preventDefault();
                event.stopPropagation();
            }
            handler?.();
        };
        window.addEventListener('keydown', onKeyDown, { capture: true });
        return () => window.removeEventListener('keydown', onKeyDown, { capture: true });
    }, []);
};
