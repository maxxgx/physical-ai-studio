import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { $api } from '../../../api/client';
import { SchemaDraftProblem, SchemaEvaluationDraft, SchemaEvaluationDraftBody } from '../../../api/openapi-spec';
import { errorMessage } from '../api';
import { isNotFound } from '../use-evaluation-id';

export type DraftBody = SchemaEvaluationDraftBody;

const DRAFT = '/api/projects/{project_id}/evaluation-drafts/{draft_id}';

/** How long setup waits after the last change before it saves the draft. */
export const AUTOSAVE_MS = 400;

const isSubmittedError = (error: unknown) =>
    typeof error === 'object' && error !== null && 'error_code' in error && error.error_code === 'draft_submitted';

export interface DraftState {
    /** The setup as edited here, ``null`` until the server's copy (or the seed of a new draft) is in. */
    body: DraftBody | null;
    problems: SchemaDraftProblem[];
    submittedEvaluationId: string | null;
    update: (change: (body: DraftBody) => DraftBody) => void;
    /**
     * Save what is pending, wait for every save in flight, and give the acknowledged ``body_hash`` when the body on
     * screen is the saved one (else ``null``).
     */
    flush: () => Promise<string | null>;
    /** Take the server's copy over the one on screen (it changed elsewhere): the bodies before and after. */
    reload: () => Promise<{ before: DraftBody; after: DraftBody } | null>;
    /** Why the last save failed, while the edits it carried are still unsaved. */
    saveError: string | null;
    setProblems: (problems: SchemaDraftProblem[]) => void;
    /** The draft was used by an evaluation since deleted: it is read only, as a submitted one. */
    isConsumed: boolean;
    markConsumed: () => void;
}

/**
 * A setup kept as a server draft under ``draftId``: read once, then every change saved after ``AUTOSAVE_MS`` of quiet
 * (changes in between are one save). A draft the server does not have starts from ``seed``. A submitted draft is read
 * only: it is never saved again.
 */
export const useEvaluationDraft = (
    project_id: string,
    draftId: string,
    { seed, isNew }: { seed: () => DraftBody; isNew: boolean }
): DraftState => {
    const params = useMemo(() => ({ params: { path: { project_id, draft_id: draftId } } }), [project_id, draftId]);
    const query = $api.useQuery('get', DRAFT, params, { enabled: !isNew, retry: false, staleTime: Infinity });
    const put = $api.useMutation('put', DRAFT);

    const [body, setBody] = useState<DraftBody | null>(null);
    const [problems, setProblems] = useState<SchemaDraftProblem[]>([]);
    const [submittedEvaluationId, setSubmittedEvaluationId] = useState<string | null>(null);
    /** Start said the draft was used by an evaluation since deleted (``draft_consumed``): read only, Duplicate. */
    const [isConsumed, setIsConsumed] = useState(false);
    const bodyRef = useRef<DraftBody | null>(null);
    /** The body the server last acknowledged: Start runs only once it is the body on screen. */
    const acked = useRef<DraftBody | null>(null);
    /** The server's hash of that body, which Start names. */
    const ackedHash = useRef<string | null>(null);
    const [saveError, setSaveError] = useState<string | null>(null);
    const pending = useRef<DraftBody | null>(null);
    const timer = useRef<number | null>(null);
    const chain = useRef<Promise<void>>(Promise.resolve());
    const putRef = useRef(put.mutateAsync);
    putRef.current = put.mutateAsync;
    const refetch = query.refetch;

    const adopt = useCallback((draft: SchemaEvaluationDraft) => {
        setProblems(draft.problems ?? []);
        setSubmittedEvaluationId(draft.submitted_evaluation_id ?? null);
    }, []);

    const save = useCallback(() => {
        if (timer.current !== null) {
            window.clearTimeout(timer.current);
            timer.current = null;
        }
        const toSave = pending.current;
        pending.current = null;
        if (toSave === null) {
            return chain.current;
        }
        // One save at a time, in order: a slower earlier save never lands after a later one.
        chain.current = chain.current.then(async () => {
            try {
                const saved = await putRef.current({ ...params, body: toSave });
                adopt(saved);
                acked.current = toSave;
                ackedHash.current = saved.body_hash ?? null;
                setSaveError(null);
            } catch (error) {
                if (isSubmittedError(error)) {
                    // Start won the race: this draft is used, read only from now on (Duplicate makes a new one).
                    setIsConsumed(true);
                    void refetch();
                    return;
                }
                // Not saved: the edit stays to be saved (unless a newer one already is), and Setup hears why.
                if (pending.current === null) {
                    pending.current = toSave;
                }
                setSaveError(errorMessage(error, 'The setup was not saved'));
            }
        });
        return chain.current;
    }, [adopt, params, refetch]);

    /** Save what is pending and wait: whether the server now has exactly the body on screen. */
    const flush = useCallback(async () => {
        await save();
        return bodyRef.current !== null && acked.current === bodyRef.current ? ackedHash.current : null;
    }, [save]);

    const reload = useCallback(async () => {
        const before = bodyRef.current;
        const { data } = await refetch();
        if (data === undefined || before === null) {
            return null;
        }
        // Anything pending here is dropped: the server's copy wins, and Setup says what changed.
        if (timer.current !== null) {
            window.clearTimeout(timer.current);
            timer.current = null;
        }
        pending.current = null;
        bodyRef.current = data.body;
        acked.current = data.body;
        ackedHash.current = data.body_hash ?? null;
        setBody(data.body);
        setSaveError(null);
        adopt(data);
        return { before, after: data.body };
    }, [adopt, refetch]);

    const schedule = useCallback(
        (next: DraftBody) => {
            pending.current = next;
            if (timer.current !== null) {
                window.clearTimeout(timer.current);
            }
            timer.current = window.setTimeout(() => void save(), AUTOSAVE_MS);
        },
        [save]
    );

    // The starting point: the server's copy, else the seed (saved at once, so the draft exists by its id).
    const loaded = query.data;
    const missing = isNew || (query.isError && isNotFound(query.error));
    useEffect(() => {
        if (bodyRef.current !== null) {
            return;
        }
        if (loaded !== undefined) {
            bodyRef.current = loaded.body;
            acked.current = loaded.body;
            ackedHash.current = loaded.body_hash ?? null;
            setBody(loaded.body);
            adopt(loaded);
        } else if (missing) {
            const first = seed();
            bodyRef.current = first;
            setBody(first);
            schedule(first);
        }
    }, [loaded, missing, seed, adopt, schedule]);

    // A draft the server says was started since (another tab): read only from now on.
    useEffect(() => {
        if (loaded?.submitted_evaluation_id) {
            setSubmittedEvaluationId(loaded.submitted_evaluation_id);
        }
    }, [loaded]);

    // Leaving setup (for the scene editor, say) saves what is pending rather than dropping it.
    const saveRef = useRef(save);
    saveRef.current = save;
    useEffect(() => () => void saveRef.current(), []);

    const update = useCallback(
        (change: (current: DraftBody) => DraftBody) => {
            if (bodyRef.current === null || submittedEvaluationId !== null || isConsumed) {
                return;
            }
            const next = change(bodyRef.current);
            bodyRef.current = next;
            setBody(next);
            schedule(next);
        },
        [schedule, submittedEvaluationId, isConsumed]
    );

    return {
        body,
        problems,
        submittedEvaluationId,
        isConsumed,
        markConsumed: () => setIsConsumed(true),
        update,
        flush,
        reload,
        saveError,
        setProblems,
    };
};
