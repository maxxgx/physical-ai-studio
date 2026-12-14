import { paths } from '../../paths';

/** Search parameters of the setup page. */
const MODELS_PARAM = 'models';
const DRAFT_PARAM = 'draft';
const EDIT_PARAM = 'edit';

interface NewEvaluationOptions {
    /** Models to preselect, in pick order. */
    modelIds?: string[];
    /** A server draft to open. */
    draftId?: string;
    /** An existing evaluation to edit in place (keeping completed trials intact). */
    editId?: string;
}

/**
 * The setup page's address. Model ids go one per ``models`` parameter, encoded by ``URLSearchParams``, so an id
 * with ``+``, ``,`` or spaces comes back as it was.
 */
export const newEvaluationUrl = (project_id: string, { modelIds = [], draftId, editId }: NewEvaluationOptions = {}) => {
    const search = new URLSearchParams();
    if (draftId !== undefined) {
        search.set(DRAFT_PARAM, draftId);
    }
    if (editId !== undefined) {
        search.set(EDIT_PARAM, editId);
    }
    modelIds.forEach((id) => search.append(MODELS_PARAM, id));
    const query = search.toString();
    const base = paths.project.evaluations.new({ project_id });
    return query === '' ? base : `${base}?${query}`;
};

/** The models a setup address preselects, in order, without duplicates. */
export const readModelIds = (search: URLSearchParams): string[] => [
    ...new Set(search.getAll(MODELS_PARAM).filter((id) => id !== '')),
];

export const readDraftId = (search: URLSearchParams): string | null => search.get(DRAFT_PARAM);

export const readEditId = (search: URLSearchParams): string | null => search.get(EDIT_PARAM);

/** The setup address with ``draftId`` in place of whatever draft and models it had. */
export const withDraftId = (search: URLSearchParams, draftId: string) => {
    const next = new URLSearchParams(search);
    next.delete(MODELS_PARAM);
    next.set(DRAFT_PARAM, draftId);
    return next;
};
