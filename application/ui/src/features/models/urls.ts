import { paths } from '../../paths';

export type ModelsView = 'list' | 'lineage';

interface ModelsUrlOptions {
    view?: ModelsView;
    /** The scene set scores come from (``scene_set_origin_id``), shared by List and Lineage. */
    set?: string | null;
    /** The model to open (List) or select (Lineage). */
    selected?: string | null;
}

/** ``/projects/:id/models?view=lineage&set=…&selected=…``, without empty parameters. */
export const modelsUrl = (project_id: string, { view, set, selected }: ModelsUrlOptions = {}) => {
    const search = new URLSearchParams();
    if (view === 'lineage') {
        search.set('view', 'lineage');
    }
    if (set) {
        search.set('set', set);
    }
    if (selected) {
        search.set('selected', selected);
    }
    const query = search.toString();
    const base = paths.project.models.index({ project_id });
    return query === '' ? base : `${base}?${query}`;
};

/** What the Models address says: the view, the score set and the selected model (``?model=`` is the old name). */
export const readModelsSearch = (search: URLSearchParams) => ({
    view: (search.get('view') === 'lineage' ? 'lineage' : 'list') as ModelsView,
    set: search.get('set'),
    selected: search.get('selected') ?? search.get('model'),
});
