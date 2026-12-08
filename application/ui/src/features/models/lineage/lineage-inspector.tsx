import { ActionButton, Button, DialogTrigger, Icon, Link, Text } from '@geti-ui/ui';
import { Close, List, Play, ScoreMetric } from '@geti-ui/ui/icons';
import { useNavigate } from 'react-router';

import { SchemaEvaluationSummary, SchemaLineageBase, SchemaLineageNode, SchemaModel } from '../../../api/openapi-spec';
import { paths } from '../../../paths';
import { evaluationWhen, formatDay, formatWhen } from '../../evaluations/format';
import { newEvaluationUrl } from '../../evaluations/urls';
import { INFERENCE_BACKENDS } from '../inference-backends';
import { StartInferenceDialog } from '../models-table/start-inference-dialog';
import { ScoreDots } from '../shared/score';
import { formatSteps } from './lineage-layout';

import classes from './lineage.module.css';

/** "48% sim · 24% real · 23% runs": the data mix in words, no colour key. */
export const mixText = (node: SchemaLineageNode): string | null => {
    const mix = node.data_mix;
    if (!mix || mix.total === 0) {
        return null;
    }
    const parts: [number, string][] = [
        [mix.sim_teleop ?? 0, 'sim'],
        [mix.real_teleop ?? 0, 'real'],
        [mix.model ?? 0, 'runs'],
        [mix.unknown ?? 0, 'untagged'],
    ];
    return parts
        .filter(([count]) => count > 0)
        .map(([count, name]) => `${Math.round((100 * count) / mix.total)}% ${name}`)
        .join(' · ');
};

/** The parent as the inspector names it: a model, a base (assumed until confirmed), or unknown. */
export const parentLabel = (
    node: SchemaLineageNode,
    names: Map<string, string>,
    bases: SchemaLineageBase[]
): { text: string; isAssumed: boolean } => {
    const ancestry = node.ancestry;
    if (ancestry?.kind === 'parent') {
        return { text: names.get(ancestry.parent_model_id) ?? 'Another project', isAssumed: false };
    }
    if (ancestry?.kind === 'base') {
        const name = bases.find(({ id }) => id === ancestry.base_id)?.name ?? ancestry.base_id;
        return ancestry.confirmed ? { text: name, isAssumed: false } : { text: `${name} (assumed)`, isAssumed: true };
    }
    return { text: 'Unknown', isAssumed: false };
};

interface LineageInspectorProps {
    node: SchemaLineageNode;
    model: SchemaModel | undefined;
    nodes: SchemaLineageNode[];
    bases: SchemaLineageBase[];
    evaluations: SchemaEvaluationSummary[];
    onClose: () => void;
    onPickParent: () => void;
    onConfirmBase: () => void;
    onShowInList: () => void;
}

/** The selected model: where it comes from, what it was trained on, its scores by scene set, and what to do next. */
export const LineageInspector = ({
    node,
    model,
    nodes,
    bases,
    evaluations,
    onClose,
    onPickParent,
    onConfirmBase,
    onShowInList,
}: LineageInspectorProps) => {
    const navigate = useNavigate();
    const project_id = model?.project_id ?? '';
    const names = new Map(nodes.map((other) => [other.model_id, other.name]));
    const parent = parentLabel(node, names, bases);
    const children = nodes.filter((other) => other.parent_model_id === node.model_id);
    const parentId = node.ancestry?.kind === 'parent' ? node.ancestry.parent_model_id : null;
    const formats = (model?.available_backends ?? []).map((backend) => INFERENCE_BACKENDS[backend]?.label ?? backend);
    const mix = mixText(node);

    // Every evaluation it was in, grouped by scene set, newest first, each with its opponents.
    const own = evaluations
        .filter((evaluation) => evaluation.models.some(({ model_id }) => model_id === node.model_id))
        .toSorted((a, b) => (evaluationWhen(b) ?? '').localeCompare(evaluationWhen(a) ?? ''));
    const sets = [...new Set(own.map((evaluation) => evaluation.scene_set_name))];

    return (
        <aside className={classes.inspector} aria-label={`${node.name} details`}>
            <div className={classes.inspectorTitle}>
                <div>
                    <h2>
                        {node.name}
                        {node.version > 1 && <span className={classes.muted}> v{node.version}</span>}
                    </h2>
                    <span className={classes.muted}>
                        {node.policy.toUpperCase()} · {node.trained_in_studio ? 'Trained' : 'Imported'}{' '}
                        {formatDay(node.created_at)}
                    </span>
                </div>
                <ActionButton isQuiet aria-label='Close' onPress={onClose}>
                    <Close />
                </ActionButton>
            </div>
            <dl className={classes.facts}>
                <dt>Parent</dt>
                <dd>
                    <button type='button' className={classes.parentButton} onClick={onPickParent}>
                        {parent.text}
                    </button>
                    {parent.isAssumed && (
                        <Button variant='secondary' onPress={onConfirmBase} UNSAFE_className={classes.smallButton}>
                            Confirm
                        </Button>
                    )}
                </dd>
                {node.dataset_name && (
                    <>
                        <dt>Trained on</dt>
                        <dd>
                            <span>{node.dataset_name}</span>
                            {mix && <span className={classes.muted}>{mix}</span>}
                        </dd>
                    </>
                )}
                {node.train_steps ? (
                    <>
                        <dt>Steps</dt>
                        <dd>{formatSteps(node.train_steps)}</dd>
                    </>
                ) : null}
                <dt>Formats</dt>
                <dd>{formats.length ? formats.join(', ') : <span className={classes.muted}>None yet</span>}</dd>
                {children.length > 0 && (
                    <>
                        <dt>Children</dt>
                        <dd>{children.map(({ name }) => name).join(', ')}</dd>
                    </>
                )}
            </dl>
            <div className={classes.scores} aria-label='Scores'>
                <span className={classes.caps}>Scores</span>
                {own.length === 0 && <span className={classes.muted}>Not evaluated yet</span>}
                {sets.map((set) => (
                    <div key={set}>
                        <span className={classes.muted}>{set}</span>
                        {own
                            .filter((evaluation) => evaluation.scene_set_name === set)
                            .map((evaluation) => {
                                const score = evaluation.model_scores?.find(
                                    ({ model_id }) => model_id === node.model_id
                                );
                                const others = evaluation.models
                                    .filter(({ model_id }) => model_id !== node.model_id)
                                    .map(({ name }) => name);
                                const unfinished = evaluation.status !== 'finished';
                                const evaluation_id = evaluation.id ?? '';
                                return (
                                    <div key={evaluation.id} className={classes.scoreRow}>
                                        <span className={classes.scoreWhen}>
                                            <Link
                                                isQuiet
                                                href={paths.project.evaluations.show({ project_id, evaluation_id })}
                                            >
                                                {formatWhen(evaluationWhen(evaluation))}
                                            </Link>
                                            <span className={classes.muted}>
                                                {others.length ? `vs ${others.join(', ')}` : ''}
                                                {unfinished && (
                                                    <>
                                                        {others.length ? ' · ' : ''}
                                                        <Link
                                                            href={paths.project.evaluations.run({
                                                                project_id,
                                                                evaluation_id,
                                                            })}
                                                        >
                                                            Resume
                                                        </Link>
                                                    </>
                                                )}
                                            </span>
                                        </span>
                                        {score && (
                                            <span className={classes.scoreValue}>
                                                {unfinished || evaluation.finished_early
                                                    ? `${score.n} of ${score.planned} run`
                                                    : `${score.successes}/${score.n}`}
                                                <ScoreDots score={score} />
                                            </span>
                                        )}
                                    </div>
                                );
                            })}
                    </div>
                ))}
            </div>
            <div className={classes.actions}>
                <Button
                    variant='accent'
                    onPress={() =>
                        navigate(
                            newEvaluationUrl(project_id, {
                                modelIds: parentId ? [node.model_id, parentId] : [node.model_id],
                            })
                        )
                    }
                >
                    <Icon>
                        <ScoreMetric />
                    </Icon>
                    <Text>{parentId ? `Evaluate vs ${names.get(parentId) ?? 'parent'}` : 'Evaluate'}</Text>
                </Button>
                <div className={classes.actionPair}>
                    {model && (
                        <DialogTrigger>
                            <Button variant='secondary'>
                                <Icon>
                                    <Play />
                                </Icon>
                                <Text>Run model</Text>
                            </Button>
                            {(close) => <StartInferenceDialog close={close} model={model} />}
                        </DialogTrigger>
                    )}
                    <Button variant='secondary' onPress={onShowInList}>
                        <Icon>
                            <List />
                        </Icon>
                        <Text>Show in list</Text>
                    </Button>
                </div>
            </div>
        </aside>
    );
};
