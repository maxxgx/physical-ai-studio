import { Suspense } from 'react';

import { Button, Flex, Heading, Icon, Loading, Text } from '@geti-ui/ui';
import { Add } from '@geti-ui/ui/icons';
import { clsx } from 'clsx';
import { Navigate, NavLink, Outlet, useMatch, useParams } from 'react-router';

import { $api } from '../../../api/client';
import { SchemaEvaluationSummary } from '../../../api/openapi-spec';
import { paths } from '../../../paths';
import { useProjectId } from '../../projects/use-project';
import { evaluationWhen, formatWhen } from '../format';
import { isMultiEval } from '../multi-eval';
import { ScoreDots } from '../score-dots';
import { SlotSwatch } from '../slot-swatch';
import { newEvaluationUrl } from '../urls';

import classes from './evaluations-layout.module.css';

const EVALUATIONS = '/api/projects/{project_id}/evaluations';

const newestFirst = (evaluations: SchemaEvaluationSummary[]) =>
    evaluations.toSorted((a, b) => (evaluationWhen(b) ?? '').localeCompare(evaluationWhen(a) ?? ''));

/** An evaluation in the rail: its date, scene set, and each model's score (in slot colours, pick order). */
const EvaluationCard = ({ project_id, evaluation }: { project_id: string; evaluation: SchemaEvaluationSummary }) => {
    const evaluation_id = evaluation.id ?? '';
    const isActive = useMatch(paths.project.evaluations.show.pattern)?.params.evaluation_id === evaluation_id;
    const isUnfinished = evaluation.status !== 'finished';
    const next = evaluation.n_scored + 1;
    return (
        <div className={clsx(classes.card, isActive && classes.cardActive)}>
            <NavLink to={paths.project.evaluations.show({ project_id, evaluation_id })} className={classes.cardLink}>
                <span className={classes.cardTitle}>
                    {formatWhen(evaluationWhen(evaluation))}
                    {isMultiEval(evaluation) && <span className={classes.tag}>Multi</span>}
                    {evaluation.finished_early ? (
                        <span className={classes.tag}>Finished early</span>
                    ) : (
                        isUnfinished && <span className={classes.tag}>Unfinished</span>
                    )}
                </span>
                <span className={classes.cardSet}>{evaluation.scene_set_name || evaluation.name}</span>
                {(evaluation.model_scores ?? []).map((score) => {
                    const model =
                        evaluation.models[score.slot] ??
                        evaluation.models.find(({ model_id }) => model_id === score.model_id);
                    const planned = score.planned - score.skipped;
                    const multi = isMultiEval(evaluation);
                    const itemsOk = score.items_succeeded ?? 0;
                    const itemsTotal = score.items_total ?? 0;
                    return (
                        <span key={`${score.model_id}-${score.slot}`} className={classes.cardModel}>
                            <SlotSwatch slot={score.slot} color={model?.color} />
                            <span className={classes.cardModelName}>{model?.name}</span>
                            {multi && itemsTotal > 0 ? (
                                <span aria-label={`${itemsOk}/${itemsTotal} items`}>
                                    {`${itemsOk}/${itemsTotal} items`}
                                </span>
                            ) : (
                                <ScoreDots
                                    successes={score.successes}
                                    n={score.n}
                                    planned={planned}
                                    isFinished={score.n === planned && !evaluation.finished_early}
                                />
                            )}
                        </span>
                    );
                })}
            </NavLink>
            {isActive && isUnfinished && !evaluation.finished_early && (
                <Button variant='accent' href={paths.project.evaluations.run({ project_id, evaluation_id })}>
                    {`Resume · trial ${next} of ${evaluation.n_trials}`}
                </Button>
            )}
        </div>
    );
};

/** The Evaluations tab: the evaluations, newest first, beside the one open. */
export const EvaluationsLayout = () => {
    const { project_id } = useProjectId();
    const { data: evaluations } = $api.useSuspenseQuery('get', EVALUATIONS, { params: { path: { project_id } } });

    return (
        <div className={classes.layout}>
            <nav className={classes.rail} aria-label='Evaluations'>
                <Button variant='secondary' href={newEvaluationUrl(project_id)} width='100%'>
                    <Icon>
                        <Add />
                    </Icon>
                    <Text>New evaluation</Text>
                </Button>
                <div className={classes.list}>
                    {newestFirst(evaluations).map((evaluation) => (
                        <EvaluationCard key={evaluation.id} project_id={project_id} evaluation={evaluation} />
                    ))}
                </div>
            </nav>
            <main className={classes.main}>
                <Suspense fallback={<Loading mode='inline' />}>
                    <Outlet />
                </Suspense>
            </main>
        </div>
    );
};

/** ``/evaluations``: the newest evaluation, or a way to start the first. */
export const EvaluationsIndex = () => {
    const { project_id } = useProjectId();
    const { data: evaluations } = $api.useSuspenseQuery('get', EVALUATIONS, { params: { path: { project_id } } });
    const newest = newestFirst(evaluations)[0];

    if (newest?.id) {
        return <Navigate replace to={paths.project.evaluations.show({ project_id, evaluation_id: newest.id })} />;
    }
    return (
        <Flex direction='column' alignItems='center' justifyContent='center' gap='size-200' height='100%'>
            <Heading level={2} margin={0}>
                No evaluations yet
            </Heading>
            <Button variant='accent' href={newEvaluationUrl(project_id)}>
                New evaluation
            </Button>
        </Flex>
    );
};

/** An evaluation id that names nothing: said plainly, with no other run shown in its place. */
export const EvaluationNotFound = () => {
    const { project_id } = useProjectId();
    const { evaluation_id } = useParams<{ evaluation_id: string }>();
    return (
        <Flex
            direction='column'
            alignItems='center'
            justifyContent='center'
            gap='size-200'
            height='100%'
            data-evaluation-id={evaluation_id}
        >
            <Heading level={2} margin={0}>
                Evaluation not found
            </Heading>
            <Button variant='secondary' href={paths.project.evaluations.index({ project_id })}>
                Evaluations
            </Button>
        </Flex>
    );
};
