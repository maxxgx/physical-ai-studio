import { Suspense } from 'react';

import { Button, Flex, Heading, Loading, Text } from '@geti-ui/ui';
import { Add } from '@geti-ui/ui/icons';
import { clsx } from 'clsx';
import { Navigate, NavLink, Outlet, useParams } from 'react-router';

import { $api } from '../../../api/client';
import { SchemaEvaluationSummary } from '../../../api/openapi-spec';
import { paths } from '../../../paths';
import { useProjectId } from '../../projects/use-project';
import { evaluationWhen, formatWhen } from '../format';
import { newEvaluationUrl } from '../urls';

import classes from './evaluations-layout.module.css';

const EVALUATIONS = '/api/projects/{project_id}/evaluations';

const newestFirst = (evaluations: SchemaEvaluationSummary[]) =>
    evaluations.toSorted((a, b) => (evaluationWhen(b) ?? '').localeCompare(evaluationWhen(a) ?? ''));

const EvaluationCard = ({ project_id, evaluation }: { project_id: string; evaluation: SchemaEvaluationSummary }) => (
    <NavLink
        to={paths.project.evaluations.show({ project_id, evaluation_id: evaluation.id ?? '' })}
        className={({ isActive }) => clsx(classes.card, isActive && classes.cardActive)}
    >
        <span className={classes.cardTitle}>{formatWhen(evaluationWhen(evaluation))}</span>
        <span className={classes.cardSet}>{evaluation.name}</span>
        {evaluation.models.map((model) => (
            <span key={model.model_id} className={classes.cardModel}>
                {model.name}
            </span>
        ))}
    </NavLink>
);

/** The Evaluations tab: the evaluations, newest first, beside the one open. */
export const EvaluationsLayout = () => {
    const { project_id } = useProjectId();
    const { data: evaluations } = $api.useSuspenseQuery('get', EVALUATIONS, { params: { path: { project_id } } });

    return (
        <div className={classes.layout}>
            <nav className={classes.rail} aria-label='Evaluations'>
                <Button variant='secondary' href={newEvaluationUrl(project_id)} width='100%'>
                    <Add />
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
