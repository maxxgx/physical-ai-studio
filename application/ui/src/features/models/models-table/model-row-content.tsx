import { Fragment } from 'react';

import { ActionButton, Item, Link, TabList, TabPanels, Tabs, Text, View } from '@geti-ui/ui';

import { SchemaEvaluationSummary, SchemaModel, SchemaModelLineage } from '../../../api/openapi-spec';
import { paths } from '../../../paths';
import { useEvaluations } from '../../evaluations/api';
import { evaluationWhen, formatWhen } from '../../evaluations/format';
import { MetricsContent } from '../metrics/metrics';
import { ModelDetails } from '../model-details/model-details';
import { ModelFormats } from '../model-formats/model-formats';
import { ScoreDots } from '../shared/score';

import classes from './model-row-content.module.css';

interface ModelRowContentProps {
    model: SchemaModel;
    /** Every model of the project, to name the ancestors. */
    models?: SchemaModel[];
    lineage?: SchemaModelLineage;
    onShowInLineage?: (modelId: string) => void;
}

/** The ancestors from the root down, then where the root came from (a base, assumed or confirmed). */
const LineagePath = ({
    model,
    models,
    lineage,
    onShowInLineage,
}: Required<Omit<ModelRowContentProps, 'lineage'>> & {
    lineage?: SchemaModelLineage;
}) => {
    const byId = new Map(models.map((candidate) => [candidate.id, candidate]));
    const nodes = new Map((lineage?.nodes ?? []).map((node) => [node.model_id, node]));
    const ancestors: SchemaModel[] = [];
    let current = byId.get(model.parent_model_id ?? '');
    while (current !== undefined && !ancestors.includes(current) && ancestors.length < 50) {
        ancestors.unshift(current);
        current = byId.get(current.parent_model_id ?? '');
    }
    const root = ancestors[0] ?? model;
    const ancestry = nodes.get(root.id ?? '')?.ancestry;
    const base =
        ancestry?.kind === 'base'
            ? `${lineage?.bases.find(({ id }) => id === ancestry.base_id)?.name ?? ancestry.base_id}${
                  ancestry.confirmed ? '' : ' · assumed'
              }`
            : null;
    return (
        <div className={classes.path} aria-label='Lineage'>
            {base && (
                <>
                    <span className={classes.pathBase}>{base}</span>
                    <span aria-hidden>→</span>
                </>
            )}
            {ancestors.map((ancestor) => (
                <Fragment key={ancestor.id}>
                    <ActionButton isQuiet onPress={() => onShowInLineage(ancestor.id ?? '')}>
                        {ancestor.name}
                    </ActionButton>
                    <span aria-hidden>→</span>
                </Fragment>
            ))}
            <span className={classes.pathSelf}>{model.name}</span>
        </div>
    );
};

/** Every evaluation the model was in, newest first, with its score there. */
const ModelEvaluations = ({ model }: { model: SchemaModel }) => {
    const { project_id } = model;
    const { data: evaluations = [] } = useEvaluations(project_id);
    const own = evaluations
        .filter((evaluation) => evaluation.models.some(({ model_id }) => model_id === model.id))
        .toSorted((a, b) => (evaluationWhen(b) ?? '').localeCompare(evaluationWhen(a) ?? ''));
    if (own.length === 0) {
        return <Text UNSAFE_className={classes.muted}>Not evaluated yet</Text>;
    }
    const opponents = (evaluation: SchemaEvaluationSummary) =>
        evaluation.models.filter(({ model_id }) => model_id !== model.id).map(({ name }) => name);
    return (
        <ul className={classes.evaluations} aria-label='Evaluations'>
            {own.map((evaluation) => {
                const score = evaluation.model_scores?.find(({ model_id }) => model_id === model.id);
                const others = opponents(evaluation);
                return (
                    <li key={evaluation.id} className={classes.evaluation}>
                        <Link
                            isQuiet
                            href={paths.project.evaluations.show({ project_id, evaluation_id: evaluation.id ?? '' })}
                        >
                            {formatWhen(evaluationWhen(evaluation))}
                        </Link>
                        <span className={classes.evaluationText}>
                            <span>{others.length ? `vs ${others.join(', ')}` : 'alone'}</span>
                            <span className={classes.muted}>{evaluation.scene_set_name}</span>
                        </span>
                        {score && (
                            <span className={classes.evaluationScore}>
                                <b>
                                    {score.successes}/{score.n}
                                </b>
                                <ScoreDots score={score} />
                            </span>
                        )}
                    </li>
                );
            })}
        </ul>
    );
};

export const ModelRowContent = ({ model, models = [], lineage, onShowInLineage }: ModelRowContentProps) => {
    return (
        <View UNSAFE_className={classes.modelRowContent}>
            <Tabs aria-label={`${model.name} details`}>
                <TabList marginBottom={'size-200'}>
                    <Item key='overview'>Overview</Item>
                    <Item key='model_formats'>Formats</Item>
                    <Item key='metrics'>Metrics</Item>
                    <Item key='training_details'>Training details</Item>
                </TabList>
                <TabPanels>
                    <Item key='overview'>
                        <div className={classes.overview}>
                            <section>
                                <div className={classes.heading}>
                                    <span>Lineage</span>
                                    {onShowInLineage && (
                                        <ActionButton isQuiet onPress={() => onShowInLineage(model.id ?? '')}>
                                            Open in lineage
                                        </ActionButton>
                                    )}
                                </div>
                                <LineagePath
                                    model={model}
                                    models={models}
                                    lineage={lineage}
                                    onShowInLineage={onShowInLineage ?? (() => undefined)}
                                />
                            </section>
                            <section>
                                <div className={classes.heading}>
                                    <span>Evaluations</span>
                                </div>
                                <ModelEvaluations model={model} />
                            </section>
                        </div>
                    </Item>
                    <Item key='model_formats'>
                        <ModelFormats model={model} />
                    </Item>
                    <Item key='metrics'>
                        <MetricsContent modelId={model.id!} />
                    </Item>
                    <Item key='training_details'>
                        <ModelDetails model={model} />
                    </Item>
                </TabPanels>
            </Tabs>
        </View>
    );
};
