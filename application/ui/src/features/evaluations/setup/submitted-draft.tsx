import { Button, Icon, Text } from '@geti-ui/ui';
import { Checkmark, Copy } from '@geti-ui/ui/icons';

import { $api } from '../../../api/client';
import { SchemaModel } from '../../../api/openapi-spec';
import { paths } from '../../../paths';
import { useProjectId } from '../../projects/use-project';
import { useEvaluation } from '../api';
import { evaluationWhen, formatWhen } from '../format';
import { ORDER_LABELS } from '../schedule';
import { backendLabel, executionModeShort } from './models-card';
import { useDraftScenes } from './scenes-card';
import { deviceSelection } from './summary-card';
import { DraftBody } from './use-evaluation-draft';

import classes from './setup-page.module.css';

/**
 * A draft Start already used, as text: nothing on it can be changed (no field to focus, so no key changes anything).
 * Open goes to the evaluation it became; Duplicate starts a copy under a new id.
 */
export const SubmittedDraft = ({
    body,
    models,
    evaluationId,
    onDuplicate,
}: {
    body: DraftBody;
    models: SchemaModel[];
    /** The evaluation it became; ``null`` when that evaluation was deleted since (the draft stays used). */
    evaluationId: string | null;
    onDuplicate: () => void;
}) => {
    const { project_id } = useProjectId();
    const { data: evaluation } = useEvaluation(project_id, evaluationId);
    const isGone = evaluationId === null;
    const { data: environments = [] } = $api.useQuery('get', '/api/projects/{project_id}/environments', {
        params: { path: { project_id } },
    });
    const { set, scenes } = useDraftScenes(project_id, body);
    const when = formatWhen(evaluation ? evaluationWhen(evaluation) : null);
    const device = deviceSelection(body);

    return (
        <>
            <div className={classes.submitted} role='status'>
                <Checkmark aria-hidden />
                {isGone ? (
                    <Text>Already used</Text>
                ) : (
                    <Text>
                        Started as <b>{when}</b>
                    </Text>
                )}
                <span className={classes.spacer} />
                {evaluationId !== null && (
                    <Button
                        variant='secondary'
                        href={paths.project.evaluations.run({ project_id, evaluation_id: evaluationId })}
                    >
                        Open
                    </Button>
                )}
                <Button variant='accent' onPress={onDuplicate}>
                    <Icon>
                        <Copy />
                    </Icon>
                    <Text>Duplicate</Text>
                </Button>
            </div>
            <section className={classes.card} aria-label='Setup'>
                <dl className={classes.facts}>
                    <dt>Models</dt>
                    <dd>
                        {(body.models ?? [])
                            .map(({ model_id, backend, execution }) => {
                                const name = models.find((model) => model.id === model_id)?.name ?? model_id;
                                const mode = execution ? ` · ${executionModeShort(execution.mode)}` : '';
                                return `${name} · ${backendLabel(backend)}${mode}`;
                            })
                            .join(', ')}
                    </dd>
                    <dt>Scenes</dt>
                    <dd>{`${evaluation?.scene_set_name ?? set?.name ?? '—'} · ${scenes.length}`}</dd>
                    <dt>Robot</dt>
                    <dd>{environments.find(({ id }) => id === body.environment_id)?.name ?? '—'}</dd>
                    <dt>Trials per scene</dt>
                    <dd>{body.trials_per_scene ?? 1}</dd>
                    <dt>Time limit</dt>
                    <dd>{body.time_limit_s ? `${body.time_limit_s} s` : '—'}</dd>
                    <dt>Order</dt>
                    <dd>{ORDER_LABELS[body.order ?? 'blocked']}</dd>
                    <dt>Device</dt>
                    <dd>{device === 'mixed' ? 'Mixed' : device === 'auto' ? 'Auto' : device}</dd>
                    <dt>Execution</dt>
                    <dd>
                        {body.control?.execution?.mode === 'rtc'
                            ? `RTC (horizon ${body.control.execution.execution_horizon ?? 25}, weight ${
                                  body.control.execution.max_guidance_weight ?? 5
                              }, latency ${
                                  body.control.execution.initial_latency_s != null
                                      ? `${body.control.execution.initial_latency_s} s`
                                      : 'auto'
                              })`
                            : body.control?.execution?.mode === 'async'
                              ? `Asynchronous (threshold ${body.control.execution.request_threshold ?? 0.5})`
                              : 'Synchronous'}
                    </dd>
                    <dt>Labels</dt>
                    <dd>
                        {(body.labels ?? []).length
                            ? (body.labels ?? [])
                                  .map(({ name, key }) => (key ? `${name} (${key.toUpperCase()})` : name))
                                  .join(', ')
                            : '—'}
                    </dd>
                </dl>
            </section>
        </>
    );
};
