import { ReactNode, useEffect, useState } from 'react';

import {
    ActionButton,
    Button,
    Divider,
    Flex,
    Heading,
    Item,
    NumberField,
    Picker,
    Radio,
    RadioGroup,
    Text,
    TextArea,
    TextField,
    toast,
    View,
} from '@geti-ui/ui';
import { Add, ChevronDownLight, ChevronRightSmallLight, Edit } from '@geti-ui/ui/icons';

import { $api } from '../../../api/client';
import { SchemaModel, SchemaSceneSet, SchemaSessionState } from '../../../api/openapi-spec';
import { getEffectiveBindings } from '../../hotkeys/key-combo';
import { useProjectId } from '../../projects/use-project';
import { failureOf, useRuntimeSession } from '../../runtime-session/runtime-session-provider';
import { useInferenceSettings } from '../../runtime-session/workspace/inference-settings';
import { errorMessage, useEvaluations, useSceneSets } from '../api';
import { useEvaluationContext } from '../evaluation-context';
import { ScenePhoto } from '../scene-photo';
import { ScheduleOrder } from '../schedule';
import { LabelDraft, LabelSetup, toLabelWrites, useLabelSuggestions, whyLabelsInvalid } from './label-setup';
import { defaultChoice, MAX_MODELS, ModelChoice, ModelChoices } from './model-choices';
import { SceneSetEditor } from './scene-set-editor';
import { SchedulePreview } from './schedule-preview';

import classes from './setup.module.css';

export const SCORING_RULE =
    'Each trial ends Success (S) or Fail (F); running out of time is Fail. Abort (Esc) only when the trial was ' +
    'not a valid test: it is not scored and runs again.';

const SUMMARY_SCENES = 3;

const today = () => {
    const now = new Date();
    const pad = (value: number) => String(value).padStart(2, '0');
    const date = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
    return `${date} ${pad(now.getHours())}.${pad(now.getMinutes())}`;
};

export interface SetupInput {
    state: SchemaSessionState | null;
    environmentFailure: string | null;
    sceneSet: SchemaSceneSet | undefined;
    models: ModelChoice[];
    datasetName: string;
    timeLimit: number;
    isEditing: boolean;
    /** Why the labels cannot be saved, if they cannot. */
    labelsProblem?: string | null;
}

/** Why the evaluation cannot be prepared yet, or ``null`` when it can. */
export const whyNotPreparable = ({
    state,
    environmentFailure,
    sceneSet,
    models,
    datasetName,
    timeLimit,
    isEditing,
    labelsProblem = null,
}: SetupInput): string | null => {
    if (state === null) {
        return 'Connecting to the robot…';
    }
    if (state.environment == null) {
        return 'Load an environment first.';
    }
    if (environmentFailure !== null) {
        return `The environment failed: ${environmentFailure}`;
    }
    if (state.environment.environment_id == null) {
        return 'Load a saved environment: the evaluation records which one it ran on.';
    }
    if (isEditing) {
        return 'Save the scene set first.';
    }
    if (sceneSet === undefined) {
        return 'Pick or create a scene set.';
    }
    if (sceneSet.scenes.length === 0) {
        return 'The scene set has no scenes.';
    }
    if (models.length === 0) {
        return 'Add the models to compare.';
    }
    if (models.length > MAX_MODELS) {
        return `Compare at most ${MAX_MODELS} models.`;
    }
    if (!(timeLimit > 0)) {
        return 'Set a time limit.';
    }
    if (labelsProblem !== null) {
        return labelsProblem;
    }
    if (datasetName.trim() === '') {
        return 'Name the recording dataset.';
    }
    return null;
};

const Section = ({ title, aside, children }: { title: string; aside?: ReactNode; children: ReactNode }) => (
    <section className={classes.section} aria-label={title}>
        <Flex alignItems='baseline' justifyContent='space-between' marginBottom='size-100'>
            <Heading level={4} margin={0} UNSAFE_className={classes.sectionTitle}>
                {title}
            </Heading>
            {aside}
        </Flex>
        {children}
    </section>
);

/** First visit: nothing to evaluate on yet. */
const NoSceneSets = ({ onCreate }: { onCreate: () => void }) => (
    <View UNSAFE_className={classes.empty}>
        <Flex direction='column' gap='size-100' alignItems='start'>
            <Heading level={3} margin={0}>
                No scene sets yet
            </Heading>
            <Text>Save a reference photo and task so every model starts from the same scene.</Text>
            <Button variant='accent' onPress={onCreate} marginTop='size-100'>
                Create scene set
            </Button>
        </Flex>
    </View>
);

/** The scenes of the picked set, each with its reference photo. */
const SceneSummary = ({ project_id, sceneSet }: { project_id: string; sceneSet: SchemaSceneSet }) => {
    const [showAll, setShowAll] = useState(false);
    const shown = showAll ? sceneSet.scenes : sceneSet.scenes.slice(0, SUMMARY_SCENES);
    const hidden = sceneSet.scenes.length - shown.length;

    return (
        <Flex direction='column' gap='size-75'>
            <ul className={classes.sceneList}>
                {shown.map((scene, index) => (
                    <li key={scene.id ?? index} className={classes.sceneListItem}>
                        <div className={classes.sceneThumb}>
                            <ScenePhoto project_id={project_id} photo={scene.photo ?? null} alt={scene.name} />
                        </div>
                        <div className={classes.sceneListText}>
                            <span className={classes.sceneListName}>{scene.name}</span>
                            <span className={classes.sceneListPrompt}>“{scene.prompt}”</span>
                        </div>
                    </li>
                ))}
            </ul>
            {(hidden > 0 || showAll) && (
                <Flex>
                    <Button variant='secondary' isQuiet onPress={() => setShowAll(!showAll)}>
                        {showAll ? 'Show fewer' : `Show all ${sceneSet.scenes.length} scenes`}
                    </Button>
                </Flex>
            )}
        </Flex>
    );
};

/** Earlier evaluations of the project, to resume or read. */
const RecentEvaluations = ({ project_id }: { project_id: string }) => {
    const { data: evaluations = [] } = useEvaluations(project_id);
    const { setEvaluationId, setResultsOpen } = useEvaluationContext();
    const recent = evaluations.toSorted((a, b) => (b.created_at ?? '').localeCompare(a.created_at ?? '')).slice(0, 4);

    if (recent.length === 0) {
        return null;
    }
    return (
        <Section title='Recent evaluations'>
            <Flex direction='column' gap='size-50'>
                {recent.map((evaluation) => (
                    <Flex key={evaluation.id} alignItems='center' justifyContent='space-between' gap='size-100'>
                        <Flex direction='column' minWidth={0}>
                            <Text UNSAFE_className={classes.ellipsis}>{evaluation.name}</Text>
                            <Text UNSAFE_className={classes.hint}>
                                {evaluation.n_scored} of {evaluation.n_trials} trials saved
                            </Text>
                        </Flex>
                        <Button
                            variant='secondary'
                            onPress={() => {
                                setEvaluationId(evaluation.id ?? null);
                                setResultsOpen(evaluation.status === 'finished');
                            }}
                        >
                            {evaluation.status === 'finished' ? 'Results' : 'Resume'}
                        </Button>
                    </Flex>
                ))}
            </Flex>
        </Section>
    );
};

/**
 * Evaluation setup: the scene set (picked, or created inline), the models, the schedule, the scoring rule and
 * where the trials are recorded. Preparing snapshots it all and loads trial 1; it hands nothing to a model.
 */
export const EvaluationSetup = () => {
    const { project_id } = useProjectId();
    const { state, statuses } = useRuntimeSession();
    const { setEvaluationId, preselectedModelId } = useEvaluationContext();
    const { mode, hz, threshold } = useInferenceSettings();
    const { data: sceneSets, isPending: isLoadingSets } = useSceneSets(project_id);
    const { data: models = [] } = $api.useQuery('get', '/api/projects/{project_id}/models', {
        params: { path: { project_id } },
    });

    const [sceneSetId, setSceneSetId] = useState<string | null>(null);
    const [editing, setEditing] = useState<'new' | 'edit' | null>(null);
    const [choices, setChoices] = useState<ModelChoice[]>([]);
    const [trialsPerScene, setTrialsPerScene] = useState(1);
    const [order, setOrder] = useState<ScheduleOrder>('blocked');
    const [timeLimit, setTimeLimit] = useState(60);
    const [datasetName, setDatasetName] = useState('');
    const [datasetNameEdited, setDatasetNameEdited] = useState(false);
    const [operator, setOperator] = useState('');
    const [notes, setNotes] = useState('');
    const [showRunSettings, setShowRunSettings] = useState(false);
    const [labels, setLabels] = useState<LabelDraft[]>([]);
    const { data: suggestions = [] } = useLabelSuggestions(project_id);
    const { data: settings } = $api.useQuery('get', '/api/settings');
    const bindings = getEffectiveBindings(settings?.hotkeys.bindings);

    const sceneSet = sceneSets?.find(({ id }) => id === sceneSetId) ?? (editing ? undefined : sceneSets?.at(0));

    // The model the Models page asked to evaluate, once its details arrive.
    const [preselected, setPreselected] = useState(false);
    useEffect(() => {
        const model = models.find(({ id }) => id === preselectedModelId);
        if (!preselected && model !== undefined && model.available_backends.length > 0) {
            setPreselected(true);
            setChoices((previous) =>
                previous.some((choice) => choice.model_id === model.id) ? previous : [defaultChoice(model), ...previous]
            );
        }
    }, [models, preselectedModelId, preselected]);

    const suggestedName = `Eval · ${sceneSet?.name ?? 'scene set'} · ${today()}`;
    const shownDatasetName = datasetNameEdited ? datasetName : suggestedName;

    const createDataset = $api.useMutation('post', '/api/dataset');
    const createEvaluation = $api.useMutation('post', '/api/projects/{project_id}/evaluations', {
        meta: {
            invalidates: [['get', '/api/projects/{project_id}/evaluations', { params: { path: { project_id } } }]],
        },
    });
    const isPreparing = createDataset.isPending || createEvaluation.isPending;

    const notReady = whyNotPreparable({
        state,
        environmentFailure: failureOf(statuses, 'environment'),
        sceneSet,
        models: choices,
        datasetName: shownDatasetName,
        timeLimit,
        isEditing: editing !== null,
        labelsProblem: whyLabelsInvalid(labels, bindings),
    });

    const sceneCount = sceneSet?.scenes.length ?? 0;
    const total = choices.length * sceneCount * trialsPerScene;

    const prepare = async () => {
        const environment_id = state?.environment?.environment_id;
        if (notReady !== null || sceneSet?.id === undefined || environment_id == null) {
            return;
        }
        try {
            const dataset = await createDataset.mutateAsync({
                body: {
                    name: shownDatasetName.trim(),
                    default_task: sceneSet.scenes[0]?.prompt ?? '',
                    project_id,
                    environment_id,
                    kind: 'training',
                    origin: null,
                    read_only: false,
                },
            });
            const evaluation = await createEvaluation.mutateAsync({
                params: { path: { project_id } },
                body: {
                    name: `${sceneSet.name} · ${today()}`,
                    scene_set_id: sceneSet.id,
                    models: choices.map(({ model_id, backend, device }) => ({
                        model_id,
                        backend,
                        device,
                        variant: 'original',
                        name: '',
                    })),
                    trials_per_scene: trialsPerScene,
                    order,
                    time_limit_s: timeLimit,
                    labels: toLabelWrites(labels),
                    control: { hz, execution: { mode, request_threshold: threshold }, grace_s: 3 },
                    after_trial: 'teleop',
                    environment_id,
                    dataset_id: dataset.id ?? '',
                    operator,
                    notes,
                },
            });
            setEvaluationId(evaluation.id ?? null);
        } catch (error) {
            toast.negative(errorMessage(error, 'Could not prepare the evaluation.'));
        }
    };

    const onSaved = (saved: SchemaSceneSet) => {
        setSceneSetId(saved.id ?? null);
        setEditing(null);
    };

    if (editing !== null) {
        return (
            <Flex direction='column' gap='size-200'>
                <SceneSetEditor
                    project_id={project_id}
                    initial={editing === 'edit' ? (sceneSet ?? null) : null}
                    onSaved={onSaved}
                    onCancel={() => setEditing(null)}
                />
            </Flex>
        );
    }

    if (!isLoadingSets && (sceneSets ?? []).length === 0) {
        return (
            <Flex direction='column' gap='size-200'>
                <NoSceneSets onCreate={() => setEditing('new')} />
                <RecentEvaluations project_id={project_id} />
            </Flex>
        );
    }

    return (
        <div className={classes.setup}>
            <Heading level={3} margin={0}>
                Evaluation setup
            </Heading>
            <Section
                title='Scene set'
                aside={
                    <Flex gap='size-50'>
                        {sceneSet && (
                            <Button variant='secondary' isQuiet onPress={() => setEditing('edit')}>
                                <Edit />
                                <Text>Edit</Text>
                            </Button>
                        )}
                        <Button variant='secondary' isQuiet onPress={() => setEditing('new')}>
                            <Add />
                            <Text>Create scene set</Text>
                        </Button>
                    </Flex>
                }
            >
                <Flex direction='column' gap='size-100'>
                    <Picker
                        aria-label='Scene set'
                        width='100%'
                        items={sceneSets ?? []}
                        selectedKey={sceneSet?.id ?? null}
                        onSelectionChange={(key) => key !== null && setSceneSetId(String(key))}
                    >
                        {(item) => (
                            <Item key={item.id} textValue={item.name}>
                                {`${item.name} · ${item.scenes.length} scene${item.scenes.length === 1 ? '' : 's'}`}
                            </Item>
                        )}
                    </Picker>
                    {sceneSet && <SceneSummary project_id={project_id} sceneSet={sceneSet} />}
                </Flex>
            </Section>
            <Divider size='S' />
            <Section title='Models' aside={<Text UNSAFE_className={classes.hint}>Compare 2–{MAX_MODELS}</Text>}>
                <ModelChoices models={models as SchemaModel[]} choices={choices} onChange={setChoices} />
            </Section>
            <Divider size='S' />
            <Section title='Schedule'>
                <Flex direction='column' gap='size-150'>
                    <NumberField
                        label='Trials per model per scene'
                        width='100%'
                        minValue={1}
                        maxValue={20}
                        value={trialsPerScene}
                        onChange={(value) => setTrialsPerScene(Number.isFinite(value) ? value : 1)}
                    />
                    <RadioGroup
                        label='Order'
                        value={order}
                        onChange={(value) => setOrder(value as ScheduleOrder)}
                        orientation='horizontal'
                    >
                        <Radio value='blocked'>Blocked by model</Radio>
                        <Radio value='abba'>Counterbalanced (ABBA)</Radio>
                    </RadioGroup>
                    <SchedulePreview
                        sceneNames={sceneSet?.scenes.map(({ name }) => name) ?? []}
                        modelCount={choices.length}
                        trialsPerScene={trialsPerScene}
                        order={order}
                    />
                </Flex>
            </Section>
            <Divider size='S' />
            <Section title='Scoring'>
                <Flex direction='column' gap='size-150'>
                    <NumberField
                        label='Time limit'
                        width='100%'
                        minValue={5}
                        maxValue={600}
                        step={5}
                        value={timeLimit}
                        onChange={setTimeLimit}
                        formatOptions={{ style: 'unit', unit: 'second', unitDisplay: 'short' }}
                    />
                    <Text UNSAFE_className={classes.rule}>{SCORING_RULE}</Text>
                </Flex>
            </Section>
            <Divider size='S' />
            <Section
                title='Labels for this evaluation'
                aside={<Text UNSAFE_className={classes.hint}>Optional · tap during a trial</Text>}
            >
                <LabelSetup labels={labels} onChange={setLabels} suggestions={suggestions} bindings={bindings} />
            </Section>
            <Divider size='S' />
            <Section title='Recording'>
                <Flex direction='column' gap='size-150'>
                    <TextField
                        label='New evaluation dataset'
                        width='100%'
                        value={shownDatasetName}
                        onChange={(value) => {
                            setDatasetNameEdited(true);
                            setDatasetName(value);
                        }}
                        description='Every trial is recorded as one episode, with its prompt as the task.'
                    />
                    <Flex>
                        <ActionButton
                            isQuiet
                            aria-expanded={showRunSettings}
                            onPress={() => setShowRunSettings(!showRunSettings)}
                        >
                            {showRunSettings ? <ChevronDownLight /> : <ChevronRightSmallLight />}
                            <Text>Run settings</Text>
                        </ActionButton>
                    </Flex>
                    {showRunSettings && (
                        <Flex direction='column' gap='size-150'>
                            <Text UNSAFE_className={classes.hint}>
                                {`From Inference: ${mode === 'sync' ? 'synchronous' : 'asynchronous'} execution`}
                                {` · ${hz} Hz · next chunk at ${Math.round(threshold * 100)}% · 3 s ease-in`}
                            </Text>
                            <TextField label='Operator' width='100%' value={operator} onChange={setOperator} />
                            <TextArea label='Setup notes' width='100%' value={notes} onChange={setNotes} />
                        </Flex>
                    )}
                </Flex>
            </Section>
            <RecentEvaluations project_id={project_id} />
            <div className={classes.footer}>
                <Text UNSAFE_className={classes.footerCount}>
                    {choices.length} model{choices.length === 1 ? '' : 's'} × {sceneCount} scene
                    {sceneCount === 1 ? '' : 's'} × {trialsPerScene} repeat{trialsPerScene === 1 ? '' : 's'} ={' '}
                    <strong>
                        {total} trial{total === 1 ? '' : 's'}
                    </strong>
                </Text>
                <Button
                    variant='accent'
                    isPending={isPreparing}
                    isDisabled={notReady !== null}
                    onPress={() => void prepare()}
                    aria-describedby={notReady !== null ? 'why-not-preparable' : undefined}
                >
                    Prepare evaluation
                </Button>
                {notReady !== null && (
                    <Text id='why-not-preparable' UNSAFE_className={classes.hint}>
                        {notReady}
                    </Text>
                )}
            </div>
        </div>
    );
};
