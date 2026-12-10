import { Button, Icon, Item, Picker, Text } from '@geti-ui/ui';
import { Add, Edit, Image } from '@geti-ui/ui/icons';

import { $api } from '../../../api/client';
import { SchemaDraftProblem, SchemaScene, SchemaSceneSetChange } from '../../../api/openapi-spec';
import { paths } from '../../../paths';
import { scenePhotoUrl, useSceneSets } from '../api';
import { problemsFor } from './models-card';
import { DraftBody } from './use-evaluation-draft';

import classes from './setup-page.module.css';

const EVALUATION = '/api/projects/{project_id}/evaluations/{evaluation_id}';

/** The scene set editor, which comes back to this setup when it is done. */
export const sceneSetEditorUrl = (
    project_id: string,
    scene_set_id: string,
    returnTo: string,
    defaultPrompt?: string
) => {
    const params = new URLSearchParams({ return: returnTo });
    if (defaultPrompt) {
        params.set('prompt', defaultPrompt);
    }
    return `${paths.project.evaluations.sceneSet({ project_id, scene_set_id })}?${params}`;
};

const SceneCard = ({ project_id, scene, number }: { project_id: string; scene: SchemaScene; number: number }) => (
    <div className={classes.scene}>
        {scene.photo ? (
            <img src={scenePhotoUrl(project_id, scene.photo)} alt='' />
        ) : (
            <span className={classes.scenePhotoEmpty} aria-label='No photo'>
                <Image aria-hidden />
            </span>
        )}
        <div className={classes.sceneText}>
            <span className={classes.sceneName}>
                <span className={classes.sceneNumber}>{number}</span>
                <span>{scene.name || `Scene ${number}`}</span>
            </span>
            <p className={classes.prompt}>“{scene.prompt}”</p>
        </div>
    </div>
);

/** The scenes a run of this setup gets: a reusable set as it is now, or (Run again) an evaluation's own copy. */
export const useDraftScenes = (project_id: string, body: DraftBody) => {
    const { data: sceneSets = [], isPending } = useSceneSets(project_id);
    const source = body.scenes ?? null;
    const snapshotId = source?.source === 'snapshot' ? source.evaluation_id : null;
    const { data: snapshot } = $api.useQuery(
        'get',
        EVALUATION,
        { params: { path: { project_id, evaluation_id: snapshotId ?? '' } } },
        { enabled: snapshotId !== null }
    );
    const set = source?.source === 'set' ? sceneSets.find(({ id }) => id === source.scene_set_id) : undefined;
    const scenes: SchemaScene[] = snapshotId !== null ? (snapshot?.scenes ?? []) : (set?.scenes ?? []);
    return { sceneSets, set, snapshot, scenes, isPending };
};

/** Which scenes Run again uses, when the set changed since that run: as it ran then, or the set as it is now. */
const SnapshotChoice = ({
    change,
    isSnapshot,
    onPick,
}: {
    change: SchemaSceneSetChange;
    isSnapshot: boolean;
    onPick: (snapshot: boolean) => void;
}) => (
    <div className={classes.segment} role='group' aria-label='Scenes from'>
        <button type='button' aria-pressed={isSnapshot} onClick={() => onPick(true)}>
            As run then · {change.as_run}
        </button>
        {change.now !== null && (
            <button type='button' aria-pressed={!isSnapshot} onClick={() => onPick(false)}>
                As it is now · {change.now}
            </button>
        )}
    </div>
);

export const ScenesCard = ({
    project_id,
    body,
    problems,
    update,
    returnTo,
    defaultPrompt,
    change,
    originSetId,
}: {
    project_id: string;
    body: DraftBody;
    problems: SchemaDraftProblem[];
    update: (change: (body: DraftBody) => DraftBody) => void;
    /** This setup's address, for the scene editor to come back to. */
    returnTo: string;
    /** Default prompt from the picked models' training dataset, to prefill new scenes in the editor. */
    defaultPrompt?: string;
    /** Run again: how the set changed since the run this setup copies. */
    change: SchemaSceneSetChange | null;
    /** Run again: the set the copied run's scenes came from. */
    originSetId: string | null;
}) => {
    const { sceneSets, set, scenes } = useDraftScenes(project_id, body);
    const isSnapshot = body.scenes?.source === 'snapshot';
    const shownSetId = set?.id ?? (isSnapshot ? originSetId : null);
    const problem = problemsFor(problems, 'scenes').find((item) => item.code !== 'no_scenes');

    return (
        <section className={classes.card} aria-label='Scenes'>
            <div className={classes.cardHead}>
                <h3 className={classes.cardTitle}>Scenes</h3>
                <Picker
                    aria-label='Scene set'
                    placeholder='Pick a scene set'
                    width='size-3600'
                    items={sceneSets}
                    selectedKey={shownSetId}
                    onSelectionChange={(key) =>
                        key !== null &&
                        update((current) => ({ ...current, scenes: { source: 'set', scene_set_id: String(key) } }))
                    }
                >
                    {(item) => <Item key={item.id}>{item.name}</Item>}
                </Picker>
                <span className={classes.spacer} />
                {shownSetId && (
                    <Button
                        variant='secondary'
                        isQuiet
                        href={sceneSetEditorUrl(project_id, shownSetId, returnTo, defaultPrompt)}
                    >
                        <Icon>
                            <Edit />
                        </Icon>
                        <Text>Edit</Text>
                    </Button>
                )}
                <Button
                    variant='secondary'
                    isQuiet
                    href={sceneSetEditorUrl(project_id, 'new', returnTo, defaultPrompt)}
                >
                    <Icon>
                        <Add />
                    </Icon>
                    <Text>New scene set</Text>
                </Button>
            </div>
            {change?.changed && body.clone_of && (
                <SnapshotChoice
                    change={change}
                    isSnapshot={isSnapshot}
                    onPick={(snapshot) =>
                        update((current) => ({
                            ...current,
                            scenes:
                                snapshot || originSetId === null
                                    ? { source: 'snapshot', evaluation_id: current.clone_of ?? '' }
                                    : { source: 'set', scene_set_id: originSetId },
                        }))
                    }
                />
            )}
            {problem && <span className={classes.problem}>{problem.message}</span>}
            <div className={classes.scenes}>
                {scenes.map((scene, index) => (
                    <SceneCard key={scene.id} project_id={project_id} scene={scene} number={index + 1} />
                ))}
            </div>
        </section>
    );
};
