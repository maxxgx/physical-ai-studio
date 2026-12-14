import { RefObject, useEffect, useRef, useState } from 'react';

import {
    ActionButton,
    AlertDialog,
    Button,
    DialogContainer,
    Icon,
    Item,
    Loading,
    Picker,
    Text,
    TextArea,
    TextField,
    toast,
    Tooltip,
    TooltipTrigger,
} from '@geti-ui/ui';
import { Add, Copy, DeleteOutline, Edit, Image, Refresh } from '@geti-ui/ui/icons';
import { clsx } from 'clsx';
import { useNavigate, useParams, useSearchParams } from 'react-router';

import { $api } from '../../../api/client';
import { SchemaSceneSet } from '../../../api/openapi-spec';
import { paths } from '../../../paths';
import { AlignmentControls } from '../../camera-alignment';
import { useProjectId } from '../../projects/use-project';
import { CameraCell } from '../../runtime-session/cells/camera-cell';
import { useRuntimeSession } from '../../runtime-session/runtime-session-provider';
import { errorMessage, scenePhotoUrl, sceneSetInvalidates } from '../api';
import { cameraPhoto, frameReference, sceneCameras, useSceneAlignment } from '../scene-camera';
import { useWorkspaceRobot, WorkspaceHeader } from '../workspace/evaluate-workspace';
import {
    emptyScene,
    sameAs,
    SceneDraft,
    sceneLabel,
    SceneSetDraft,
    toDraft,
    toWrite,
    whyNotSavable,
} from './scene-set-model';

import classes from './scene-set-page.module.css';

const CAPTURE = '/api/projects/{project_id}/scene-photos/capture';

/** Where Back and Save go: the setup that opened the editor, else the Evaluations tab. */
const useReturnTo = () => {
    const { project_id } = useProjectId();
    const [search] = useSearchParams();
    const returnTo = search.get('return');
    // Only a path in this app: never a link elsewhere.
    return returnTo?.startsWith('/') && !returnTo.startsWith('//')
        ? returnTo
        : paths.project.evaluations.index({ project_id });
};

/** The setup comes back with the set just saved picked (``set=``); anywhere else just comes back. */
const withSavedSet = (returnTo: string, scene_set_id: string) => {
    const [path, query = ''] = returnTo.split('?');
    const search = new URLSearchParams(query);
    if (search.has('draft') || search.has('edit')) {
        search.set('set', scene_set_id);
    }
    const next = search.toString();
    return next === '' ? path : `${path}?${next}`;
};

/** The robot the session drives: prominent bordered picker so environment selection is unmistakable. */
const RobotPill = () => {
    const { project_id } = useProjectId();
    const { environmentId, setEnvironmentId } = useWorkspaceRobot();
    const { state } = useRuntimeSession();
    const { data: environments = [] } = $api.useQuery('get', '/api/projects/{project_id}/environments', {
        params: { path: { project_id } },
    });
    return (
        <span className={classes.robot} data-empty={!environmentId}>
            <span className={classes.dot} data-state={state?.environment ? 'on' : 'off'} aria-hidden />
            <span className={classes.robotLabel}>Environment</span>
            <Picker
                aria-label='Robot'
                width='size-2400'
                placeholder='Pick a robot'
                items={environments}
                selectedKey={environmentId}
                onSelectionChange={(key) => key !== null && setEnvironmentId(String(key))}
            >
                {(environment) => <Item key={environment.id}>{environment.name}</Item>}
            </Picker>
        </span>
    );
};

const SceneList = ({
    project_id,
    scenes,
    selected,
    onSelect,
    onAdd,
}: {
    project_id: string;
    scenes: SceneDraft[];
    selected: number;
    onSelect: (index: number) => void;
    onAdd: () => void;
}) => (
    <aside className={clsx(classes.card, classes.list)} aria-label='Scenes'>
        {scenes.map((scene, index) => {
            const repeat = sameAs(scenes, index);
            return (
                <button
                    key={scene.id}
                    type='button'
                    className={classes.item}
                    aria-current={index === selected}
                    onClick={() => onSelect(index)}
                >
                    <span className={classes.number}>{index + 1}</span>
                    {scene.photo ? (
                        <img className={classes.thumb} src={scenePhotoUrl(project_id, scene.photo)} alt='' />
                    ) : (
                        <span className={classes.thumb} aria-hidden>
                            <Image />
                        </span>
                    )}
                    <span className={classes.itemText}>
                        <b>{sceneLabel(scene, index)}</b>
                        <span className={scene.prompt ? classes.itemPrompt : classes.missing}>
                            {scene.prompt || 'No model prompt'}
                        </span>
                        {repeat >= 0 && <span className={classes.same}>Same as scene {repeat + 1}</span>}
                    </span>
                </button>
            );
        })}
        <button type='button' className={classes.add} onClick={onAdd}>
            <Icon>
                <Add />
            </Icon>
            <Text>Add scene</Text>
        </button>
    </aside>
);

/** The scene's photo, or the live camera, with the edges of its own frame of the photo over it (to retake it alike). */
const PhotoView = ({
    project_id,
    scene,
    index,
    cameraKey,
    onCamera,
    canCapture,
    isCapturing,
    onCapture,
}: {
    project_id: string;
    scene: SceneDraft | undefined;
    index: number;
    cameraKey: string | null;
    onCamera: (key: string) => void;
    canCapture: boolean;
    isCapturing: boolean;
    onCapture: () => void;
}) => {
    const { state } = useRuntimeSession();
    const cameras = state?.environment?.cameras ?? [];
    const camera = cameras.find(({ key }) => key === cameraKey) ?? cameras[0];
    const [mode, setMode] = useState<'photo' | 'live'>('photo');
    const isLive = mode === 'live' && camera !== undefined;
    const alignment = useSceneAlignment(project_id);
    const frame = camera
        ? cameraPhoto(scene, camera.key, camera === sceneCameras(cameras, scene?.photo_camera).main)
        : null;
    const name = sceneLabel(scene ?? { name: '' }, index);
    const displayCamera = camera?.name || camera?.key || '';
    const reference = frameReference(
        project_id,
        frame,
        `${name} · ${displayCamera}`,
        alignment.visible,
        alignment.settings
    );

    return (
        <section className={clsx(classes.card, classes.center)} aria-label='Photo'>
            <div className={classes.tools}>
                <div className={classes.segment} role='group' aria-label='View'>
                    <button type='button' aria-pressed={!isLive} onClick={() => setMode('photo')}>
                        Photo
                    </button>
                    <button
                        type='button'
                        aria-pressed={isLive}
                        disabled={camera === undefined}
                        onClick={() => setMode('live')}
                    >
                        Live
                    </button>
                </div>
                <Picker
                    aria-label='Camera'
                    width='size-2000'
                    items={cameras}
                    selectedKey={camera?.key ?? null}
                    isDisabled={cameras.length === 0}
                    onSelectionChange={(key) => key !== null && onCamera(String(key))}
                >
                    {(item) => <Item key={item.key}>{item.name || item.key}</Item>}
                </Picker>
                {isLive && reference && (
                    <AlignmentControls
                        projectId={project_id}
                        camera={displayCamera}
                        cameraKey={camera.key}
                        alignment={alignment}
                        reference={reference}
                    />
                )}
                <span className={classes.spacer} />
                {scene && (
                    <Button variant='secondary' isDisabled={!canCapture} isPending={isCapturing} onPress={onCapture}>
                        <Icon>
                            <Refresh />
                        </Icon>
                        <Text>{scene.photo ? 'Retake' : 'Take photo'}</Text>
                    </Button>
                )}
            </div>
            <div className={classes.frame}>
                {isLive && camera.camera_id ? (
                    <CameraCell camera_id={camera.camera_id} reference={reference} />
                ) : scene?.photo ? (
                    <img src={scenePhotoUrl(project_id, scene.photo)} alt={`Scene ${index + 1}`} />
                ) : (
                    <span className={classes.noPhoto}>
                        <Image />
                        No photo
                    </span>
                )}
            </div>
        </section>
    );
};

const SceneForm = ({
    project_id,
    scene,
    index,
    hasCamera,
    canCapture,
    onChange,
    onDuplicate,
    onDelete,
    onPose,
    onCapture,
    promptRef,
}: {
    project_id: string;
    scene: SceneDraft;
    index: number;
    hasCamera: boolean;
    canCapture: boolean;
    onChange: (scene: SceneDraft) => void;
    onDuplicate: () => void;
    onDelete: () => void;
    onPose: () => void;
    onCapture: () => void;
    promptRef: RefObject<HTMLElement | null>;
}) => (
    <aside ref={promptRef} className={clsx(classes.card, classes.form)} aria-label='Scene'>
        <div className={classes.formHead}>
            <span className={clsx(classes.number, classes.numberOn)}>{index + 1}</span>
            <h3 className={classes.formTitle}>{sceneLabel(scene, index)}</h3>
            <TooltipTrigger>
                <ActionButton isQuiet aria-label='Duplicate scene' onPress={onDuplicate}>
                    <Copy />
                </ActionButton>
                <Tooltip>Duplicate</Tooltip>
            </TooltipTrigger>
            <TooltipTrigger>
                <ActionButton isQuiet aria-label='Delete scene' onPress={onDelete}>
                    <DeleteOutline />
                </ActionButton>
                <Tooltip>Delete</Tooltip>
            </TooltipTrigger>
        </div>
        <TextArea
            label='Model prompt'
            isRequired
            necessityIndicator='icon'
            width='100%'
            value={scene.prompt}
            onChange={(prompt) => onChange({ ...scene, prompt })}
        />
        <TextField
            label='Name'
            width='100%'
            placeholder={`Scene ${index + 1}`}
            value={scene.name}
            onChange={(name) => onChange({ ...scene, name })}
        />
        <div>
            <span className={classes.fieldLabel}>Start</span>
            <div className={classes.start}>
                {scene.start?.joints ? (
                    <span className={classes.pill} title='Arm joints'>
                        Start pose saved
                    </span>
                ) : (
                    <span className={classes.muted}>No start pose</span>
                )}
                <Button variant='secondary' isQuiet isDisabled={!canCapture} onPress={onPose}>
                    {scene.start?.joints ? 'Replace with current pose' : 'Save current pose'}
                </Button>
            </div>
        </div>
        {!hasCamera && (
            <div>
                <span className={classes.fieldLabel}>Photo</span>
                <div className={classes.smallPhoto}>
                    {scene.photo ? (
                        <img src={scenePhotoUrl(project_id, scene.photo)} alt={`Scene ${index + 1}`} />
                    ) : (
                        <span className={classes.noPhoto}>
                            <Image />
                        </span>
                    )}
                </div>
                {canCapture && (
                    <Button variant='secondary' isQuiet onPress={onCapture}>
                        {scene.photo ? 'Retake' : 'Take photo'}
                    </Button>
                )}
            </div>
        )}
    </aside>
);

/**
 * Default prompt for new scenes: explicit ``?prompt=`` from Setup (the chosen model's training dataset),
 * else the loaded session model's training dataset, else empty.
 */
const useDefaultScenePrompt = (): string => {
    const [search] = useSearchParams();
    const fromUrl = search.get('prompt')?.trim() ?? '';
    const { state } = useRuntimeSession();
    const sessionModelId = state?.model?.model_id;
    const { data: model } = $api.useQuery(
        'get',
        '/api/models/{model_id}',
        { params: { path: { model_id: sessionModelId ?? '' } } },
        { enabled: fromUrl === '' && sessionModelId !== undefined }
    );
    const datasetId = model?.model.dataset_id ?? undefined;
    const { data: dataset } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}',
        { params: { path: { dataset_id: datasetId ?? '' } } },
        { enabled: fromUrl === '' && datasetId !== undefined }
    );
    return fromUrl || (dataset?.default_task?.trim() ?? '');
};

const SceneSetEditor = ({ initial }: { initial: SchemaSceneSet | null }) => {
    const { project_id } = useProjectId();
    const navigate = useNavigate();
    const returnTo = useReturnTo();
    const defaultPrompt = useDefaultScenePrompt();
    const { state } = useRuntimeSession();
    const [draft, setDraft] = useState<SceneSetDraft>(() => toDraft(initial, defaultPrompt));
    const [isDirty, setIsDirty] = useState(false);
    // If defaultPrompt resolves asynchronously (e.g. from the loaded session model's dataset) before the user edits,
    // fill the blank first scene of a new set.
    useEffect(() => {
        if (initial === null && !isDirty && defaultPrompt !== '') {
            setDraft((current) =>
                current.scenes.length === 1 && current.scenes[0].prompt === ''
                    ? { ...current, scenes: [{ ...current.scenes[0], prompt: defaultPrompt }] }
                    : current
            );
        }
    }, [initial, isDirty, defaultPrompt]);
    const [selected, setSelected] = useState(0);
    const [isRenaming, setIsRenaming] = useState(false);
    const [isLeaving, setIsLeaving] = useState(false);
    const [cameraKey, setCameraKey] = useState<string | null>(null);
    // Another scene opens on its own photo's camera, not the one picked for the last.
    useEffect(() => setCameraKey(null), [selected]);
    const promptRef = useRef<HTMLElement | null>(null);
    const focusPrompt = () => promptRef.current?.querySelector('textarea')?.focus();
    const meta = { invalidates: sceneSetInvalidates(project_id) };
    const create = $api.useMutation('post', '/api/projects/{project_id}/scene-sets', { meta });
    const save = $api.useMutation('put', '/api/projects/{project_id}/scene-sets/{scene_set_id}', { meta });
    const capture = $api.useMutation('post', CAPTURE);
    const cameras = state?.environment?.cameras ?? [];
    const hasCamera = state?.environment == null || cameras.length > 0;
    const canCapture = state?.session_id != null && state.environment != null;
    const scene = draft.scenes[selected] as SceneDraft | undefined;
    // The camera picked here, else the one the scene's photo was taken with (a retake keeps its view), else overview.
    const camera = cameras.find(({ key }) => key === cameraKey) ?? sceneCameras(cameras, scene?.photo_camera).main;
    const why = whyNotSavable(draft, isDirty);

    // A new set opens on its first scene's prompt.
    useEffect(() => {
        if (initial === null) {
            focusPrompt();
        }
    }, [initial]);

    const change = (next: SceneSetDraft) => {
        setDraft(next);
        setIsDirty(true);
    };
    const changeScene = (index: number, next: SceneDraft) =>
        change({ ...draft, scenes: draft.scenes.map((other, at) => (at === index ? next : other)) });

    /** A new photo (a new id every time: photos are never overwritten), or with ``photo: false`` the pose alone. */
    const take = async (photo: boolean) => {
        if (!canCapture || scene === undefined || state?.session_id == null) {
            return;
        }
        const index = selected;
        try {
            const captured = await capture.mutateAsync({
                params: { path: { project_id } },
                body: { session_id: state.session_id, camera_key: camera?.key ?? '', photo },
            });
            setDraft((current) => ({
                ...current,
                scenes: current.scenes.map((other, at) =>
                    at === index
                        ? {
                              ...other,
                              start: captured.start,
                              photo: photo ? captured.photo : other.photo,
                              photo_camera: photo ? (captured.camera_key ?? camera?.key ?? null) : other.photo_camera,
                              camera_photos: photo ? (captured.camera_photos ?? null) : other.camera_photos,
                          }
                        : other
                ),
            }));
            setIsDirty(true);
        } catch (error) {
            toast.negative(errorMessage(error, photo ? 'The photo was not taken' : 'The pose was not read'));
        }
    };

    const onSave = async () => {
        if (why !== null) {
            return;
        }
        try {
            const body = toWrite(draft);
            const saved =
                draft.id === null
                    ? await create.mutateAsync({ params: { path: { project_id } }, body })
                    : await save.mutateAsync({
                          params: { path: { project_id, scene_set_id: draft.id } },
                          body,
                      });
            navigate(withSavedSet(returnTo, saved.id ?? ''));
        } catch (error) {
            toast.negative(errorMessage(error, 'The scene set was not saved'));
        }
    };

    const addScene = () => {
        const inherited = scene?.prompt.trim() || defaultPrompt;
        change({ ...draft, scenes: [...draft.scenes, emptyScene(inherited)] });
        setSelected(draft.scenes.length);
        window.setTimeout(focusPrompt);
    };

    return (
        <>
            <WorkspaceHeader
                onBack={() => (isDirty ? setIsLeaving(true) : navigate(returnTo))}
                title={
                    isRenaming ? (
                        <TextField
                            aria-label='Scene set name'
                            isQuiet
                            value={draft.name}
                            onChange={(name) => change({ ...draft, name })}
                            onBlur={() => setIsRenaming(false)}
                            onKeyDown={(event) => event.key === 'Enter' && setIsRenaming(false)}
                        />
                    ) : (
                        <span className={classes.title}>
                            {draft.name}
                            <ActionButton isQuiet aria-label='Rename' onPress={() => setIsRenaming(true)}>
                                <Edit />
                            </ActionButton>
                        </span>
                    )
                }
                robot={<RobotPill />}
            >
                {isDirty && <span className={classes.muted}>Unsaved changes</span>}
                <TooltipTrigger isDisabled={why === null}>
                    <div>
                        <Button
                            variant='accent'
                            isDisabled={why !== null}
                            isPending={create.isPending || save.isPending}
                            onPress={() => void onSave()}
                        >
                            Save
                        </Button>
                    </div>
                    <Tooltip>{why ?? ''}</Tooltip>
                </TooltipTrigger>
            </WorkspaceHeader>
            <main className={clsx(classes.body, !hasCamera && classes.noCamera)}>
                <SceneList
                    project_id={project_id}
                    scenes={draft.scenes}
                    selected={selected}
                    onSelect={setSelected}
                    onAdd={addScene}
                />
                {hasCamera && (
                    <PhotoView
                        project_id={project_id}
                        scene={scene}
                        index={selected}
                        cameraKey={camera?.key ?? null}
                        onCamera={setCameraKey}
                        canCapture={canCapture && camera !== undefined}
                        isCapturing={capture.isPending}
                        onCapture={() => void take(true)}
                    />
                )}
                {scene ? (
                    <SceneForm
                        project_id={project_id}
                        scene={scene}
                        index={selected}
                        hasCamera={hasCamera}
                        canCapture={canCapture}
                        promptRef={promptRef}
                        onChange={(next) => changeScene(selected, next)}
                        onDuplicate={() => {
                            change({
                                ...draft,
                                scenes: draft.scenes.toSpliced(selected + 1, 0, { ...scene, id: emptyScene().id }),
                            });
                            setSelected(selected + 1);
                        }}
                        onDelete={() => {
                            change({ ...draft, scenes: draft.scenes.filter((_, at) => at !== selected) });
                            setSelected(Math.max(0, selected - 1));
                        }}
                        onPose={() => void take(false)}
                        onCapture={() => void take(true)}
                    />
                ) : (
                    <aside className={clsx(classes.card, classes.form)} aria-label='Scene'>
                        <Button variant='accent' onPress={addScene}>
                            <Icon>
                                <Add />
                            </Icon>
                            <Text>Add scene</Text>
                        </Button>
                    </aside>
                )}
            </main>
            <DialogContainer onDismiss={() => setIsLeaving(false)}>
                {isLeaving && (
                    <AlertDialog
                        title='Discard your changes?'
                        variant='destructive'
                        primaryActionLabel='Discard'
                        cancelLabel='Keep editing'
                        onPrimaryAction={() => navigate(returnTo)}
                    >
                        {draft.name}
                    </AlertDialog>
                )}
            </DialogContainer>
        </>
    );
};

/** ``/evaluations/scene-sets/:scene_set_id`` (``new`` for a new set): the scene set editor, in the workspace. */
export const SceneSetPage = () => {
    const { project_id } = useProjectId();
    const { scene_set_id } = useParams<{ scene_set_id: string }>();
    const isNew = scene_set_id === undefined || scene_set_id === 'new';
    const { data: sceneSet, isPending } = $api.useQuery(
        'get',
        '/api/projects/{project_id}/scene-sets/{scene_set_id}',
        { params: { path: { project_id, scene_set_id: scene_set_id ?? '' } } },
        { enabled: !isNew }
    );

    if (!isNew && isPending) {
        return <Loading mode='inline' />;
    }
    return <SceneSetEditor key={scene_set_id} initial={isNew ? null : (sceneSet ?? null)} />;
};
