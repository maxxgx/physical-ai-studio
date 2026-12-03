import { Suspense } from 'react';

import { Flex, Grid, Icon, Link, Loading, minmax, Text, View } from '@geti-ui/ui';
import { ChevronLeft } from '@geti-ui/ui/icons';
import { useSearchParams } from 'react-router';

import { $api } from '../../api/client';
import { SchemaEnvironmentDraft } from '../../api/openapi-spec';
import { AppFooter } from '../../components/app-footer/app-footer';
import { paths } from '../../paths';
import { useProjectId } from '../projects/use-project';
import { environmentDraft, RuntimeSessionProvider } from '../runtime-session/runtime-session-provider';
import { SessionWorkspace } from '../runtime-session/workspace/session-workspace';

import classes from '../../routes/datasets/record/index.module.css';

/** The session workspace in Evaluate mode, on ``environment`` until the side bar loads another. */
const EvaluateWorkspace = ({ environment }: { environment: SchemaEnvironmentDraft | null }) => {
    const { project_id } = useProjectId();
    const back = paths.project.models.index({ project_id });

    return (
        <RuntimeSessionProvider project_id={project_id} environment={environment}>
            <Grid
                areas={['header', 'content', 'footer']}
                UNSAFE_style={{
                    // eslint-disable-next-line max-len
                    gridTemplateRows: `var(--spectrum-global-dimension-size-800, 4rem) ${minmax(0, '1fr')} var(--spectrum-global-dimension-size-400)`,
                }}
                minHeight={0}
                height={'100%'}
            >
                <View backgroundColor={'gray-300'} gridArea={'header'}>
                    <Flex height='100%' alignItems={'center'} marginX='1rem'>
                        <Link href={back} isQuiet variant='overBackground'>
                            <div>
                                <Flex direction='row' gap='size-200' alignItems={'center'}>
                                    <Icon>
                                        <ChevronLeft />
                                    </Icon>
                                    <Flex direction={'column'}>
                                        <Text UNSAFE_className={classes.headerText}>Evaluate</Text>
                                        <Text UNSAFE_className={classes.subHeaderText}>
                                            Compare models on the same scenes
                                        </Text>
                                    </Flex>
                                </Flex>
                            </div>
                        </Link>
                    </Flex>
                </View>
                <View gridArea={'content'} maxHeight={'100vh'} minHeight={0} height='100%'>
                    <View padding='size-200' height='100%'>
                        {/* Inside the provider: a suspending part must not unmount it and end the session. */}
                        <Suspense fallback={<Loading mode='inline' />}>
                            <SessionWorkspace initialMode='evaluate' cancelHref={back} />
                        </Suspense>
                    </View>
                </View>
                <AppFooter />
            </Grid>
        </RuntimeSessionProvider>
    );
};

const SavedEnvironment = ({ environment_id }: { environment_id: string }) => {
    const { project_id } = useProjectId();
    const { data: environment } = $api.useSuspenseQuery(
        'get',
        '/api/projects/{project_id}/environments/{environment_id}',
        { params: { path: { project_id, environment_id } } }
    );
    return <EvaluateWorkspace environment={environmentDraft(environment)} />;
};

/** The environment the model was trained on, through its dataset. */
const ModelEnvironment = ({ model_id }: { model_id: string }) => {
    const {
        data: { model },
    } = $api.useSuspenseQuery('get', '/api/models/{model_id}', { params: { path: { model_id } } });
    const { data: dataset } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}',
        { params: { path: { dataset_id: model.dataset_id ?? '' } } },
        { enabled: model.dataset_id != null }
    );
    if (model.dataset_id != null && dataset === undefined) {
        return <Loading mode='inline' />;
    }
    return dataset?.environment_id ? (
        <SavedEnvironment environment_id={dataset.environment_id} />
    ) : (
        <EvaluateWorkspace environment={null} />
    );
};

/**
 * Evaluate: a session workspace that opens in Evaluate mode. ``?model_id=`` (the Models page's Evaluate…)
 * selects that model and loads the environment it was trained on; ``?environment_id=`` loads that one.
 */
export const EvaluatePage = () => {
    const [searchParams] = useSearchParams();
    const environment_id = searchParams.get('environment_id');
    const model_id = searchParams.get('model_id');

    if (environment_id !== null) {
        return <SavedEnvironment environment_id={environment_id} />;
    }
    if (model_id !== null) {
        return <ModelEnvironment model_id={model_id} />;
    }
    return <EvaluateWorkspace environment={null} />;
};
