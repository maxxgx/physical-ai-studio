import { createContext, ReactNode, Suspense, useContext, useMemo, useState } from 'react';

import { Flex, Icon, Link, Loading, Text } from '@geti-ui/ui';
import { ChevronLeft } from '@geti-ui/ui/icons';
import { Outlet } from 'react-router';

import { $api } from '../../../api/client';
import { AppFooter } from '../../../components/app-footer/app-footer';
import { useProjectId } from '../../projects/use-project';
import { environmentDraft, RuntimeSessionProvider } from '../../runtime-session/runtime-session-provider';

import classes from './evaluate-workspace.module.css';

interface WorkspaceRobot {
    /** The environment the session loads; only a page's explicit choice sets it. */
    environmentId: string | null;
    setEnvironmentId: (id: string | null) => void;
}

const WorkspaceRobotContext = createContext<WorkspaceRobot | null>(null);

export const useWorkspaceRobot = () => {
    const context = useContext(WorkspaceRobotContext);
    if (context === null) {
        throw new Error('useWorkspaceRobot must be used within the Evaluate workspace');
    }
    return context;
};

/** Optional variant for pages that may render standalone in tests outside ``EvaluateWorkspaceLayout``. */
export const useOptionalWorkspaceRobot = () => useContext(WorkspaceRobotContext);

/** The saved environment's draft, once read; ``null`` until a page picks one. */
const useEnvironmentDraft = (project_id: string, environmentId: string | null) => {
    const { data: environment } = $api.useQuery(
        'get',
        '/api/projects/{project_id}/environments/{environment_id}',
        { params: { path: { project_id, environment_id: environmentId ?? '' } } },
        { enabled: environmentId !== null }
    );
    return useMemo(
        () => (environmentId !== null && environment !== undefined ? environmentDraft(environment) : null),
        [environmentId, environment]
    );
};

/** Which robot the workspace's session drives: set only by a page's explicit choice. */
export const WorkspaceRobotProvider = ({ children }: { children: ReactNode }) => {
    const [environmentId, setEnvironmentId] = useState<string | null>(null);
    const robot = useMemo(() => ({ environmentId, setEnvironmentId }), [environmentId]);
    return <WorkspaceRobotContext.Provider value={robot}>{children}</WorkspaceRobotContext.Provider>;
};

const WorkspaceSession = () => {
    const { project_id } = useProjectId();
    const { environmentId } = useWorkspaceRobot();
    const environment = useEnvironmentDraft(project_id, environmentId);

    return (
        <RuntimeSessionProvider project_id={project_id} environment={environment}>
            <div className={classes.workspace}>
                <div className={classes.page}>
                    {/* Inside the provider: a suspending page must not unmount it and end the session. */}
                    <Suspense fallback={<Loading mode='inline' />}>
                        <Outlet />
                    </Suspense>
                </div>
                <AppFooter />
            </div>
        </RuntimeSessionProvider>
    );
};

/**
 * The Evaluate workspace: setup, the scene set editor, and the run page share one live session. It stays mounted
 * while moving between them (e.g. Scene Set -> Back to Setup -> Start -> Run), so the session and the arm's hold
 * never drop between steps.
 */
export const EvaluateWorkspaceLayout = () => (
    <WorkspaceRobotProvider>
        <WorkspaceSession />
    </WorkspaceRobotProvider>
);

/** A workspace page's header: back, title and date, the robot pill, and the page's own actions on the right. */
export const WorkspaceHeader = ({
    backHref,
    onBack,
    title,
    subtitle,
    robot,
    children,
}: {
    backHref?: string;
    /** In place of ``backHref``: the run page's Back waits for the arm's hold. */
    onBack?: () => void;
    title: ReactNode;
    subtitle?: ReactNode;
    robot?: ReactNode;
    children?: ReactNode;
}) => (
    <header className={classes.header}>
        <Flex alignItems='center' gap='size-200' minWidth={0}>
            {onBack !== undefined ? (
                <button type='button' className={classes.back} aria-label='Back' onClick={onBack}>
                    <Icon size='S'>
                        <ChevronLeft />
                    </Icon>
                </button>
            ) : (
                <Link href={backHref} isQuiet variant='overBackground' aria-label='Back'>
                    <Icon size='S'>
                        <ChevronLeft />
                    </Icon>
                </Link>
            )}
            <div className={classes.titles}>
                <Text UNSAFE_className={classes.title}>{title}</Text>
                {subtitle && <Text UNSAFE_className={classes.subtitle}>{subtitle}</Text>}
            </div>
            {robot}
        </Flex>
        <Flex alignItems='center' gap='size-150'>
            {children}
        </Flex>
    </header>
);
