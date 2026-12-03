import { Image } from '@geti-ui/ui/icons';

import { scenePhotoUrl } from './api';

import classes from './evaluations.module.css';

/** A scene's reference photo, or an empty frame of the same shape that says there is none. */
export const ScenePhoto = ({ project_id, photo, alt }: { project_id: string; photo: string | null; alt: string }) =>
    photo ? (
        <img className={classes.photo} src={scenePhotoUrl(project_id, photo)} alt={alt} />
    ) : (
        <div className={classes.photoPlaceholder} role='img' aria-label='No reference photo yet'>
            <Image aria-hidden />
            <span>No photo yet</span>
        </div>
    );
