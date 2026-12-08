/** Where a model trains: this machine or a remote trainer, as the dialog lists it. */
export type TrainingTargetKind = 'local' | 'trainer';

export type TrainingTargetStatusVariant = 'positive' | 'notice' | 'negative' | 'neutral' | 'yellow';

export type TrainingTargetOption = {
    id: string;
    label: string;
    /** `local` or `trainer:<remote_trainer_id>`. */
    kind: TrainingTargetKind;
    statusVariant: TrainingTargetStatusVariant;
    statusLabel: string;
};
