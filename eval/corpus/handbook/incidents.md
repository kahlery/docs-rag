# Incident response
> Fictional sample document. Quillhaven Instruments and its products do not exist.

This guide is for engineers on call for Harbor, our cloud service.

## Severity levels

- **SEV1**: readings are being lost, or customer data is exposed. Acknowledge within 5 minutes and post updates every 30 minutes.
- **SEV2**: a main feature is unavailable but no data is lost. Acknowledge within 15 minutes and post updates every 2 hours.
- **SEV3**: a minor fault with a workaround. Handle it on the next working day.

When in doubt, choose the higher level. Lowering it later costs nothing.

## Roles

The first responder becomes incident commander until somebody else takes over explicitly. The commander coordinates and does not debug. A second person writes the timeline and a third talks to customer support.

## Rolling back

Most incidents follow a release. Roll back first and look for the cause afterwards:

```bash
# list the last releases, then go back to a known good one
harborctl releases list --limit 5
harborctl releases rollback <release-id>
```

A rollback takes about four minutes. Database migrations are not reverted, so every migration must work with the previous release as well.

## Afterwards

A review meeting takes place within five working days of a SEV1 or SEV2. The written review names causes and follow-up tasks but not people. Customers affected by a SEV1 receive a summary within ten working days.

## On-call compensation

On-call shifts last one week, from Tuesday to Tuesday. You receive 300 euros per shift plus time off for hours worked at night. Nobody is on call more often than every fourth week.
