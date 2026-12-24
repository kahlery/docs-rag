# Alerts in Harbor
> Fictional sample document. Quillhaven Instruments and its products do not exist.

## Creating a rule

A rule consists of a sensor or group, a limit and a delay. The delay is how long the limit has to be exceeded before Harbor sends a message; the default is 15 minutes. A short delay in a room with a busy door produces many false alarms.

A message is also sent when a value returns to normal. To avoid repeated messages around the limit, Harbor waits until the value is 5 percent inside the limit before it considers the alert finished.

## Channels

Alerts can be sent by e-mail, by push notification, by text message and to webhooks. Text messages are part of Grove and Enterprise and are limited to 200 per workspace and month.

## Escalation

If nobody confirms an alert within 20 minutes, Harbor informs the second person on the list, and after a further 20 minutes the workspace owner. Escalation is available on Enterprise only.

## Quiet hours

Quiet hours hold back messages between two times of day and deliver them as a summary afterwards. Rules marked as critical ignore quiet hours.

## Roles

Viewers can see alerts, editors can confirm them, and administrators can create and change rules. The workspace owner is the only person who can delete the workspace. Deletion is final after a grace period of 14 days.
