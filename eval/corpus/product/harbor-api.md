# Harbor API
> Fictional sample document. Quillhaven Instruments and its products do not exist.

The API gives programs access to readings, sensors and alerts. The base address is `https://api.harbor.example/v3`.

## Authentication

Send an access token in the `Authorization` header. Tokens are created under *Settings, Developers* and are valid for 180 days. A token is shown only once. Give each integration a token of its own, so that you can revoke one without breaking the others.

```bash
# read the latest values of one sensor
curl -H "Authorization: Bearer $HARBOR_TOKEN" \
  https://api.harbor.example/v3/sensors/tern-0042/latest
```

## Rate limits

Each token may send 120 requests per minute. Beyond that the API answers with status 429 and a `Retry-After` header that gives the number of seconds to wait. Enterprise customers can ask for a limit of 1,000 requests per minute.

## Reading history

`GET /sensors/{id}/readings` returns at most 5,000 readings per page, newest first. Pass the `cursor` value from the response to get the next page. Times are always in UTC, whatever time zone is set in the web application.

## Webhooks

Harbor can call an address of yours when an alert starts or ends. Each call is signed with HMAC-SHA256 in the `Harbor-Signature` header; verify it before trusting the content. Your server has to answer with a 2xx status within ten seconds. Otherwise Harbor tries again up to eight times over the following 24 hours and then disables the webhook and sends an e-mail to the workspace owner.

## Versions

A version of the API is supported for 24 months after its successor is released. Version 2 stops working on 30 September 2027.
